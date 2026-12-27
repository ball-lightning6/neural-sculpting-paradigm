"""规则变体：默认不运行训练；小样、指纹核对与正式实验使用不同入口。"""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np

from guard import Guard
import lights_exception as lights
import order_run as run
import order_tables as tables
import order_tasks as o


def engine(task, guard):
    return run.Eager() if guard.dev.type == "cpu" else run.Graph(task, guard)


def save(folder, name, record):
    with (folder / f"{name}.json").open("x", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, allow_nan=False)
    print(name, f'{record["seconds"]:.2f} 秒', flush=True)


def train(folder, guard, calibration):
    cache = {}
    for task in o.TASKS:
        counts = run.CALIBRATE[task] if calibration else o.PLAN[task]["counts"]
        steps = 4096 if calibration else o.PLAN[task]["steps"]
        versions = [(task, 0)] if calibration else o.variants(task)
        shape = o.dimensions(task)
        if shape not in cache:
            cache[shape] = engine(task, guard)
        for seed in ((o.CAL,) if calibration else o.SEEDS):
            data = o.data_for(task, seed, max(counts))
            for n in counts:
                for v, k in versions:
                    guard.check_stop()
                    r = run.experiment(task, v, k, seed, n, steps, cache[shape], guard, data, calibration)
                    save(folder, f"{v}_{k}_{seed}_{n}_{steps}", r)


def followup(folder, guard, main):
    pair = [json.loads((main / f"lights_{k}_659_6144_2048.json").read_bytes()) for k in (0, 1)]
    # 换训练种子时也沿用 659 的全部十个位置，不能换成新种子的随机掩码。
    _, pos, values = o.generate("lights", 659, lights.N)
    graph = engine("lights", guard)
    for seed in lights.SEEDS:
        guard.check_stop()
        r = lights.run_pair(seed, graph, guard, pos, values, pair)
        save(folder, seed, r)


def verify(reference):
    """不更新模型。按主实验预算重建指纹，不读取历史逐次文件。"""
    guard = Guard("cpu")
    with (reference / "runs.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_key = {(r["variant"], int(r["k"]), int(r["seed"]), int(r["n"])): r for r in rows}
    assert len(rows) == len(by_key) == 216
    for task in o.TASKS:
        counts, steps = o.PLAN[task]["counts"], o.PLAN[task]["steps"]
        for seed in o.SEEDS:
            ids, _, pos, values, novel, info = o.data_for(task, seed, max(counts))
            model = run.make_model(task, seed, guard.dev)
            init = o.digest(run.vec(model).numpy())
            for n in counts:
                expected = dict(task=task, steps=steps, novel=int(novel.sum()),
                                positions=" ".join(map(str, pos + 1)), values=" ".join(map(str, values)),
                                train_hash=o.digest(ids[0][:n]), val_hash=info["val_hash"],
                                test_hash=info["test_hash"], novel_hash=info["novel_hash"],
                                init_hash=init, batch_hash=o.digest(run.schedule(n, seed, steps)))
                for v, k in o.variants(task):
                    row = by_key.pop((v, k, seed, n))
                    for field, value in expected.items():
                        assert str(value) == row[field], (task, seed, n, v, k, field)
    assert not by_key
    print("216 行：档位、掩码、共同未见数与六类指纹一致")


def scalar_label(row, variant):
    """逐题按定义核对向量化规则，避免自检只验证两次调用彼此一致。"""
    def ca(a, rule):
        return [(rule >> (4*a[i-1] + 2*a[i] + a[(i+1) % len(a)])) & 1 for i in range(len(a))]

    def water(a):
        h = [4*a[i] + 2*a[i+1] + a[i+2] for i in range(0, 30, 3)]
        depth = [min(max(h[:i+1]), max(h[i:])) - v for i, v in enumerate(h)]
        return [int(b) for v in depth for b in f"{v:03b}"]

    if variant == "lights":
        return [sum(row[j] for j in range(25) if abs(i//5-j//5) + abs(i%5-j%5) == 1) % 2
                for i in range(25)]
    if variant == "add":
        value = int("".join(map(str, row)), 2)
        return list(map(int, f"{(value >> 15) + (value & 32767):016b}"))
    if variant == "rain":
        return water(row)
    if variant == "rain_ca":
        return ca(water(row), 110)
    if variant == "ca_rain":
        return water(ca(row, 110))
    for _ in range({"r30": 1, "r110": 1, "r110x2": 2, "r110x3": 3}[variant]):
        row = ca(row, 30 if variant == "r30" else 110)
    return row


def smoke():
    guard = Guard("cpu")
    records = {}
    for task in o.TASKS:
        data = o.data_for(task, 659, 64, small=True)
        _, x, pos, values, _, _ = data
        original = x[0].copy()
        graph = engine(task, guard)
        for v, k in o.variants(task):
            y = o.labels(x[0], v, pos, values, k)
            assert np.array_equal(x[0], original) and y.shape == (64, o.dimensions(task)[1])
            for raw, label in zip(original, y, strict=True):
                row = raw.tolist()
                for j, value in zip(pos[:k], values[:k], strict=True):
                    row[j] = int(value)
                assert scalar_label(row, v) == label.tolist(), (v, k)
            flipped = x[0].copy()
            flipped[:, pos[:k]] ^= 1
            assert np.array_equal(o.labels(flipped, v, pos, values, k), y)
            r = run.experiment(task, v, k, 659, 64, 2, graph, guard, data, False)
            records[v, k] = r
            row = tables.run_row(r)
            for f in ("init_hash", "train_hash", "batch_hash", "novel_hash"):
                assert row[f] == records[task, 0][f]
            assert np.isfinite(tables.score(r)["bce"])
    assert len(records) == 24
    _, pos, values = o.generate("lights", 659, 64, small=True)
    main_pair = [records["lights", k] for k in (0, 1)]
    pairs = [lights.run_pair(s, run.Eager(), guard, pos, values, main_pair, small=True)
             for s in (659, 1701)]
    rows = tables.rechecks(pairs)
    assert [(r["sample"], r["steps"]) for r in rows] == [
        ("novel", 2), ("raw", 2), ("fresh", 2), ("fresh", 4), ("fresh", 2)]
    assert all(r["count"] == 256 for r in rows[2:])
    assert pairs[0]["fresh_hash"] != pairs[1]["fresh_hash"]
    print("自检通过：24 个版本各两步，Lights Out 原配对、续训及换种子", guard.info())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("smoke", help="仅 CPU 小样，全程在内存中运行")
    check = modes.add_parser("verify", help="仅 CPU 复算主实验指纹，不训练")
    check.add_argument("--reference", type=Path, default=o.BASE.parents[1] / "assets" / "rule_restrictions")
    for name in ("cal", "main", "lights"):
        p = modes.add_parser(name)
        p.add_argument("--device", required=True, help="显式指定 cpu 或受保护的 cuda:N")
        p.add_argument("--out", type=Path, required=True, help="必须不存在的新目录")
        p.add_argument("--long-run", action="store_true", required=True, help="明确允许正式预算")
        if name == "lights":
            p.add_argument("--main", type=Path, required=True, help="本轮主实验记录目录")
    args = parser.parse_args()
    if args.mode == "smoke":
        return smoke()
    if args.mode == "verify":
        return verify(args.reference)
    if args.out.exists():
        parser.error("输出目录已存在，不覆盖或续写")
    lock = o.BASE / "RUNNING.lock"
    with lock.open("x", encoding="utf-8") as f:
        f.write(args.mode)
    try:
        guard = Guard(args.device, args.out)
        args.out.mkdir(parents=True, exist_ok=False)
        if args.mode == "lights":
            followup(args.out, guard, args.main)
        else:
            train(args.out, guard, args.mode == "cal")
    finally:
        lock.unlink()


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("校验需要启用断言，不能使用 -O")
    start = time.perf_counter()
    main()
    print(f"用时 {time.perf_counter() - start:.2f} 秒")
