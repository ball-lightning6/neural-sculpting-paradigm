"""将配对训练、复测的逐次记录还原为两张公开格式的表，并计算等权统计。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import order_tasks as o
from order_tasks import PLAN

GROUPS = {t: [(t,k) for k in o.PINS] for t in o.TASKS}
GROUPS.update(depth=[("r110",0), ("r110x2",0), ("r110x3",0)],
              composition=[("rain",0), ("rain_ca",0), ("ca_rain",0)])


def score(r):
    # 保留原运行文件。浮点均值还原到整数计数后再算比例，避免把满分读成 99.999994%。
    def exact(q):
        return round(q["exact"]*q["count"]) / q["count"]

    def bit(q):
        n = q["count"]
        return sum(round(a*n) for a in q["bybit"]) / (n*len(q["bybit"]))

    z = r["test"]["novel"]
    n = z["count"] * len(z["bybit"])
    majority = round(z["majority"]*n)/n
    skill = (bit(z)-majority)/(1-majority)
    return dict(exact=exact(z),bit=bit(z),bce=z["bce"],majority=majority,skill=skill,
                raw_exact=exact(r["test"]),raw_bit=bit(r["test"]),
                train_exact=exact(r["train"]),train_bit=bit(r["train"]),
                valid_exact=exact(r["curve"][-1]["valid"]),valid_bit=bit(r["curve"][-1]["valid"]))


def matrix(records, group, metric="exact"):
    versions = GROUPS[group]
    counts = PLAN[versions[0][0]]["counts"]
    def val(v,k,s,n):
        r = records.get((v,k,s,n))
        return score(r)[metric] if r else np.nan
    return np.array([[[val(v,k,s,n) for v,k in versions] for n in counts] for s in o.SEEDS])


def compare(arr, a, b):
    # 以正值代表符合预期。九个配对点共享种子，不做九次独立重复的显著性计算。
    diff = arr[:,:,a]-arr[:,:,b]
    return dict(mean=float(diff.mean()), by_seed=diff.mean(axis=1).tolist(),
                win=int((diff>0).sum()), tie=int((diff==0).sum()), lose=int((diff<0).sum()))


def save(records, root):
    rows = []
    for key,r in records.items():
        rows.append(dict(task=r["task"],variant=r["variant"],k=r["k"],n=r["n"],seed=r["seed"],
                         steps=r["steps"],novel=r["n_novel"],**score(r)))
    with (root/"paired_runs.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for g, versions in GROUPS.items():
        pairs = ([(1,0),(2,1),(3,2),(3,0)] if g in o.TASKS else
                 [(0,1),(1,2),(0,2)] if g=="depth" else [(0,1),(0,2)])
        summary[g]={}
        for metric in score(next(iter(records.values()))):
            a=matrix(records,g,metric)
            summary[g][metric] = dict(mean=a.mean(axis=(0,1)).tolist(), by_n=a.mean(axis=0).tolist(),
                                     by_seed=a.mean(axis=1).tolist())
            if metric in ("exact","bit","skill","raw_exact"):
                summary[g][metric]["diff"] = {f"{i}-{j}":compare(a,i,j) for i,j in pairs}
    with (root / "summary.json").open("x", encoding="utf-8") as f:
        json.dump(dict(plan=PLAN, groups=summary), f, indent=2, ensure_ascii=False, allow_nan=False)


def write(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run_row(r):
    n, test, novel = r["n"], r["test"], r["test"]["novel"]
    m = novel["count"]
    assert n == r["train"]["count"] and r["n_novel"] == m
    row = {k: r[k] for k in ("task", "variant", "k", "n", "seed", "steps")}
    row.update(novel=m, train_ok=round(r["train"]["exact"] * n),
               raw_ok=round(test["exact"] * test["count"]), novel_ok=round(novel["exact"] * m),
               bits_ok=sum(round(a*m) for a in novel["bybit"]),
               majority_ok=round(novel["majority"] * m * len(novel["bybit"])),
               positions=" ".join(str(i+1) for i in r["order"]), values=" ".join(map(str, r["constants"])))
    for field in ("train_hash", "val_hash", "test_hash", "novel_hash", "init_hash", "batch_hash"):
        row[field] = r[field]
    return row


def runs(records):
    rows = []
    for task in o.TASKS:
        for n in PLAN[task]["counts"]:
            for seed in o.SEEDS:
                ref = records[task, 0, seed, n]
                for v, k in sorted(o.variants(task)):
                    r = records[v, k, seed, n]
                    assert (r["task"], r["steps"]) == (task, PLAN[task]["steps"])
                    assert r["test"]["count"] == o.TEST and r["curve"][-1]["step"] == r["steps"]
                    for field in ("order", "constants", "train_hash", "val_hash", "test_hash",
                                  "novel_hash", "init_hash", "batch_hash", "n_novel"):
                        assert r[field] == ref[field], (v, k, seed, n, field)
                    rows.append(run_row(r))
    assert len(rows) == len(records) == 216
    return rows


def rechecks(records):
    rows = []
    for r in records:
        seed, steps = r["seed"], r.get("steps", 2048)
        assert r["position"] == [4, 1] and r["value"] == 0
        names = ("novel", "raw", f"fresh{steps}", f"fresh{2*steps}") if seed == 659 else (f"fresh{steps}",)
        for name in names:
            q = r[name]
            rows.append(dict(seed=seed, steps=2*steps if name == f"fresh{2*steps}" else steps,
                             sample="fresh" if name.startswith("fresh") else name,
                             count=q["n"], original=q["wrong"][0], fixed=q["wrong"][1],
                             both=q["both"], direct_original=q["direct_errors"][0],
                             direct_fixed=q["direct_errors"][1],
                             cell34_original=q["bit_errors"][0][13], cell34_fixed=q["bit_errors"][1][13]))
    return rows


def check_table(path, rows):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(rows[0]):
            raise ValueError(f"{path.name}：表头不符")
        diffs = 0
        for i, (old, new) in enumerate(zip(reader, rows, strict=True), 2):
            for key, value in new.items():
                if old[key] != str(value):
                    if diffs < 5:
                        print(path.name, "第", i, "行", key, old[key], "重建为", value)
                    diffs += 1
    print(path.name, len(rows), "行，差异字段数", diffs)
    return diffs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--lights", type=Path, required=True)
    parser.add_argument("--out", type=Path, help="写入新目录；仅核对时可省略")
    parser.add_argument("--reference", type=Path, help="可选：只读核对公开表")
    args = parser.parse_args()
    if not args.out and not args.reference:
        parser.error("至少指定 --out 或 --reference")
    records = {}
    for path in sorted(args.main.glob("*.json")):
        r = json.loads(path.read_bytes())
        key = (r["variant"], r["k"], r["seed"], r["n"])
        assert key not in records
        records[key] = r
    rows = runs(records)
    pairs = []
    for seed in (659, 1701, 1702, 1703, 1704, 1705):
        r = json.loads((args.lights / f"{seed}.json").read_bytes())
        assert r["seed"] == seed and r.get("steps", 2048) == 2048
        assert r["fresh2048"]["n"] == 1_000_000
        if seed == 659:
            assert r["fresh4096"]["n"] == 1_000_000
        pairs.append(r)
    lights = rechecks(pairs)
    for row in lights[:2]:
        for k, col in enumerate(("original", "fixed")):
            ref = run_row(records["lights", k, 659, 6144])
            assert row["count"] == (o.TEST if row["sample"] == "raw" else ref["novel"])
            assert row[col] == row["count"] - ref[row["sample"] + "_ok"]
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        save(records, args.out)
        write(args.out / "runs.csv", rows)
        write(args.out / "lights.csv", lights)
        print("已生成主表、复查表：", len(rows), len(lights))
    if args.reference:
        diffs = check_table(args.reference / "runs.csv", rows)
        diffs += check_table(args.reference / "lights.csv", lights)
        if diffs:
            raise SystemExit("重建计数或指纹有差异")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("校验需要启用断言，不能使用 -O")
    main()
