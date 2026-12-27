"""复算配对结果。Python 3.9+；只有 --inputs 需要 NumPy。"""
import argparse
import csv
import hashlib
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
SEEDS = (231, 437, 659)
PINS = (0, 1, 5, 10)
SIZES = {"r30": (512, 768, 1024), "r110": (384, 640, 1536), "add": (2048, 4096, 8192),
         "rain": (8192, 16384, 49152), "lights": (2048, 3584, 6144)}
EXTRA = {"r110": ("r110x2", "r110x3"), "rain": ("rain_ca", "ca_rain")}
HASHES = ("train_hash", "val_hash", "test_hash", "novel_hash", "init_hash", "batch_hash")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def read(name, strings):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            yield {k: v if k in strings else int(v) for k, v in row.items()}


def widths(task):
    return (25, 25) if task == "lights" else (30, 16 if task == "add" else 30)


def load_runs():
    runs = {}
    for r in read("runs.csv", ("task", "variant", "positions", "values", *HASHES)):
        key = r["variant"], r["k"], r["seed"], r["n"]
        task, m, n = r["task"], r["novel"], r["n"]
        d, w = widths(task)
        pos = list(map(int, r["positions"].split()))
        val = list(map(int, r["values"].split()))
        require(len(pos) == len(set(pos)) == len(val) == 10 and min(pos) >= 1 and max(pos) <= d
                and set(val) <= {0, 1}, key)
        require(key not in runs and r["steps"] == (4096 if task == "rain" else 2048), key)
        require(0 < m <= 65536 and 0 <= r["train_ok"] <= n and 0 <= r["novel_ok"] <= m
                and 0 <= r["raw_ok"] - r["novel_ok"] <= 65536 - m, key)
        require(w*r["novel_ok"] <= r["bits_ok"] <= m*(w-1) + r["novel_ok"]
                and 0 <= r["majority_ok"] < w*m, key)
        require(all(len(r[h]) == 64 and len(bytes.fromhex(r[h])) == 32 for h in HASHES), key)
        r["exact"] = r["novel_ok"] / m
        r["bit"] = r["bits_ok"] / (w*m)
        r["skill"] = (r["bits_ok"] - r["majority_ok"]) / (w*m - r["majority_ok"])
        runs[key] = r
    require(len(runs) == 216, "runs")
    for task, sizes in SIZES.items():
        versions = [(task, k) for k in PINS] + [(v, 0) for v in EXTRA.get(task, ())]
        for seed in SEEDS:
            ref = runs[task, 0, seed, sizes[0]]
            for n in sizes:
                base = runs[task, 0, seed, n]
                for v, k in versions:
                    r = runs[v, k, seed, n]
                    require(r["task"] == task and all(r[h] == base[h] for h in HASHES)
                            and all(r[h] == ref[h] for h in ("positions", "values", "novel",
                                                            "val_hash", "test_hash", "novel_hash")),
                            (task, v, k, seed, n))
    counts = [r["novel"] for r in runs.values()]
    require((min(counts), max(counts)) == (54269, 65485), "novel")
    print("runs:", len(runs), "  novel:", min(counts), "..", max(counts))
    return runs


def verify_inputs(runs):
    # 可选：按首次出现顺序去重，直接删除坐标重编码，独立重算未见集。
    import numpy as np

    def digest(a):
        return hashlib.sha256(a.tobytes()).hexdigest()

    for seed in SEEDS:
        for d in (25, 30):
            rng = np.random.default_rng(10000 + seed)
            pool = rng.integers(0, 1 << d, int(1069632*1.08), dtype=np.uint32)
            ids = pool[np.sort(np.unique(pool, return_index=True)[1])]
            valid, test = ids[1000000:1004096], ids[1004096:1069632]
            pins = np.random.default_rng(50000 + seed)
            pos = pins.permutation(d)[:10]
            values = pins.integers(0, 2, 10, dtype=np.uint8)

            def strip(arr):
                bits = np.unpackbits(arr.astype(">u4").view("u1").reshape(-1, 4), axis=1)[:, -d:]
                return np.delete(bits, pos, axis=1) @ (1 << np.arange(d-10))

            projected = strip(test)
            for task, sizes in SIZES.items():
                if widths(task)[0] != d:
                    continue
                unseen = ~np.isin(projected, strip(ids[:max(sizes)]))
                for n in sizes:
                    r = runs[task, 0, seed, n]
                    require(r["positions"] == " ".join(map(str, pos+1))
                            and r["values"] == " ".join(map(str, values))
                            and r["novel"] == int(unseen.sum())
                            and r["novel_hash"] == digest(unseen)
                            and r["train_hash"] == digest(ids[:n].astype("<u4"))
                            and r["val_hash"] == digest(valid.astype("<u4"))
                            and r["test_hash"] == digest(test.astype("<u4")), (task, seed, n))
    print("input splits, masks, novelty: OK")


def compare(runs):
    for metric in ("novel_ok", "raw_ok", "bits_ok", "skill"):
        tally = [0, 0, 0]
        losses = []
        for task, sizes in SIZES.items():
            for lo, hi in zip(PINS, PINS[1:]):
                counts = [0, 0, 0]
                for n in sizes:
                    for seed in SEEDS:
                        a, b = (runs[task, k, seed, n] for k in (lo, hi))
                        diff = b[metric] - a[metric]
                        index = 0 if diff > 0 else 1 if diff == 0 else 2
                        counts[index] += 1
                        tally[index] += 1
                        if diff < 0:
                            losses.append((task, seed, n, lo, hi))
                        if metric == "novel_ok" and diff == 0:
                            require(a["exact"] == b["exact"] == 1, "tie")
                if metric == "novel_ok":
                    print(task, lo, "->", hi, counts)
        print(metric, "(up, tie, down):", tally, losses)
        require(tally == [118, 16, 1] and losses == [("lights", 659, 6144, 0, 1)], metric)

    def average(v, k, n, metric):
        return 100 * mean(runs[v, k, seed, n][metric] for seed in SEEDS)

    print("exact % (0, 1, 5, 10)")
    for task, sizes in SIZES.items():
        for n in sizes:
            print(task, n, *(f"{average(task, k, n, 'exact'):.2f}" for k in PINS))
    for task, extras in EXTRA.items():
        versions = (task, *extras)
        print("exact / bit %:", *versions)
        for n in SIZES[task]:
            print(n, *("%.5f / %.2f" % (average(v, 0, n, "exact"), average(v, 0, n, "bit"))
                       for v in versions))
        for a, b in ((task, extras[0]), (extras[0] if task == "r110" else task, extras[1])):
            for field in ("exact", "bit", "skill"):
                delta = [runs[b, 0, s, n][field] - runs[a, 0, s, n][field]
                         for n in SIZES[task] for s in SEEDS]
                down, tie = sum(x < 0 for x in delta), delta.count(0)
                expected = {("r110x3", "exact"): (4, 5), ("rain_ca", "skill"): (5, 0)}
                require((down, tie) == expected.get((b, field), (9, 0)), (a, b, field))
                print(a, "->", b, field, "(down, tie, up):", down, tie, 9-down-tie)
    under = {key for key, r in runs.items() if r["train_ok"]*100 < r["n"]*99}
    require(under == {(v, 0, s, 49152) for v in EXTRA["rain"]
                      for s in SEEDS if (v, s) != ("rain_ca", 659)}, "train")
    print("train < 99%:", len(under))
    for v in EXTRA["rain"]:
        print(v, "train %:", *(f"{100*runs[v, 0, s, 49152]['train_ok']/49152:.2f}" for s in SEEDS))


def followup(runs):
    rows = {}
    for r in read("lights.csv", ("sample",)):
        key = r["seed"], r["steps"], r["sample"]
        a, b, both = r["original"], r["fixed"], r["both"]
        require(key not in rows and 0 <= both <= min(a, b) and a+b-both <= r["count"], key)
        if r["sample"] == "fresh":
            require(r["count"] == 1000000, key)
        for col in ("original", "fixed"):
            for part in ("direct_", "cell34_"):
                require(0 <= r[part+col] <= r[col], key)
        # 双侧精确 McNemar 检验只使用恰有一方答错的题。
        n = a+b-2*both
        p = min(1., 2*sum(math.comb(n, i) for i in range(min(a, b)-both+1)) / (1 << n))
        print(*key, r["count"], a, b, "p=%.6g" % p)
        rows[key] = r
    require(len(rows) == 9, "lights")
    for sample, count in (("novel", 54274), ("raw", 65536)):
        q = rows[659, 2048, sample]
        for k, col in enumerate(("original", "fixed")):
            r = runs["lights", k, 659, 6144]
            require(r["positions"].split()[0] == "16" and r["values"].split()[0] == "0"
                    and q["count"] == count and q[col] == count-r[sample+"_ok"], sample)
    for sample, steps, a, b in (("novel", 2048, 11, 22), ("raw", 2048, 12, 31),
                                 ("fresh", 2048, 234, 554), ("fresh", 4096, 13, 45)):
        q = rows[659, steps, sample]
        require((q["original"], q["fixed"], q["both"]) == (a, b, 0), sample)
    q = rows[659, 2048, "fresh"]
    require([q[c] for c in ("direct_original", "direct_fixed", "cell34_original", "cell34_fixed")]
            == [0, 0, 23, 303], "cells")
    more = [rows[s, 2048, "fresh"] for s in range(1701, 1706)]
    require(all(q["fixed"] < q["original"] for q in more), "direction")
    averages = [mean(q[col] for q in more) for col in ("original", "fixed")]
    require(averages == [496.2, 142.8], "means")
    print("new pairs:", averages, "two-sided sign p =", 2 / 2**len(more))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", action="store_true", help="用 NumPy 重建原始输入和共同未见集")
    args = parser.parse_args()
    data = load_runs()
    compare(data)
    followup(data)
    if args.inputs:
        verify_inputs(data)
    print("OK")
