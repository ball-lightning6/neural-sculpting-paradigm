"""2026-12-13 网站回查。仅使用本目录的表格，不训练、不采样。
Requires NumPy and SciPy. Use --figures to redraw the two plots with Matplotlib.
"""
import argparse
import csv
import math
from itertools import combinations, permutations
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import kendalltau, spearmanr

HERE = Path(__file__).resolve().parent


def rows(name):
    with (HERE / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def pooled(bits):
    # 概率域合池，避免 2**(-K) 下溢。
    return (np.log(bits.shape[-1]) - logsumexp(-np.log(2) * bits, axis=-1)) / np.log(2)


def check_order():
    table = rows("dec13_order.csv")
    samples = {(r["orbit"], float(r["epsilon"])): [float(r[f"K_bits_{i}"]) for i in range(8)]
               for r in table}
    ids = sorted({key[0] for key in samples})
    levels = [.04, .016, .01, .004]
    raw = np.array([[samples[f, e] for f in ids] for e in levels])
    assert len(table) == len(samples) == 7968 and raw.shape == (4, 1992, 8)
    assert sum({r["orbit"]: int(r["multiplicity"]) for r in table}.values()) == 65536
    flagged = {r["orbit"] for r in table if int(r["warning"])}
    print("classes with warnings", len(flagged), "/", len(ids))
    assert np.isfinite(raw).all()
    k = pooled(raw)
    early, late = (k[2] - k[0]) / 2, (k[3] - k[2]) / np.log2(2.5)
    i, j = np.triu_indices(len(ids), 1)
    for label, x, y in [("K", k[0], k[3]), ("slope", early, late)]:
        a, b = x[i] - x[j], y[i] - y[j]
        assert np.all(a * b != 0)
        print(label, "Spearman", spearmanr(x, y).statistic, "same order", (a*b > 0).sum(), "/", len(i))
    assert (a*b > 0).sum() == 1941686
    far = abs(a) > 10
    print("early gap > 10: reversals", (a[far]*b[far] < 0).sum(), "/", far.sum())
    print("median early gap of reversals", np.median(abs(a[a*b < 0])))
    rates = []
    for first in combinations(range(8), 4):
        second = sorted(set(range(8)) - set(first))
        x = pooled(raw[:2, :, list(first)])
        y = pooled(raw[2:, :, second])
        a, b = x[1] - x[0], y[1] - y[0]
        assert len(np.unique(a)) == len(np.unique(b)) == len(ids)
        rates.append((1 + kendalltau(a, b).statistic) / 2)
    print("disjoint windows and pools", len(rates), min(rates), max(rates))
    return early, late


def orbit(f):
    # 仅置换 4 个输入坐标及整体反相输出，不做输入取反。
    x = np.arange(16)
    variants = []
    for p in permutations(range(4)):
        idx = sum(((x >> j) & 1) << i for i, j in enumerate(p))
        code = int(np.sum(((f >> idx) & 1) << x))
        variants.extend([code, 65535 - code])
    return min(variants)


def check_width():
    data = rows("dec13_width.csv")
    d = {(int(r["width"]), float(r["epsilon"]), r["rule"]):
         (float(r["cost_log10"]), float(r["hard_match_given_pass"])) for r in data}
    widths = [64, 128, 256, 512]
    refs = ["0x0F0F", "0xCCCC"]
    names = refs + sorted({f for w, e, f in d} - set(refs))
    eps = sorted({e for w, e, f in d}, reverse=True)
    pair = np.array([[[d[w, e, f] for f in names] for e in eps] for w in widths])
    assert pair.shape == (4, 9, 19, 2) and len(d) == len(data) == 684
    cost = pair[:, :, :, 0]
    assert np.all(np.diff(cost, axis=1) > 0)
    codes = np.array([orbit(int(f, 16)) for f in names])
    classes = np.unique(codes)
    groups = np.stack([np.median(cost[:, :, codes == g], axis=2) for g in classes], axis=-1)
    i, j = np.triu_indices(groups.shape[-1], 1)
    for label, x in [("end cost", groups[:, -1]), ("window slope", groups[:, -1]-groups[:, 2])]:
        diff = x[:, i] - x[:, j]
        changed = diff.min(0) * diff.max(0) <= 0
        print("width", label, "preserved", (~changed).sum(), "/", len(i))
        assert (changed.sum(), len(i)) == (1, 36)
        for a, b in zip(i[changed], j[changed]):
            print("exception", [np.array(names)[codes == classes[t]].tolist() for t in (a, b)])

    # 参照只用第一个单比特目标，先逐规则换算，再对 17 个目标取中位数。
    clock = cost[:, :, 0]
    gap = cost[:, :, 2:] - clock[:, :, None]
    q = clock[0, 2:]
    assert q.min() >= max(clock[:, 0]) and q.max() <= min(clock[:, -1])
    eq = np.array([np.interp(q, c, eps) for c in clock])
    matched = np.array([[np.interp(q, c, f) for f in g.T] for c, g in zip(clock, gap)])
    before = np.median(gap[:, 2:], axis=2)
    after = np.median(matched, axis=1)
    print("reference alignment", eq[:, -1], "median log10 gap", before[:, -1], after[:, -1])
    print("endpoint fraction", (before[-1,-1]-after[-1,-1])/(before[-1,-1]-before[0,-1]))
    # 终点差距与共同区间斜率是不同读数。后者从四种宽度都覆盖的 0.60 起点开始。
    start = clock[:, 2].max()
    first = np.array([[np.interp(start, c, f) for f in g.T] for c, g in zip(clock, gap)])
    growth = matched[:, :, -1] - first
    print("strictly increasing: endpoint / common interval",
          (np.diff(matched[:, :, -1], axis=0) > 0).all(0).sum(),
          (np.diff(growth, axis=0) > 0).all(0).sum())

    # 反向检查：用 W64 表查 W512，限共同区间；不把参照当作待估目标。
    test = [k for k, e in enumerate(eps) if e <= .60 and clock[3, k] <= clock[0, -1]]
    assert len(test) == 5
    for label, curves in [("log10 gap", gap), ("hard match", pair[:, :, 2:, 1])]:
        pred = np.array([np.interp(clock[3, test], clock[0], f) for f in curves[0].T]).T
        err0 = abs(curves[0, test] - curves[3, test])
        err1 = abs(pred - curves[3, test])
        print("transfer", label, "MAE", err0.mean(), err1.mean(), "improved", (err1 < err0).sum(), "/", err0.size)
    return eps[2:], before, after


def check_radius():
    k = {(r["version"], r["method"], r["rule"], float(r["epsilon"])):
         np.array([float(r[f"K_pool_{i}"]) for i in range(4)]) for r in rows("radial_curves.csv")}
    eps = [.03, .016, .01, .0063, .004, .0025, .0016, .001]
    names = ["copy", "parity2", "parity4"]
    z = pooled(np.array([[[k["results_v1", f"sphere{radius}", f, e] for f in names]
                          for e in eps] for radius in [72, 80, 88, 96]]))
    print("R72 at .01 vs R96 at .0025", names, z[0, eps.index(.01)], z[-1, eps.index(.0025)])
    for label, values in [("cost", z), ("slope", np.diff(z, axis=1))]:
        ordered = (np.diff(values, axis=-1) > 0).all(-1)
        print("sphere", label, ordered.sum(), "/", ordered.size)
        assert ordered.all()

    counts = rows("dec13_gain.csv")
    window = [.004, .001]
    depth = -np.log(np.expm1(window))
    for version, f in sorted({(r["version"], r["rule"]) for r in counts}):
        result = []
        for e, a in zip(window, depth):
            subset = [r for r in counts if r["version"] == version and r["rule"] == f and float(r["epsilon"]) == e]
            if f == "parity4" and e == .001:
                print(version, "parity4 conditional passes", sum(int(r["passed"]) for r in subset),
                      "/", sum(int(r["particles"]) for r in subset))
            shares = np.zeros(4)
            for r in subset:
                u, j = float(r["parent_epsilon"]), int(r["pool"])
                assert np.logaddexp(0, -a * .75) <= u < np.log(2)/16
                base = k[version, "sphere72", f, u][j]
                assert math.isclose(base, float(r["parent_cost_bits"]), abs_tol=1.e-8)
                shares[j] = int(r["passed"]) / int(r["particles"]) * 2**(-base)
            assert len(subset) == 4 and (shares > 0).all()
            result.append([pooled(k[version, "sphere72", f, e]), -np.log2(shares.mean()),
                           pooled(k["results_v1", "sphere96", f, e])])
        print(version, f, "R72 / output only / R96", np.diff(result, axis=0)[0]/np.diff(depth)[0])


def check_rule30():
    data = rows("dec13_rule30.csv")
    acc = {}
    for r in data:
        w, n, s = (int(r[h]) for h in ["width", "train_count", "seed"])
        e = float(r["epsilon"])
        lo, hi = float(r["bce_after"]), float(r["bce_before"])
        assert hi > e >= lo > 0 and float(r["train_exact_before"]) == float(r["train_exact_after"]) == 1
        t = math.log(hi/e) / math.log(hi/lo)
        acc[w, n, s, e] = (1-t)*float(r["probe_exact_before"]) + t*float(r["probe_exact_after"])
    assert len(acc) == len(data) == 324
    peak = max(float(r["max_recorded_probe"]) for r in data
               if r["train_count"] == "704" and r["width"] == "128")
    print("Rule30 n=704 W128 peak %", round(100*peak, 2))
    for n in sorted({j for w,j,s,e in acc}):
        v = np.array([[acc[w,n,s,e] for s in range(3)] for w,e in
                      [(128,.001),(128,1e-6),(128,1e-7),(2048,.001)]])
        print("Rule30", n, "mean %", (100*v.mean(1)).round(2))
        if n in (704, 832):
            print("seed ranges %", (100*np.column_stack((v.min(1), v.max(1)))).round(2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--figures", action="store_true")
    args = cli.parse_args()
    order = check_order()
    width = check_width()
    check_radius()
    check_rule30()
    if args.figures:
        from dec13_plot import draw
        draw(order, width)
