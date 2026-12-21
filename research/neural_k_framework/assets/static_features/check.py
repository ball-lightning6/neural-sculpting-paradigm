"""从公开表核对特征实验，并直接构造反例和概率下界。需要 NumPy、SciPy。"""
import csv
from itertools import product
from math import expm1, lgamma, log, sqrt, tanh
from pathlib import Path

import numpy as np
from scipy.special import roots_hermitenorm
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent
METHODS = ("pool", "chain", "sgd", "white", "adam")
SIGNS = (-1, 1)
X = np.array(list(product(SIGNS, repeat=5)), dtype=float)
c, x1, x2, x3, x4 = X.T
original = np.where(c > 0, x1*x2, x3*x4)
swapped = np.where(c < 0, x1*x2, x3*x4)


def rows(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_twins():
    # 两种分解的 gamma 平方和相同。两半表各有一项贡献相消。
    def coeff(t):
        return tanh(t) - (tanh(t + 4) + tanh(t - 4))/2

    m = -log(expm1(.004))
    gain = m/coeff(2)
    head = np.full(16, -gain)
    bias = 4*gain*(2*tanh(2)-coeff(2))
    for scale in (.7, 1.):
        records = [r for r in rows("twins") if float(r["encoding"]) == scale]
        tests = [r for r in rows("twins_flip") if float(r["encoding"]) == scale]
        assert len(records) == len(tests) == 2
        inputs = np.column_stack([c, scale*x1, scale*x2, x3, x4, np.ones(32)])
        norms, masks = [], []
        for record, measured, pair in zip(records, tests, [(4., 4.), (.01, sqrt(32-.01**2))]):
            params = []
            for gamma, context, side, sign in product(pair, (1, -1), (1, -1), SIGNS):
                row = np.zeros(6)
                row[0] = context*(2-side*gamma)/2
                row[5] = (2+side*gamma)/2
                if context == 1:
                    row[1:3] = sign*2/scale
                else:
                    row[3:5] = sign*2
                params.append(row*sqrt(5))
            w = np.array(params)
            h = np.tanh(inputs@w.T / sqrt(5))
            selected = abs(w[:, 0]) > abs(w[:, -1])
            z = (h@head+bias)/4
            flip = (h@np.where(selected, -head, head)+bias)/4
            norms.append(np.linalg.norm(w, axis=0))
            masks.append(selected)
            np.testing.assert_allclose(z, m*original, atol=1e-11)
            assert selected.sum() == 8
            np.testing.assert_allclose(
                [np.linalg.norm(w), np.linalg.norm(np.r_[head, bias]), (coeff(pair[0])+coeff(pair[1]))/(4*coeff(2))],
                [float(record[k]) for k in ("hidden_norm", "readout_norm", "off_same")], atol=1e-10)
            np.testing.assert_allclose(
                [(swapped*flip > 0).mean(), flip.mean(), (swapped*flip).mean(), flip.min(), flip.max()],
                [float(measured[k]) for k in ("corrected", "offset", "signal", "logit_min", "logit_max")], atol=1e-10)
            print("Constructed", scale, pair, "after flip", (swapped*flip > 0).mean())
        np.testing.assert_allclose(*norms, atol=1e-11)
        np.testing.assert_array_equal(*masks)


def check_bound():
    # 113 维可行球：逐行检查构造、Lipschitz 常数以及球内最小密度。
    margin, a, radius = 5.78, 1.4, .03
    g = 3*tanh(a) - tanh(3*a)
    params, head = [], []
    for p, i, j, _ in product(SIGNS, SIGNS, SIGNS, range(2)):
        row = np.zeros(6)
        row[0], row[-1] = -p/2, -.5
        if p == 1:
            row[1:3] = (i, j)
        else:
            row[3:5] = (i, j)
        params.append(row*a*sqrt(5))
        head.append(2*margin*i*j/g)
    h = np.tanh(np.column_stack([X, np.ones(32)])@np.array(params).T/sqrt(5))
    np.testing.assert_allclose(original*(h@head)/4, margin, atol=1e-12)
    weights = np.r_[np.ravel(params), head, 0.]
    n = len(weights)
    lipschitz = sqrt(17 + (6/5)*np.dot(head, head))/4
    assert n == 113 and np.linalg.norm(weights) < 34.23 and lipschitz < 7.72
    assert margin-7.72*radius > -log(expm1(.004))
    log_z = n*log(radius)-(34.23+radius)**2/2-n*log(2)/2-lgamma(1+n/2)
    assert log_z > -1200 and -log(expm1(.008)) > 4.82
    upper = (log(2)-4.82**2/(2*.008)+1200)/log(10)
    assert upper < -100
    # 核期望：同一情境含四个符号、一个开关、一个偏置；行距 d 对应相关度 1-d/3。
    x, w = roots_hermitenorm(100)
    w /= w.sum()
    def kernel(rho):
        y = rho*x[:, None] + sqrt(1-rho*rho)*x[None, :]
        return (w*np.tanh(sqrt(6/5)*x)) @ np.tanh(sqrt(6/5)*y) @ w
    energy = (kernel(1)-3*kernel(1/3))/16
    assert abs(energy-.001956) < .000001
    print("Prior energy %.8f; log lower bound %.2f; conditional log10 upper bound %.2f" %
          (energy, log_z, upper))


def check_five():
    flip = {(r["method"], r["metric"]): float(r["value"]) for r in rows("swap")}
    controls = rows("exact")
    assert sum(int(r["total_subsets"]) for r in controls) == 4227522
    assert sum(round(float(r["above_mean"])*int(r["n"])) for r in controls) == 378
    for record in controls:
        method = record["method"]
        assert flip[method, "exact"] == 0
        np.testing.assert_allclose(flip[method, "swap"]-float(record["random_exact"]), float(record["difference"]))

    def table(name):
        return {(r["method"], float(r["encoding"]), r["contrast"], r["metric"]): float(r["value"])
                for r in rows(name)}

    stats, heads = table("tasks"), table("heads")
    for method in ("init",) + METHODS:
        ratios = [50*sum(stats[method, 1., "0", attr+"_"+key+"_R"] for attr in ("u", "v"))
                  for key in ("used", "unused", "cross")]
        print(method, "used, unused, cross (%)", np.round(ratios, 4))
        if method == "init":
            continue
        for context in ("-0.5", "0", "+0.5"):
            d = stats[method, .7, context, "u_unused_R"] - stats[method, .7, context, "v_unused_R"]
            np.testing.assert_allclose(d, stats[method, .7, context, "D"], atol=1e-10)
        effect = stats[method, .7, "+0.5", "D"]-stats[method, .7, "-0.5", "D"]
        np.testing.assert_allclose(effect, stats[method, .7, "effect", "D"])
        np.testing.assert_allclose(flip[method, "same_on"] + flip[method, "rev_on"], 1.)
        np.testing.assert_allclose((flip[method, "conflicts"]+flip[method, "matched_rows"])/2,
                                   flip[method, "swap"])
        print(method, "swap %.2f%%, random %.2f%%; D %.2f pp, heads %.2f pp" %
              (100*flip[method, "swap"], 100*flip[method, "random"], 100*effect,
               100*heads[method, .7, "effect", "D_probe"]))
    for r in rows("routes"):
        np.testing.assert_allclose(float(r["pool"])-float(r["value"]), float(r["between"])+float(r["within"]), atol=1e-10)
    for r in rows("drift"):
        np.testing.assert_allclose(float(r["late"])-float(r["early"]), float(r["value"]), atol=1e-10)
    for method in METHODS[2:]:
        data = {r["metric"]: r for r in rows("ablation") if r["method"] == method}
        for col in ("predicted", "replicate", "actual"):
            def impact(part):
                return float(data[part+"_select_signed"][col])-float(data[part+"_match_signed"][col])
            assert impact("task") > 0 > impact("other")
        print("Target vs matched (pp)", method, round(100*impact("task"), 2), round(100*impact("other"), 2))


def check_tests():
    # 检验单位为区组；置换表用加一修正。按原设计分别进行 Holm 校正。
    for name in ("counts", "permutation", "offsets"):
        records = rows(name)
        ps = []
        for r in records:
            n = int(r["n"])
            if name == "permutation":
                p = (int(r["exceed"])+1)/(n+1)
            else:
                p = binomtest(int(r["positive"]), n, .5, alternative="greater").pvalue
            np.testing.assert_allclose(p, float(r["p"]), rtol=1e-8, atol=0)
            ps.append(p)
        order = np.argsort(ps)
        corrected = np.maximum.accumulate(np.array(ps)[order]*np.arange(len(ps), 0, -1))
        np.testing.assert_allclose(corrected.clip(max=1), [float(records[i]["holm"]) for i in order], atol=0)
        print(name, "Holm p", corrected)
    for r in rows("geometry"):
        if r["contrast"] == "static_mean":
            ratio = float(r["norm_left"])/float(r["norm_right"])
            error = sqrt(1+ratio**2-2*ratio*float(r["cos"]))
            np.testing.assert_allclose(error, float(r["rmse_right"]), atol=1e-7)
            print(r["view"], r["method"], "cosine %.4f, relative error %.2f%%" % (float(r["cos"]), error*100))
    for row in rows("usefulness"):
        np.testing.assert_allclose(float(row["actual"])-float(row["static"]), float(row["difference"]), atol=1e-8)


def check_path():
    branches = {r["name"]: r for r in rows("branches")}
    for r in rows("effects"):
        if r["contrast"] in ("RR-WW", "early_same_W", "early_same_R"):
            a, b = {"RR-WW": ("RR", "WW"), "early_same_W": ("RW", "WW"),
                    "early_same_R": ("RR", "WR")}[r["contrast"]]
            delta = float(branches[a][r["target"]])-float(branches[b][r["target"]])
            np.testing.assert_allclose(delta, float(r["estimate"]), atol=1e-7)
    for r in rows("breakdown"):
        np.testing.assert_allclose(float(r["error"]), float(r["average_error"])+float(r["disagreement"])/2)
    for r in rows("votes"):
        np.testing.assert_allclose(float(r["committee"])-float(r["individual"]), float(r["gain"]), atol=1e-8)
        print(r["group"], "one %.2f%%; 16 votes %.2f%%" % (100*float(r["individual"]), 100*float(r["committee"])))
    low = [r for r in rows("pressure") if r["folder"].startswith("low")]
    print("Class directions, prior / observed / inferred:",
          np.mean([float(r["observed"])-float(r["excess"]) for r in low]),
          np.mean([float(r["observed"]) for r in low]), np.mean([float(r["inferred"]) for r in low]))


def check_relations():
    for r in rows("complements"):
        good, bad = np.exp([-float(r["F_right"]), -float(r["F_same"])])
        p = good/(good+bad)
        np.testing.assert_allclose([p, 2*(1-p), 1.5-p],
            [float(r[k]) for k in ("correctMass", "flipBCE", "redrawBCE")], atol=1e-12)
        joint = .5*np.array([[1-p, p], [p, 1-p]])
        np.testing.assert_allclose(joint.sum(0), [.5, .5])
        np.testing.assert_allclose(joint.sum(1), [.5, .5])

    # 枚举开关而不先指定冲突位置。每个选中边集合都检查冲突数直方图。
    def histogram(mask, odd, split):
        n = 5 if split else 4
        switches = np.array(list(product((0, 1), repeat=n)))
        violations = switches[:, :4] ^ switches[:, [1, 2, 3, 4 if split else 0]]
        violations[:, 3] ^= odd
        selected = [i for i in range(4) if mask & (1 << i)]
        return np.bincount(violations[:, selected].sum(1), minlength=5) / len(switches)

    subsets = rows("ring_subsets")
    assert {int(r["mask"]) for r in subsets} == set(range(1, 16))
    for r in subsets:
        mask = int(r["mask"])
        even, odd = [histogram(mask, k, False) for k in (0, 1)]
        assert int(np.array_equal(even, odd)) == int(r["same"]) == int(mask != 15)
        for k in (0, 1):
            np.testing.assert_allclose(histogram(mask, k, True), (even+odd)/2)
    for r in rows("ring"):
        a, b, split = np.exp([-float(r[k]) for k in ("F_ok", "F_odd", "F_split")])
        np.testing.assert_allclose([split/a, split/b, 2*split/(a+b)],
            [float(r["rescue_ok"]), float(r["rescue_odd"]), 1.], atol=1e-10)
    print("Cycle at the tightest threshold, split / original:", split/a, split/b)


def check_same_sign():
    # 任意正比例重标不改变实际强度；两种积分路径另行比较，不重做原积分。
    rng = np.random.default_rng(127)
    inputs = rng.normal(size=(4, 3))
    readout = np.array([1., 2., -3., -4.])
    x = np.array(list(product(SIGNS, repeat=3))).T
    def response(w, v):
        norm = np.linalg.norm(w, axis=1)
        strength = v * norm
        activations = np.maximum(0., (w/norm[:, None]) @ x)
        return strength @ activations, strength[[1, 0, 3, 2]] @ activations
    scale = np.array([.4, 2., 3., .6])
    np.testing.assert_allclose(response(inputs, readout), response(inputs*scale[:, None], readout/scale))
    for name, keys in [("reconnections", ("sign", "still", "balancedStill")), ("unit_swap", ("sign", "still"))]:
        table = rows(name)
        for t in sorted({float(r["t"]) for r in table}):
            data = [r for r in table if float(r["t"]) == t]
            for key in keys:
                a, b = [r for r in data if r[key]]
                gap = abs(float(a[key])-float(b[key]))
                se = np.hypot(float(a[key+"_se"]), float(b[key+"_se"]))
                assert gap < 4*se + 1e-8
            assert all(float(r["still"]) <= float(r["sign"]) for r in data if r["still"])
            print("Swap", name, "t", round(t, 4), "all correct / still qualify:",
                  [(round(float(r["sign"]), 4), round(float(r["still"]), 4)) for r in data if r["still"]])


if __name__ == "__main__":
    check_twins()
    check_bound()
    check_five()
    check_tests()
    check_path()
    check_relations()
    check_same_sign()
