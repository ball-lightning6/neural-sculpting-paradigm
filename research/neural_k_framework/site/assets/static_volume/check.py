"""复算两点模型并核对专题汇总。用法：在解压目录运行 python check.py（NumPy、SciPy）。"""
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import erf, log_ndtr, logsumexp, roots_legendre
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def grid(s, cap):
    # a 服从截断半正态；另一个积分变量是公共读出坐标的绝对值。
    x, w = roots_legendre(176)
    # q 很大时质量集中在上限附近，二次换元在这里加密节点。
    a = cap * (1 - ((1 + x) / 2)**2)
    log_weight = (np.log(w * cap * (1 + x) / 2 * np.sqrt(2 / np.pi) / s)
                  - (a / s)**2 / 2 - np.log(erf(cap / (np.sqrt(2) * s))))
    z, p = roots_legendre(92)
    z = (z + 1) * 7
    log_p = np.log(p * 7 * np.sqrt(2 / np.pi)) - z**2 / 2
    c = np.cosh(np.outer(np.sqrt(1 - a**2), z))
    return a, log_weight, log_p, c


def integrate(q, s=.07, cap=1.):
    a, log_w, log_p, c = grid(s, cap)
    t = -np.log(np.logaddexp(0., -q))

    def log_pass(depth):
        # 两行裕量 M±B。平均 BCE 门槛等价于 u²+2cosh(B)u <= exp(2ε)-1，u=exp(-M)。
        r = np.expm1(2 * np.exp(-depth))
        min_m = np.log(c + np.sqrt(c*c + r)) - np.log(r)
        return logsumexp(log_ndtr(-min_m / a[:, None]) + log_p, axis=1)

    # 独立复核：对组内对数概率做中心差分，未用总曲线反推两个分项。
    dt = max(.002, t * .0001)
    left, mid, right = [log_pass(t + d) for d in (-dt, 0, dt)]
    k = (left - right) / (2 * dt)
    dk = (2 * mid - left - right) / dt**2
    log_v = logsumexp(log_w + mid)
    w = np.exp(log_w + mid - log_v)
    mean = w @ a
    slope = w @ k
    # mid 是给定 a 后读出达标概率的自然对数；mid-log_v 为对数密度比。
    return dict(F=-log_v, hidden_bits=w @ (mid - log_v) / np.log(2),
                readout_bits=-(w @ mid) / np.log(2),
                k=slope, fixed=w @ dk, selection=w @ ((k - slope)**2),
                a=mean, sd_a=np.sqrt(w @ ((a - mean)**2)))


def check_integrals():
    window = rows("window")
    for r in window:
        result = integrate(float(r["q"]))
        hidden = result.pop("hidden_bits")
        readout = result.pop("readout_bits")
        np.testing.assert_allclose(hidden + readout, float(r["F"]) / np.log(2), rtol=1e-8)
        if any(np.isclose(float(r["eps"]), e, atol=0) for e in (.01, .001, 1e-6, 1e-8, 1e-10)):
            print("BCE %.1g: hidden %.4f + readout %.4f = %.4f bits" %
                  (float(r["eps"]), hidden, readout, hidden + readout))
        for key, value in result.items():
            np.testing.assert_allclose(value, float(r[key]), rtol=3e-6, atol=2e-6)
    errors = []
    for r in rows("caps"):
        s, cap = float(r["s"]), float(r["cap"])
        q0 = cap**2 / s

        def residual(q):
            m = integrate(q, s, cap)
            return m["selection"] / m["fixed"] - (1 - 2 / np.pi)

        turn = brentq(residual, q0 - cap, q0 + cap)
        np.testing.assert_allclose([q0, turn], [float(r["predict"]), float(r["crossing"])], rtol=2e-6)
        errors.append(abs(turn / q0 - 1))
    print("Two-point model:", len(window), "thresholds,", len(errors), "caps; max offset %.3f%%" % (100 * max(errors)))


def column(records, field):
    return np.array([float(r[field]) for r in records])


def check_predictions():
    # 两档 K 均以 bit 计；局部曲率则按自然对数深度求导。
    geometry = rows("geometry")
    by_arch = list(dict.fromkeys(r["arch"] for r in geometry))
    assert len(by_arch) == 8 and len(geometry) == 56
    passed = 0
    for arch in by_arch:
        group = [r for r in geometry if r["arch"] == arch]
        assert len({r["key"] for r in group}) == 7
        predicted, measured = [(column(group, p + "_late") - column(group, p + "_early")) / np.log2(10)
                                for p in ("geometry", "full")]
        err = abs(predicted / measured - 1)
        rank = spearmanr(predicted, measured).statistic
        passed += int(err.mean() < .05 and err.max() <= .10 and rank >= .90)
        print(arch, "mean %.2f%%  max %.2f%%  rank %.3f" % (100*err.mean(), 100*err.max(), rank))
    deviation = abs(column(geometry, "geometry_late") - column(geometry, "full_late"))
    print("Geometry: %d/8 passed, median absolute cost error %.3f bits" % (passed, np.median(deviation)))
    assert passed == 6

    forecast = rows("forecast")
    assert len(forecast) == 36
    for depth in ("1", "2"):
        group = [r for r in forecast if r["hidden_layers"] == depth]
        assert len({r["rule"] for r in group}) == 18
        delta = column(group, "full_late") - column(group, "full_early")
        slope = delta / np.log2(10)
        local = column(group, "local")
        curvature = column(group, "fixed") - column(group, "selection")
        predicted = local + curvature * np.log(10) / 2
        np.testing.assert_allclose(predicted, column(group, "forecast"), rtol=1e-10)
        estimates = [column(group, "history"), local, predicted]
        errors = np.median(abs(np.array(estimates) / slope - 1), axis=1) * 100
        print(depth, "hidden: median errors %.2f%%, %.2f%%, %.2f%%" % tuple(errors))
        i = next(i for i, r in enumerate(group) if r["rule"] == "0x0ff0")
        print("XOR2 predicted vs measured: slope %.4f vs %.4f, increment %.4f vs %.4f bits"
              % (predicted[i], slope[i], predicted[i] * np.log2(10), delta[i]))


def check_tables():
    panel = rows("freeze")
    assert len({r["rule"] for r in panel}) == len(panel) == 1992
    weights = [int(r["orbit"]) for r in panel]
    assert sum(weights) == 65536
    assert all(int(r["feasible"]) + int(r["excluded"]) == int(r["pairs"]) == 32 for r in panel)
    assert sum(int(r["excluded"]) for r in panel) == 63677
    for k in ("feasible", "feasible_plus10"):
        print(k, "%.4f%%" % (100 * np.average([int(r[k])/32 for r in panel], weights=weights)))
    for r in rows("directions"):
        slope = (float(r["K_late"]) - float(r["K_early"])) / np.log2(10)
        np.testing.assert_allclose(slope, float(r["slope"]), rtol=1e-7)
        count = (float(r["n_eff_early"]) + float(r["n_eff_late"])) / 2
        rate = (float(r["average_late"]) - float(r["average_early"])) / np.log2(10)
        print(r["rule"], "participation %.3f  rate %.3f  slope %.3f" % (count, rate, slope))
    data = rows("interventions")
    assert len({(r["graph"], r["act"], r["task"], r["knob"]) for r in data}) == len(data) == 80
    for suffix in ("", "_B"):
        correct = sum(float(r["local"+suffix]) * float(r["actual"+suffix]) > 0 for r in data)
        assert correct == 79
        print("Direction", "pressure B" if suffix else "ln V", correct, "/", len(data))
    for r in rows("balance"):
        if r["graph"] == "loop":
            correction = sum(i*float(r["corr"+str(i)]) for i in (1, 2, 3))
            np.testing.assert_allclose([float(r["Wnom"]), float(r["dW"])],
                                       [float(r["A"]) + 3*float(r["B"]), correction], atol=1e-10)
    depth = rows("depth")
    for arch in sorted({r["arch"] for r in depth}):
        ratios = [float(r["late"])/float(r["early"]) for r in depth if r["arch"]==arch and r["key"]!="constant"]
        assert len(ratios) == 6
        print(arch, "mean slope ratio %.4f" % np.mean(ratios))
    for r in rows("mnist"):
        # 误差分母是实测变化的范数。10×10 展示矩阵不能替代 500×500 原矩阵。
        ratio = float(r["ratio"])
        rel = np.sqrt(1 + 1/ratio**2 - 2*float(r["cos"])/ratio)
        np.testing.assert_allclose(float(r["rel"]), rel, atol=1e-7)


def check_windows():
    # 将单元弹性积分成两个窗口的均价，不能把端点比、割线比与绝对概率混用。
    data = rows("response")
    both = [r for r in data if r["all_ok"] == "1"]
    clean = [r for r in both if r["clean"] == "1"]
    assert (len(data), len(both), len(clean)) == (1992, 1991, 998)
    t0, t1, t2 = -np.log([.01, .004, .001])
    for group in (both, clean):
        for field, prediction in (("fix", "frozen"), ("alpha", "joint")):
            a = 1 + column(group, field)
            early = (1 - (t0/t1)**a) / (t1 - t0)
            late = ((t2/t1)**a - 1) / (t2 - t1)
            np.testing.assert_allclose(np.log(late/early), column(group, prediction), atol=1e-9)
        d = column(group, "obs")
        joint = abs(column(group, "joint") - d)
        err = [abs(column(group, "frozen") - d), abs(d), abs(d - .02), joint,
               abs(column(group, "half0") - column(group, "half1"))]
        print("Backtest", len(group), "median |error| (fixed, zero, .02, joint, pool split):",
              np.round(np.median(err, axis=1), 5), "wins vs .02:", sum(joint < abs(d - .02)))
    slopes, truth = [column(clean, k) for k in ("rate", "truth")]
    print("Clean: elasticity fixed vs joint", np.median(column(clean, "fix")), np.median(column(clean, "alpha")))
    print("Median slope error %.3f%%; volume-ratio factor %.2f" %
          (100*np.median(abs(slopes/truth - 1)), 10**np.median(abs(slopes - truth))))
    assert sum(joint < abs(d - .02)) == 647

    for task in ("xor", "bit"):
        curve = [r for r in rows("groups") if r["task"] == task]
        assert len(curve) == 6 and all(r["ok"] == "1" for r in curve)
        print("Grouped", task, "strong fraction", column(curve, "active")[[0, 3, 5]],
              "normalized slopes", column(curve, "K")[[0, 3, 5]])
    screened = [r for r in rows("stress") if r["ok"] == "1"]
    ran = [r for r in screened if float(r["budget"]) < 0]
    counts = [sum(abs(np.log(column(ran, k))) <= .10) for k in ("halves", "ratio", "span")]
    assert (len(ran), counts) == (259, [186, 83, 74])
    print("Screened archive:", len(ran), "passes for halves / endpoints / all nodes", counts)
    by_case = {}
    for r in screened:
        key = (r["n"], r["rule"], r["g"])
        by_case.setdefault(key, {})[float(r["budget"])] = float(r["ratio"])
    same_cases = [r for r in by_case.values() if len(r) == 4]
    assert len(same_cases) == 195
    for budget in (-1, 1.15, 2, 5):
        ratios = np.log([r[budget] for r in same_cases])
        print("Common cases", budget, "decrease, flat, increase:",
              sum(ratios < -.1), sum(abs(ratios) <= .1), sum(ratios > .1))
    rms = rows("normalization")
    np.testing.assert_allclose(column(rms, "last") / column(rms, "first"), column(rms, "ratio"))
    print("RMS endpoint ratios (fixed G, S; adjustable G, S)", column(rms, "ratio"))


def check_five_bits():
    all_rows = rows("five")
    good = [r for r in all_rows if r["good"] == "1"]
    assert len({(r["arch"], r["task"]) for r in all_rows}) == 77 and len(good) == 59

    def classes(values):
        log_ratio = np.log(values)
        return np.where(abs(log_ratio) <= .10, 0, np.sign(log_ratio))

    for records in (all_rows, good):
        pred = (1 + np.log(10)/column(records, "U"))**(1-column(records, "Q"))
        actual = column(records, "K1")/column(records, "K0")
        np.testing.assert_allclose(pred, column(records, "pred"))
        np.testing.assert_allclose(actual, column(records, "truth"))
        hit = classes(pred) == classes(actual)
        np.testing.assert_array_equal(hit, column(records, "pred_class"))
        clear = classes(actual) != 0
        print("Five bits:", len(records), "median error %.3f%%; flat baseline %.3f%%" %
              (100*np.median(abs(pred/actual-1)), 100*np.median(abs(1/actual-1))),
              "directions", sum((pred[clear]-1)*(actual[clear]-1) > 0), "/", sum(clear),
              "classes", sum(hit), "/", len(records))
    assert [(r["arch"], r["task"]) for r, ok in zip(good, hit) if not ok] == [
        ("T2", "single"), ("R2", "constant")]


def check_resources():
    pack = rows("resources")
    assert len(pack) == 131
    move = column(pack, "r_full") * 100
    counts = [sum(move <= limit) for limit in (.5, 1, 2)]
    assert counts == [9, 109, 131]
    print("Gains, probe shift (pp), threshold counts:",
          np.median(column(pack, "growth")), np.median(move), counts)
    all_rows = rows("margins")
    hard = [r for r in all_rows if int(r["i"]).bit_count() >= 3]
    assert len(hard) == 5
    delta = column(hard, "late") - column(hard, "early")
    print("Exception and neighbors, loss shares, margin change range:",
          [column(hard, k).sum() for k in ("share0", "share1")], delta.min(), delta.max())
    for scale in (10, 12.5):
        for depth in (1, 2, 3):
            r = sorted((x for x in rows("reserves") if float(x["s"]) == scale and int(x["depth"]) == depth),
                       key=lambda x: int(x["g"]))
            bends = column(r, "first") - column(r, "k0")
            np.testing.assert_allclose(bends, column(r, "bend"), atol=1e-9)
            assert bends[0] > bends[1] > bends[2]
            print("RMS, layers, holdout bends:", scale, depth, np.round(bends, 4))


def check_coordination():
    trials = rows("sharing")
    keys = {(r["g"], r["f"]) for r in trials if r["both"] == "1"}
    assert (len(trials), sum(column(trials, "prior_ok")), sum(column(trials, "ok")), len(keys)) == (48, 38, 42, 35)
    sub = [r for r in trials if (r["g"], r["f"]) in keys]
    nodes = [r for r in rows("sharing_nodes") if (r["g"], r["f"]) in keys]
    assert len(nodes) == 3 * len(keys)
    actual = column(sub, "reader")
    errors = 100 * np.array([np.median(abs(column(nodes, "predK")/column(nodes, "K") - 1)),
                             np.median(abs(column(sub, "pred") - actual)), np.median(abs(.5 - actual))])
    np.testing.assert_allclose(errors, [.745, .517, 14.15], atol=.005)
    print("35 paired passes: local error (%), share error (pp), half baseline (pp)", errors)
    locked = [r for r in rows("budgets") if r["Spair"] == r["Ppair"] == "1"]
    assert len(locked) == 13
    for field, pred in (("S", "l"), ("P", "p")):
        effect = column(locked, field) - column(locked, "G")
        assert min(effect) > 0
        prediction = column(locked, pred)
        reported = effect/prediction - 1
        np.testing.assert_allclose(reported, column(locked, field+"err"), atol=1e-9)
        print(field, "median budget error (predicted / measured denominators) %.2f%% / %.2f%%" %
              (100*np.median(abs(reported)), 100*np.median(abs(prediction/effect - 1))))
    for target in ("matrix", "per_net", "gram"):
        tests = [r for r in rows("transport") if r["target"] == target and r["ok"] == "1"]
        assert len(tests) == 20
        print(target, "median cosine %.4f; residual squared %.2f%%" % (np.median(column(tests, "cos")),
              100*np.sum(column(tests, "diff")**2)/np.sum(column(tests, "frob")**2)))


def check_cnn():
    for r in rows("cnn"):
        if r["tag"] != "combined":
            continue
        task = r["task"]
        data = [p for p in rows("cnn_steps") if p["task"] == task and p["ok"] == "1"]
        k = column(data, "k")
        assert len(k) == 9
        np.testing.assert_allclose([k[-1]/k[0], k.max()/k.min(), float(r["H"])*float(r["O"])],
                                   [float(r[c]) for c in ("ratio", "span", "M")], rtol=1e-6)
        print("1D CNN", task, "increase (%): frozen, forecast, measured",
              [round(100*(float(r[c])-1), 2) for c in ("frozen_ratio", "prior_ratio", "ratio")],
              "within tolerance:", np.log(k.max()/k.min()) <= .10)
    for r in rows("cnn_integral"):
        np.testing.assert_allclose(float(r["back"])/float(r["front"]), float(r["half"]), atol=1e-8)


def check_comparisons():
    for r in rows("order"):
        n = int(r["n"])
        assert int(r["pairs"]) == n*(n-1)//2
        agreement = 1 - int(r["flips"])/int(r["pairs"])
        np.testing.assert_allclose(agreement, float(r["concordance"]), atol=1e-7)
        print("Rank", r["method"], "%.3f%% concordant;" % (100*agreement),
              r["flips_5"], "/", r["pairs_5"], "reversals with 5% gap")
    for r in rows("completions"):
        print(r["sample"], "winner retention %.3f%%; with 5%% gap %.3f%%" %
              (100*(1-int(r["changed"])/int(r["panels"])), 100*(1-int(r["gap05_changed"])/int(r["gap05"]))))
    duels = {(r["tag"], float(r["cut"])): r for r in rows("duels")}
    for r in rows("pairing"):
        assert int(r["flip"]) == int(r["n"]) == 256
        group = [duels[r["pair"]+"_"+d, .001] for d in ("11", "21", "12")]
        print("Left matches (%)", r["pair"], 100*column(group, "adam"))
        gaps = column(group[:2], "full_c") - column(group[:2], "full_s")
        assert gaps[0] > 0 > gaps[1]
    # 保留违反必要包含关系的采样诊断，不把直达估计当成真值。
    direct = float(duels["par_21", .003]["direct_K"])
    full = float(duels["par_21", .001]["full_c"])
    assert direct > full
    print("WARNING as reported: nested costs out of order, %.2f vs %.2f bits" % (direct, full))

    radius = {(r["rule"], int(r["R"])): r for r in rows("radii")}
    def gap(size, key):
        return float(radius["parity4", size][key]) - float(radius["copy", size][key])
    gaps = gap(72, "measured"), gap(96, "scaled"), gap(96, "measured")
    print("Radius gaps:", gaps, "scaling fraction", (gaps[0]-gaps[1])/(gaps[0]-gaps[2]))
    for w in (64, 128, 256, 512):
        records = [r for r in rows("width") if int(r["width"]) == w]
        assert len(records) == 19
        print(w, "reach, relative SD, relative 99th percentile",
              [np.median(column(records, k)) for k in ("reach", "cv", "p99")])
    for r in rows("equivalent"):
        print("Threshold", r["n"], "actual %.4f vs predicted %.4f" % (float(r["actual_e"]), float(r["pred_e"])))


def check_joint_feasibility():
    for r in rows("coverage"):
        v = 1 / (3 + 2*np.sqrt(int(r["n"])))
        np.testing.assert_allclose([float(r[k]) for k in ("firstChoice", "fixedPriority", "combineFirst")],
                                   [0, v, v], atol=1e-10)
    # 核对适用阈值，不把这个算术检查当作外部定理的证明。
    gamma = np.sqrt(2)-(1+np.sqrt(3))/2
    assert 2**(1-29*gamma) > .75 > 2**(1-30*gamma)

    curve = rows("adoption")
    cases = rows("coordination")
    assert [row["held"] for row in cases] == ["0", "1", "1", "1"]
    for row, (first, second) in zip(cases, [(9, 2), (8, 0), (5, 0), (3, 2)]):
        assert first + second/2 == float(row["alpha"])
        pairs = sorted((float(r["t"]), float(r["share"])) for r in curve if r["ties"] == row["ties"])
        crossings = [(x, y) for (x, p), (y, q) in zip(pairs, pairs[1:]) if p < .5 <= q]
        lo, hi = float(row["t_low"]), float(row["t_high"])
        assert crossings == [(lo, hi)] and lo <= float(row["estimate"]) <= hi
        inside = lo <= float(row["forecast"]) <= hi
        print("Wiring", row["ties"], "prospective" if int(row["held"]) else "retrospective",
              "bracket", lo, hi, "forecast inside:", inside)

    mixed = []
    for r in rows("mixing"):
        ratio = np.exp(float(r["F_E"])-float(r["F_I"]))
        np.testing.assert_allclose(ratio, float(r["ratio"]))
        if float(r["p"]) == 2**-14:
            mixed.append((float(r["t"]), ratio))
    first, last = min(mixed), max(mixed)
    assert first[1] > 1 > last[1]
    print("Direct / complementary, first and last:", first, last)


def check_budget_edge():
    data = rows("edge_powers")
    for tag in ("P", "Q"):
        for mode, power in [("full", 7), ("small", 9), ("critical", 7.5)]:
            group = sorted((r for r in data if r["tag"] == tag and r["mode"] == mode),
                           key=lambda r: float(r["delta"]))
            for a in group:
                if not a["doubling"]:
                    continue
                b, = [r for r in group if np.isclose(float(r["delta"])/float(a["delta"]), 2)]
                exponent = np.log2(float(b["V"])/float(a["V"])) + 9*np.log2(float(b["S"])/float(a["S"]))
                np.testing.assert_allclose(exponent, float(a["doubling"]), atol=1e-9)
            nearest = float(group[0]["doubling"])
            assert abs(nearest-power) < .04
            print("Reserve power", tag, mode, round(nearest, 5))


def check_norms():
    sphere = rows("norm_spheres")
    for scheme in ("free", "locked"):
        group = sorted((r for r in sphere if r["scheme"] == scheme), key=lambda r: float(r["radius"]))
        np.testing.assert_array_equal(column(group, "radius"), [48, 56, 72, 96])
        for target in ("parity2", "parity4"):
            gap = column(group, target) - column(group, "copy")
            assert np.all(np.diff(gap) < 0)
            print("Extra bits over copy:", scheme, target, gap.round(2))

    # 仅用 11 类校准；在相邻网格点间对 RMS 半径作分段线性插值。
    cal = rows("norm_calibration")
    x, y = column(cal, "unit"), column(cal, "sgd")
    alpha = (x @ y) / (x @ x)
    grid = [(1., x), (1.4, column(cal, "w14")), (1.75, column(cal, "w175")), (2.1, column(cal, "w21"))]
    trials = []
    for (lo, left), (hi, right) in zip(grid, grid[1:]):
        d = right - left
        t = np.clip((y-left) @ d / (d @ d), 0., 1.)
        trials.append((np.mean((left+t*d-y)**2), lo+t*(hi-lo)))
    sigma = round(min(trials)[1], 2)
    assert sigma == 1.75 and round(alpha, 5) == 1.13589
    print("Calibration: sigma, multiplier", sigma, alpha)

    def ids(data):
        return {int(r["rule"], 16) for r in data}

    def mape(pred, obs):
        return 100*np.mean(abs(pred/obs-1))

    hold = rows("norm_holdout")
    assert len(ids(cal)) == len(cal) == 11 and not ids(cal) & ids(hold)
    for eps, expected in [(.04, [10.85, 5.74, 4.29]), (.01, [12.45, 6.53, 3.33])]:
        group = [r for r in hold if float(r["eps"]) == eps]
        assert len(group) == len(ids(group)) == 22
        obs = column(group, "SGD")
        guesses = [column(group, k) for k in ("unit", "prior", "post")]
        np.testing.assert_allclose(guesses[0]*alpha, guesses[2])
        errors = [mape(v, obs) for v in guesses]
        ranks = [spearmanr(v, obs)[0] for v in guesses]
        np.testing.assert_allclose(errors, expected, atol=.005)
        if eps == .01:
            np.testing.assert_allclose(ranks, [.948, .932, .948], atol=.0005)
            assert np.all(guesses[0] < obs)
            np.testing.assert_allclose(mape(column(group, "prior_raw"), column(group, "SGD_raw")), 15.41, atol=.005)
        print("Held out:", eps, "MAPE (%)", np.round(errors, 2), "Spearman", np.round(ranks, 3))

    transfer = rows("norm_transfer")
    main = [r for r in transfer if r["panel"] == "main"]
    extra = [r for r in transfer if r["panel"] == "independent"]
    assert ids(main) == ids(hold) and len(main) == 22
    assert len(extra) == len(ids(extra)) == 64 and not (ids(hold) | ids(cal)) & ids(extra)
    for group, third, expected in [(main, "repeat", [12.29, 8.81, 8.93, 4.70]),
                                   (extra, "wide", [8.78, 4.33, 2.23, 4.28])]:
        errors = [mape(column(group, k), column(group, "sgd")) for k in ("unit", "fixed", third, "both")]
        np.testing.assert_allclose(errors, expected, atol=.005)
        print("Transfer:", len(group), "classes, MAPE (%)", np.round(errors, 2))
    np.testing.assert_allclose(mape(column(extra, "wide_raw"), column(extra, "sgd_raw")), 21.04, atol=.005)

    layers = rows("norm_layers")
    def panel(prior):
        return sorted((r for r in layers if r["prior"] == prior), key=lambda r: (r["rule"], r["epsilon"]))

    obs = panel("SGD")
    assert len({(r["rule"], r["epsilon"]) for r in obs}) == len(obs) == 6
    for name, expected in [("original", [.3175, .9690, 0.]), ("candidate", [.0250, .4234, .7031]),
                           ("repeat", [.0337, .4309, .6406])]:
        group = panel(name)
        assert [(r["rule"], r["epsilon"]) for r in group] == [(r["rule"], r["epsilon"]) for r in obs]
        stats = [np.mean(abs(column(group, k)-column(obs, k))) for k in ("mean_ratio", "raw_total")]
        stats.append(np.mean(column(group, "in90")))
        np.testing.assert_allclose(stats, expected, atol=.00005)
        print(name, "ratio MAE, raw norm MAE, coverage", np.round(stats, 4))

    methods = rows("norm_optimizers")
    assert len(methods) == 14 and np.all(column(methods, "n") == 1728)
    adam = next(r for r in methods if r["optimizer"] == "Adam_0.01")
    assert [int(adam[k+"_above_sgd"]) for k in ("H", "O", "raw", "R")] == [1728, 0, 1713, 239]
    init = {float(r["scale"]): r for r in rows("norm_init")}
    for scale, expected in [(1., [1728, 9.75, 39.72]), (8., [1705, 78.01, 83.88])]:
        np.testing.assert_allclose([float(init[scale][k]) for k in ("success", "start", "final")],
                                   expected, atol=.005)


def gate_counts():
    # 一列整数打包一组输入行的答案，第 i 位表示第 i 行。
    def candidates(a, b, mask):
        cells = (~(a | b) & mask, ~a & b, a & ~b, a & b)
        for op in range(16):
            out = np.zeros(np.broadcast(a, b).shape, dtype=np.int64)
            for i, cell in enumerate(cells):
                if op & (1 << i):
                    out |= cell
            yield out

    def counts(left, right, size):
        freq = np.zeros(size, dtype=np.int64)
        for result in candidates(left[:, None], right[None, :], size - 1):
            freq += np.bincount(result.ravel(), minlength=size)
        return freq

    left = np.array(list(candidates(0xff00, 0xf0f0, 0xffff)))
    right = np.array(list(candidates(0xcccc, 0xaaaa, 0xffff)))
    tree = counts(left, right, 65536)
    assert tree.sum() == 16**3 and np.count_nonzero(tree) == 520
    x, y, s = 0xf0, 0xcc, 0xaa
    xy = np.array(list(candidates(x, y, 255)))
    branch = np.concatenate(list(candidates(xy, s, 255)))
    five = counts(branch, branch, 256)
    assert five.sum() == 16**5 and np.all(five > 0)
    targets = [x ^ y ^ s, (x & y) | (x & s) | (y & s), (x & ~s) | (y & s)]
    assert five[targets].tolist() == [4192, 384, 256]
    print("Hard configurations: three gates", tree.sum(), "five gates", five[targets])
    return tree


def check_gates():
    tree = gate_counts()
    # 两类读出用超额损失，不能把 eps 当作原始分类交叉熵。
    windows = rows("gate_windows")
    votes = rows("gate_votes")
    for r in windows + votes:
        np.testing.assert_allclose(float(r["F"]), float(r["Kbits"])*np.log(2))
        np.testing.assert_allclose(np.exp(-float(r["t"])), float(r["eps"]), atol=0)
        assert float(r["peak"]) < .04 and float(r["minEss"]) >= 200
    grouped = {(r["name"], r["law"], round(float(r["eps"]), 6)): r for r in windows}
    assert len(windows) == len(grouped) == 36
    tasks = {r["label"]: r for r in rows("gate_rules")}
    assert len(tasks) == 8
    for row in tasks.values():
        np.testing.assert_allclose(tree[int(row["id"])], 4096 * 2**-float(row["hard"]))
        for law, key in (("gauss", "norm"), ("exp", "expo")):
            costs = [float(grouped[row["classId"], law, e]["Kbits"]) for e in (.01, .004, .001)]
            assert costs[0] < costs[1] < costs[2]
            np.testing.assert_allclose(costs[2] - costs[0], float(row[key]))
    factor = 2**(float(tasks["parity"]["norm"]) - float(tasks["AND4"]["norm"]))
    assert 356 < factor < 357
    pair = [tasks[k] for k in ("AND12", "AND13", "AND4")]
    assert all(int(r["warning"]) == 0 for r in pair)
    a, b, c = column(pair, "norm")
    assert a < c < b
    for key in ("mlp", "retest"):
        a, b, c = column(pair, key)
        assert a == b < c

    slopes = {}
    for r in votes:
        expected = np.log1p(np.exp(-5)) + 5*float(r["eps"])/(1+np.exp(5))
        np.testing.assert_allclose(float(r["actual"]), expected, rtol=1e-12)
        slopes[r["mode"], r["name"], r["t"]] = float(r["k"])/np.log(2)
    assert len(votes) == len(slopes) == 20
    ratios = []
    for t in sorted({r["t"] for r in votes}, key=float):
        shared, split = [slopes[m, "parity", t] - slopes[m, "AND13", t] for m in ("share", "split")]
        ratios.append(split/shared)
    assert len(ratios) == 5
    np.testing.assert_allclose(ratios, 2., atol=.01)
    print("AND4 odds gain vs parity", round(factor, 2), "split / shared slope gaps", np.round(ratios, 4))


if __name__ == "__main__":
    check_tables()
    check_predictions()
    check_integrals()
    check_windows()
    check_five_bits()
    check_resources()
    check_coordination()
    check_cnn()
    check_comparisons()
    check_joint_feasibility()
    check_budget_edge()
    check_norms()
    check_gates()
