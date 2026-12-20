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
