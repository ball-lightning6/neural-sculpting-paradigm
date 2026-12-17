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


if __name__ == "__main__":
    check_tables()
    check_predictions()
    check_integrals()
