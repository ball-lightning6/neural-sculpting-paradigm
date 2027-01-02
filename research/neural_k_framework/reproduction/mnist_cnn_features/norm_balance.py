"""由正齐次重标度检查层间一、二阶必要条件，不用另跑采样器。"""
from pathlib import Path
import argparse
import numpy as np
from returned_norms import SEED, save, read_endpoints, SIGMA, sqnorm


def get(t):
    z = t.astype('f8') / SIGMA
    xx = np.stack(
        [
            sqnorm(z[:, :104]),
            sqnorm(z[:, 104:392]),
            sqnorm(z[:, 104:400]),
            sqnorm(z[:, 400:2400]),
            sqnorm(z[:, 400:]),
        ],
        1,
    )
    # 读出矩阵每一列及偏置在十类公共方向的正交投影；共 201 个自由度。
    common = np.column_stack((z[:, 400:2400].reshape(-1, 10, 200).sum(axis=1), z[:, 2400:].sum(axis=1)))
    zz = np.column_stack((xx, sqnorm(common) / 10))
    return np.column_stack([zz, xx ** 2, xx[:, 0] * xx[:, 1], xx[:, 2] * xx[:, 3]])


def compute(means):
    a, b, c, d, e, r = means[:, :6].T
    a2, b2, c2, d2, e2, ab, cd = means[:, 6:].T
    u = (b - a) / 184
    v = (d - c) / 1704

    def root(a):
        return np.sqrt(np.where(a > 0, a, np.nan))

    # 每条边的恒等式针对入边加本层偏置、出边不加下一层偏置。
    def check(p, q, pp, qq, pq, diff, si2, so2):
        x = p / si2
        y = q / so2
        m = x - y + diff
        second = pp / si2 ** 2 + qq / so2 ** 2 - 2 * pq / (si2 * so2) + 2 * diff * (x - y) + diff ** 2
        return m, second / (2 * (x + y))

    m12, ratio12 = check(a, b, a2, b2, ab, 184, 1.0, 1.0)
    m23, ratio23 = check(c, d, c2, d2, cd, 1704, 1.0, 1.0)
    # 同一层的权重和偏置一起乘尺度。用三条一阶矩条件做事后矩匹配。
    r3 = r / 201.0
    r2 = c / (d / r3 - 1704)
    r1 = a / (b / r2 - 184)
    _, moment12 = check(a, b, a2, b2, ab, 184, r1, r2)
    _, moment23 = check(c, d, c2, d2, cd, 1704, r2, r3)
    return dict(
        P1=a - 104 + (c - b) - 8 + (e - d) - 10,
        P2=c - 296 + (e - d) - 10,
        P3=e - 2010,
        H1=a - 104,
        W2=b - 288,
        H2=c - 296,
        W3=d - 2000,
        H3=e - 2010,
        gap12=m12,
        gap23=m23,
        fluct12=ratio12,
        fluct23=ratio23,
        s12=root(u),
        s23=root(v),
        s12sq=u,
        s23sq=v,
        s23_minus_s12=root(v) - root(u),
        null_s=root(r3),
        null_energy=r,
        fit_conv1=root(r1),
        fit_conv2=root(r2),
        fit_head=root(r3),
        fitted_fluct12=moment12,
        fitted_fluct23=moment23,
    )


def main(archive, out):
    groups = {}
    pools = []
    for tag, j, t, ce in read_endpoints(archive, out):
        m = get(t)
        if j >= 0:
            m = m.mean(0, keepdims=True)
            pools.append(dict(group=tag, pool=j, **{k: arr[0] for k, arr in compute(m).items()}))
        groups.setdefault(tag, []).append(m)
    by = {k: np.vstack(kv) for k, kv in groups.items()}
    by['SMC'] = np.vstack([by['A'], by['B']])
    rng = np.random.default_rng(SEED)

    def draws(n):
        return rng.multinomial(n, np.full(n, 1 / n), size=10000) / n

    wa, wb, wt = draws(12), draws(12), draws(64)
    estimates = []
    summary = []
    for tag, m in by.items():
        samp = (
            (wa @ by['A'] + wb @ by['B']) * 0.5
            if tag == 'SMC'
            else (wa if tag == 'A' else wb if tag == 'B' else wt) @ m
        )
        measure = compute(np.vstack([m.mean(0), samp]))
        summary.append(dict(group=tag, **{k: v[0] for k, v in measure.items()}))
        for k, v in measure.items():
            interval = np.quantile(v[1:], [0.025, 0.975]) if np.isfinite(v[1:]).all() else ('', '')
            estimates.append(dict(group=tag, metric=k, estimate=v[0], lo=interval[0], hi=interval[1]))
    save(out / 'norms' / 'balance.csv', summary)
    save(out / 'norms' / 'per_pool_balance.csv', pools)
    save(out / 'norms' / 'balance_intervals.csv', estimates)
    for r in summary:
        print(r['group'], np.round([x for x in list(r.values())[1:]], 3))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('archive', type=Path)
    ap.add_argument('folder', type=Path)
    args = ap.parse_args()
    main(args.archive, args.folder)
