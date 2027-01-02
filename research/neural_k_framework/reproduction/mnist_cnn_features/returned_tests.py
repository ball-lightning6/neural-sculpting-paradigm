"""追加：跨模型相似性差异及整池、配对训练起点的分层重抽。"""
import os

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '2'

import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import numpy as np

NBOOT = 20000
SEED = 2027010206
LABELS = ['SGD_SGD', 'Adam_SGD', 'SMC_SGD', 'SMC_Adam', 'Adam_Adam', 'SMC_SMC']
TASKS = [
    'label_agreement',
    'matched_kernels',
    'gram1',
    'gram_raw',
    'gram',
    'residual3',
    'occlusion_raw',
    'occlusion',
    'contribution',
]
PAIRS = list(combinations(range(len(LABELS)), 2))


def save(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        w = csv.DictWriter(stream, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load(folder):
    data = {}
    for name in ['prediction_pairs', 'pairs']:
        with np.load(folder / (name + '.npz'), allow_pickle=False) as f:
            arms = f['arms']
            ix = np.concatenate([np.flatnonzero(arms == k) for k in ['A', 'B', 'sgd', 'adam']])
            assert [int(sum(arms == k)) for k in ['A', 'B', 'sgd', 'adam']] == [12, 12, 64, 64]
            for m in f.files:
                if m != 'arms':
                    data[m] = f[m][np.ix_(ix, ix)]
                    assert np.isfinite(data[m]).all()
                    np.testing.assert_allclose(data[m], data[m].T, atol=1e-12)
    assert set(TASKS) == set(data)
    return data


def within(w, block):
    # 按原起点排除对角；重复抽中一个起点，仍不能拿它与自身比较。
    h = block.copy()
    np.fill_diagonal(h, 0.0)
    return ((w @ h) * w).sum(1) / (1.0 - (w * w).sum(1))


def cross(w, v, block):
    return ((w @ block) * v).sum(1)


def estimates(mat, x, y, z):
    a, b, s, d = slice(0, 12), slice(12, 24), slice(24, 88), slice(88, 152)
    aa, bb = within(x, mat[a, a]), within(y, mat[b, b])
    ab = cross(x, y, mat[a, b])
    ss, dd, sd = within(z, mat[s, s]), within(z, mat[d, d]), within(z, mat[s, d])
    as_, bs = cross(x, z, mat[a, s]), cross(y, z, mat[b, s])
    ad, bd = cross(x, z, mat[a, d]), cross(y, z, mat[b, d])
    # 跨全部 24 池的 276 个无序对，始终固定 A/A、B/B、A/B 三部分的份额。
    tt = (66 * aa + 66 * bb + 144 * ab) / 276
    principal = np.column_stack([ss, sd, (as_ + bs) / 2, (ad + bd) / 2, dd, tt])
    abonly = np.column_stack([as_, bs, ad, bd, aa, bb, ab])
    return principal, abonly


def draws(gen, n, reps):
    counts = gen.multinomial(n, np.ones(n) / n, size=reps)
    while (counts.max(1) == n).any():
        ix = counts.max(1) == n
        counts[ix] = gen.multinomial(n, np.ones(n) / n, size=ix.sum())
    return np.vstack((np.ones((1, n)), counts)) / n


def audit(mat, est):
    def w(x):
        return (x.sum() - x.trace()) / (x.shape[0] * (x.shape[0] - 1))

    np.testing.assert_allclose(
        est[0],
        [
            w(mat[24:88, 24:88]),
            w(mat[24:88, 88:]),
            mat[:24, 24:88].mean(),
            mat[:24, 88:].mean(),
            w(mat[88:, 88:]),
            w(mat[:24, :24]),
        ],
        atol=1e-12,
    )
    # 不依赖权重公式的交叉检查在 main 内逐次进行。


def run(folder):
    data = load(folder)
    gen = np.random.default_rng(SEED)
    weights = [draws(gen, n, NBOOT) for n in (12, 12, 64)]
    raw = []
    means = []
    abrows = []
    spread = []
    for m in TASKS:
        mat = data[m]
        e, v = estimates(mat, *weights)
        audit(mat, e)
        for no in (1, 701, 13333):
            a, b, s = [
                np.repeat(np.arange(len(w[no])), np.rint(w[no] * len(w[no])).astype(int))
                for w in weights
            ]
            b = b + 12
            s = s + 24
            d = s + 64

            def plain(i, j, exclude=False):
                z = mat[np.ix_(i, j)]
                return z[(i[:, None] % 64) != (j[None, :] % 64)].mean() if exclude else z.mean()

            np.testing.assert_allclose(
                e[no],
                [
                    plain(s, s, True),
                    plain(d, s, True),
                    plain(np.r_[a, b], s),
                    plain(np.r_[a, b], d),
                    plain(d, d, True),
                    (66 * plain(a, a, True) + 66 * plain(b, b, True) + 144 * plain(a, b)) / 276,
                ],
                atol=1e-11,
            )
        for j, group in enumerate(LABELS):
            lo, hi = np.quantile(e[1:, j], [0.025, 0.975])
            means.append(
                dict(
                    metric=m,
                    pair=group,
                    mean=e[0, j],
                    low=lo,
                    high=hi,
                    bootstrap_sd=e[1:, j].std(ddof=1),
                )
            )
        for i, tag in enumerate(['SGD', 'Adam', 'SMC_within']):
            va, vb = v[:, i * 2], v[:, i * 2 + 1]
            lo, hi = np.quantile((vb - va)[1:], [0.025, 0.975])
            abrows.append(
                dict(
                    metric=m,
                    against=tag,
                    A=va[0],
                    B=vb[0],
                    B_minus_A=vb[0] - va[0],
                    pointwise_low=lo,
                    pointwise_high=hi,
                )
            )
        # 配对分散程度不是均值的标准误。每个 SMC×训练值已在一个池内取平均。
        ss = mat[24:88, 24:88]
        g = ss[np.triu_indices(64, 1)]
        off = mat[24:88, 88:][~np.eye(64, dtype=bool)]
        paired = mat[24:88, 88:].diagonal()
        for j, g0 in enumerate([g, off, mat[:24, 24:88].ravel(), mat[:24, 88:].ravel(), paired]):
            spread.append(
                dict(
                    metric=m,
                    pair=LABELS[j] if j < 4 else 'same_start',
                    mean=g0.mean(),
                    descriptive_sd=g0.std(ddof=1),
                    q10=np.quantile(g0, 0.1),
                    q50=np.quantile(g0, 0.5),
                    q90=np.quantile(g0, 0.9),
                )
            )
        raw.append(np.column_stack([e[:, j] - e[:, i] for i, j in PAIRS]))
    raw = np.stack(raw, axis=1)
    observed = raw[0]
    se = raw[1:].std(0, ddof=1)
    assert (se > 0).all()
    boot_t = abs((raw[1:] - observed[None]) / se[None])
    maxstat = boot_t.max((1, 2))
    cutoff = float(np.quantile(maxstat, 0.95))
    tests = []
    for j, m in enumerate(TASKS):
        for k, (u, v) in enumerate(PAIRS):
            theta = observed[j, k]
            score = abs(theta) / se[j, k]
            lo = theta - cutoff * se[j, k]
            hi = theta + cutoff * se[j, k]
            tests.append(
                dict(
                    metric=m,
                    baseline=LABELS[u],
                    comparison=LABELS[v],
                    change=theta,
                    se=se[j, k],
                    low_simul=lo,
                    high_simul=hi,
                    excludes_zero=int(lo > 0 or hi < 0),
                    p_boot=(1 + int((boot_t[:, j, k] >= score).sum())) / (NBOOT + 1),
                    p_max=(1 + int((maxstat >= score).sum())) / (NBOOT + 1),
                )
            )
    save(folder / 'contrasts.csv', tests)
    save(folder / 'mean_pairs.csv', means)
    save(folder / 'ab_check.csv', abrows)
    save(folder / 'pair_spread.csv', spread)
    record = dict(
        B=NBOOT,
        seed=SEED,
        simultaneous_quantile=cutoff,
        n_tests=len(tests),
        stratification='12 + 12 static pools, 64 joint SGD/Adam start IDs; no self matches',
        pairs_file=__import__('hashlib').sha256((folder / 'pairs.npz').read_bytes()).hexdigest(),
    )
    (folder / 'bootstrap.json').write_text(json.dumps(record, indent=2), encoding='utf8')
    print(record)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    run(parser.parse_args().folder)
