"""整池与成对起点的分层重抽，不把共享模型的网络对当作独立观测。"""
from returned_tests import np, estimates, draws, audit, LABELS, PAIRS, NBOOT, save
import argparse
import json
from pathlib import Path
from itertools import combinations_with_replacement

SEED = 2027010208
METRICS = (
    'response1',
    'response2',
    'within_digit1',
    'within_digit2',
    'strong1',
    'strong2',
    'patch1',
    'patch2',
    'am1',
    'am2',
    'mean_ablation1',
    'mean_ablation2',
    'gradcam',
    'gradcam_active',
    'gradcam_coverage',
    'contribution',
    'fit1',
    'fit2',
    'unaligned1',
    'unaligned2',
)


def run(folder):
    base = folder / 'channels'
    x = np.load(base / 'channel_units.npz', allow_pickle=False)
    arms = x['arms']
    assert set(x.files) == {'arms', *METRICS}
    sel = np.concatenate([np.flatnonzero(arms == k) for k in ('A', 'B', 'sgd', 'adam')])
    assert len(sel) == 152 and len(arms) == 216
    rng = np.random.default_rng(SEED)
    weights = [draws(rng, n, NBOOT) for n in (12, 12, 64)]
    means, contrasts, details, extra = [], [], [], []
    for key in METRICS:
        full = x[key]
        mat = full[np.ix_(sel, sel)]
        est, ab = estimates(mat, *weights)
        audit(mat, est)
        s = dict(zip(LABELS, est[0]))
        s['same_start'] = mat[24:88, 88:].diagonal().mean()
        for i, k in enumerate(('A_sgd', 'B_sgd', 'A_adam', 'B_adam', 'A_A', 'B_B', 'A_B')):
            s[k] = ab[0, i]
        for l in ('SMC', 'sgd', 'adam', 'P'):
            ii = np.flatnonzero(np.isin(arms, ['A', 'B']) if l == 'SMC' else arms == l)
            jj = np.flatnonzero(arms == 'P')
            sub = full[np.ix_(ii, jj)]
            s['P_' + l] = sub.mean() if l != 'P' else sub[~np.eye(len(jj), dtype=bool)].mean()
        means.append({'metric': key, **s})
        for j, v in enumerate(LABELS):
            lo, hi = np.quantile(est[1:, j], [0.025, 0.975])
            details.append(dict(metric=key, pair=v, mean=est[0, j], pointwise_lo=lo, pointwise_hi=hi))
        contrasts.append(np.column_stack([est[:, v] - est[:, u] for u, v in PAIRS]))
        for k, l in [('SMC_SGD', 'sgd'), ('SMC_Adam', 'adam')]:
            z = full[np.ix_(np.flatnonzero(np.isin(arms, ['A', 'B'])), np.flatnonzero(arms == l))].mean(
                1
            )
            extra.append(
                dict(
                    metric=key, pair=k, min_pool=z.min(), max_pool=z.max(), sd_across_pools=z.std(ddof=1)
                )
            )
    diff = np.stack(contrasts, axis=1)
    sd = diff[1:].std(0, ddof=1)
    assert sd.min() > 1e-10
    maxes = np.abs((diff[1:] - diff[0]) / sd).max((1, 2))
    cutoff = np.quantile(maxes, 0.95)
    tests = []
    for i, k in enumerate(METRICS):
        for j, (u, v) in enumerate(PAIRS):
            val = diff[0, i, j]
            lo = val - sd[i, j] * cutoff
            hi = val + sd[i, j] * cutoff
            tests.append(
                dict(
                    metric=k,
                    baseline=LABELS[u],
                    comparison=LABELS[v],
                    difference=val,
                    low_simul=lo,
                    high_simul=hi,
                    excludes_zero=int(lo > 0 or hi < 0),
                    p_max=(1 + (maxes >= abs(val) / sd[i, j]).sum()) / (NBOOT + 1),
                )
            )
    save(base / 'channel_similarity.csv', means)
    save(base / 'channel_means.csv', details)
    save(base / 'channel_pool_spread.csv', extra)
    save(base / 'channel_contrasts.csv', tests)
    print('重抽次数', NBOOT, '同时比较', len(tests), '临界值', cutoff)
    for row in means:
        print(
            row['metric'],
            *[
                round(row[t], 4)
                for t in [
                    'SGD_SGD',
                    'Adam_Adam',
                    'SMC_SMC',
                    'Adam_SGD',
                    'SMC_SGD',
                    'SMC_Adam',
                    'P_P',
                    'P_SMC',
                    'P_sgd',
                    'same_start',
                ]
            ]
        )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    run(args.folder)
