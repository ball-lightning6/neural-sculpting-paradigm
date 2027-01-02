"""回传后的追加可读性检查：同类笔迹检索、位置排名、池间合并及交叉核验。"""
import argparse
from pathlib import Path
import csv
import numpy as np
from local_holdout import norm, center, save_csv, cos, transforms, load_json, fresh, sha


def rows(p):
    with p.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def load(folder):
    seal = load_json(folder / 'sealed.json')
    assert not seal['qa'] and sha(folder / 'static_forecast.npz') == seal['forecast_sha256']
    with np.load(folder / 'static_forecast.npz') as z:
        refs = {k: z[k] for k in z.files}
    convert = transforms(refs['templates'], (refs['P0_gram'] + refs['P1_gram']) / 2, refs['ink'])
    per = {k: convert(refs[k + '_gram'][None], refs[k + '_heat'][None]) for k in seal['keys']}
    means = {
        arm: {
            m: np.mean([per[k][m][0] for k in per if k.startswith(arm)], axis=0)
            for m in ['gram', 'residual3', 'occlusion', 'occlusion_raw']
        }
        for arm in 'ABP'
    }
    with np.load(folder / 'trained_means.npz', allow_pickle=False) as z:
        for method in ('sgd', 'adam'):
            means[method] = {m: z[method + '_' + m] for m in means['A']}
    for r in rows(folder / 'prediction.csv'):
        f = means[r['arm']][r['metric']]
        g = means[r['optimizer']][r['metric']]
        assert abs(cos(f, g) - float(r['cosine'])) < 1e-9
    # 图像按原协议分成每类 20 张。
    x, y, ids, _ = fresh()
    chosen = np.arange(500, 1000).reshape(10, 50)[:, :20].ravel()
    np.testing.assert_array_equal(ids, refs['ids'])
    return means, refs['ink'], x[chosen], y[chosen], ids[chosen]


def combine(folder):
    out = []
    for fn in ('pairs', 'prediction_pairs'):
        with np.load(folder / (fn + '.npz'), allow_pickle=False) as z:
            arms = z['arms']
            for metric in z.files:
                if metric == 'arms':
                    continue
                matrix = z[metric]

                def ix(key):
                    if key == 'SMC':
                        return np.where(np.isin(arms, ['A', 'B']))[0]
                    return np.where(arms == key)[0]

                def stat(l, r):
                    x = matrix[np.ix_(l, r)]
                    exclude = np.array_equal(l, r) or (arms[l[0]] == 'sgd' and arms[r[0]] == 'adam')
                    if exclude:
                        x = x[~np.eye(len(l), dtype=bool)]
                    return x.mean()

                for left, right in [
                    ('SMC', 'SMC'),
                    ('SMC', 'sgd'),
                    ('SMC', 'adam'),
                    ('sgd', 'sgd'),
                    ('adam', 'adam'),
                    ('sgd', 'adam'),
                    ('A', 'B'),
                ]:
                    l, r = ix(left), ix(right)
                    a, b, ab = stat(l, l), stat(r, r), stat(l, r)
                    out.append(
                        dict(
                            metric=metric,
                            left=left,
                            right=right,
                            left_within=a,
                            right_within=b,
                            between=ab,
                            delta=0.5 * (a + b) - ab,
                        )
                    )
    save_csv(folder / 'pooled.csv', out)


def retrieval(folder):
    means, ink, _, ys, ids = load(folder)
    ranks = []
    summary = []
    for model in ['sgd', 'adam']:
        for mode in ['occlusion_raw', 'occlusion']:
            y = norm(means[model][mode])
            for group in ['A', 'B', 'P', 'other_optimizer']:
                g = group if group != 'other_optimizer' else ('sgd' if model == 'adam' else 'adam')
                x = norm(means[g][mode])
                dots = x.reshape(10, 20, 25) @ y.reshape(10, 20, 25).transpose(0, 2, 1)
                correct = dots.diagonal(axis1=1, axis2=2).ravel()
                pos = 1 + np.sum(dots.reshape(200, 20) > correct[:, None] + 1e-12, axis=1)
                nmax = (dots.reshape(200, 20) == dots.reshape(200, 20).max(1, keepdims=True)).sum(1)
                assert max(nmax) == 1
                assert np.array_equal(ys, np.repeat(np.arange(10), 20))
                best = x.argmax(1)
                truemax = y.argmax(1)
                rankwin = np.sum(y > y[np.arange(200), best, None], axis=1) + 1
                baseline = ink.argmax(1)
                for j, ident in enumerate(ids):
                    ranks.append(
                        dict(
                            group=group,
                            optimizer=model,
                            metric=mode,
                            image=ident,
                            digit=ys[j],
                            cosine=correct[j],
                            image_rank=int(pos[j]),
                            static_location=int(best[j]),
                            training_location=int(truemax[j]),
                            station_rank=int(rankwin[j]),
                            ink_location=int(baseline[j]),
                        )
                    )
                summary.append(
                    dict(
                        group=group,
                        optimizer=model,
                        metric=mode,
                        top1=int(sum(pos == 1)),
                        top3=int(sum(pos <= 3)),
                        avg_rank=float(pos.mean()),
                        location_exact=int(sum(best == truemax)),
                        location_top3=int(sum(rankwin <= 3)),
                        mean_cosine=float(correct.mean()),
                        q10=float(np.quantile(correct, 0.1)),
                        q50=float(np.median(correct)),
                        q90=float(np.quantile(correct, 0.9)),
                        baseline_ink_exact=int(sum(baseline == truemax)),
                    )
                )
    save_csv(folder / 'extra_retrieval.csv', summary)
    save_csv(folder / 'extra_images.csv', ranks)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    combine(args.folder)
    retrieval(args.folder)
