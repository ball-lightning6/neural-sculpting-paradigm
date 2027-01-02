"""固定持出面板，按池/配对起点重抽。保留六组逐对分数和群体方向两种口径。"""
import os

for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[k] = '2'
import numpy as np
from sweep_inputs import REF, LEVELS, OUT, NODES
from sweep_stats import read, write
from local_holdout import norm, cos
from returned_tests import estimates, LABELS

SEED = 202701032
BOOT = 5000


def weights():
    rng = np.random.default_rng(SEED)

    def w(n):
        v = rng.multinomial(n, np.full(n, 1 / n), size=BOOT)
        assert v.max() < n
        return np.vstack([np.ones(n), v]) / n

    return w(12), w(12), w(64)


def interval(x):
    v = np.quantile(x[1:], [0.025, 0.975])
    return dict(estimate=x[0], lo=v[0], hi=v[1])


def add_diff(diffs, family, metric, method, high, low):
    delta = high - low
    diffs.append(
        dict(
            family=family,
            metric=metric,
            method=method,
            high=high[0],
            low=low[0],
            **interval(delta),
            delta=delta
        )
    )


def adjusted(diffs):
    for fam in sorted({r['family'] for r in diffs}):
        block = [r for r in diffs if r['family'] == fam]
        a = np.stack([r.pop('delta') for r in block])
        se = a[:, 1:].std(axis=1, ddof=1)
        assert (se > 0).all()
        z = np.quantile(np.abs((a[:, 1:] - a[:, 0, None]) / se[:, None]).max(0), 0.95)
        for i, r in enumerate(block):
            r.update(
                n_tests=len(block), sim_lo=r['estimate'] - z * se[i], sim_hi=r['estimate'] + z * se[i]
            )
    return diffs


def inner(mat, x, y):
    return ((x @ mat) * y).sum(1)


def pop_estimate(z, method, metric, w):
    a, b, t = w
    v = np.column_stack([a, b]) * 0.5
    arms = z['arms']
    si = np.r_[np.where(arms == 'A')[0], np.where(arms == 'B')[0]]
    ti = np.where(arms == method)[0]
    if metric == 'gram':
        mat = z['gram_inner']
        xy = inner(mat[np.ix_(si, ti)], v, t)
        xx = inner(mat[np.ix_(si, si)], v, v)
        yy = inner(mat[np.ix_(ti, ti)], t, t)
        scores = xy / np.sqrt(xx * yy)
    else:
        maps = z['maps'].reshape(len(arms), -1)
        scores = []
        for j in range(0, len(v), 50):
            x = norm((v[j : j + 50] @ maps[si]).reshape(-1, 200, 25))
            y = norm((t[j : j + 50] @ maps[ti]).reshape(-1, 200, 25))
            scores.extend((x * y).sum(2).mean(1))
        scores = np.array(scores)
    np.testing.assert_allclose(scores[0], cos(z['SMC_' + metric], z[method + '_' + metric]), atol=1e-10)
    return scores


def retrieve(x, y):
    match = norm(x).reshape(10, 20, 25) @ norm(y).reshape(10, 20, 25).transpose(0, 2, 1)
    assert ((match == match.max(-1, keepdims=True)).sum(-1) == 1).all()
    return int((match.argmax(-1) == np.arange(20)).sum())


def population(w, diffs):
    rows = []
    effect = {}
    query = []
    same = {}
    checks = read(REF / 'prediction.csv')
    for tag in NODES:
        with np.load(LEVELS / tag / 'vectors.npz', allow_pickle=False) as z:
            for k in ('gram', 'occlusion', 'residual3', 'occlusion_raw'):
                for opt in ('sgd', 'adam'):
                    x = z['SMC_' + k]
                    y = z[opt + '_' + k]
                    a = cos(z['A_' + k], y)
                    b = cos(z['B_' + k], y)
                    if tag == 'ce01':
                        for arm, v in [('A', a), ('B', b)]:
                            truth = next(
                                r
                                for r in checks
                                if r['metric'] == k and r['optimizer'] == opt and r['arm'] == arm
                            )
                            np.testing.assert_allclose(v, float(truth['cosine']), atol=1e-8)
                    r = dict(
                        node=tag,
                        metric=k,
                        optimizer=opt,
                        combined=cos(x, y),
                        A=a,
                        B=b,
                        prior=cos(z['P_' + k], y) if k != 'residual3' else '',
                        split_train=cos(z[opt + '0_' + k], z[opt + '1_' + k]),
                        split_budget=cos(z['A_' + k], z['B_' + k]),
                        sgd_adam=cos(z['sgd_' + k], z['adam_' + k]),
                        lo='',
                        hi='',
                    )
                    if k in ('gram', 'occlusion'):
                        est = pop_estimate(z, opt, k, w)
                        r.update({t: v for t, v in interval(est).items() if t != 'estimate'})
                        effect[tag, k, opt] = est
                    rows.append(r)
                    if k == 'occlusion':
                        shifted = np.roll(x.reshape(10, 20, 25), 1, axis=1).reshape(200, 25)
                        query.append(
                            dict(
                                node=tag,
                                optimizer=opt,
                                combined=retrieve(x, y),
                                A=retrieve(z['A_' + k], y),
                                B=retrieve(z['B_' + k], y),
                                prior=retrieve(z['P_' + k], y),
                                mismatch=cos(shifted, y),
                            )
                        )
                if k in ('gram', 'occlusion'):
                    for method in ['SMC', 'sgd', 'adam', 'P']:
                        same[tag, k, method] = z[method + '_' + k]
    for k in ('gram', 'occlusion'):
        for opt in ('sgd', 'adam'):
            add_diff(diffs, 'population_cosine', k, opt, effect['ce30', k, opt], effect['ce01', k, opt])
    motion = []
    for k in ('gram', 'occlusion'):
        for left, right in [('SMC', 'sgd'), ('SMC', 'adam'), ('sgd', 'adam')]:
            for x in NODES:
                for y in NODES:
                    a = same[x, k, left]
                    b = same[y, k, right]
                    motion.append(
                        dict(
                            metric=k,
                            left=left,
                            right=right,
                            node1=x,
                            node2=y,
                            cosine=cos(a, b),
                            change_cos=cos(a - same[y, k, left], same[x, k, right] - b)
                            if x != y
                            else '',
                        )
                    )
    write('population.csv', rows)
    write('retrieval.csv', query)
    write('motion.csv', motion)


def paired(topic, w, diffs, gains, paired_matrices):
    ref = read(REF / 'mean_pairs.csv')
    post = read(REF / 'channels' / 'channel_similarity.csv')
    rows = []
    results = {}
    retained = {}
    for tag in NODES:
        d = LEVELS / tag
        path = (
            d / 'core.npz'
            if topic == 'core'
            else (REF / 'channels' if tag == 'ce01' else d) / 'channel_units.npz'
        )
        with np.load(path, allow_pickle=False) as z:
            arms = z['arms']
            ix = np.concatenate([np.flatnonzero(arms == name) for name in ('A', 'B', 'sgd', 'adam')])
            assert len(ix) == 152 and len(arms) == 216
            for key in z.files:
                if key in ('arms', 'stats'):
                    continue
                mat = z[key][np.ix_(ix, ix)]
                np.testing.assert_allclose(mat, mat.T, atol=2e-6)
                scores, budgets = estimates(mat, *w)
                ss, sa, ts, ta, aa, tt = scores.T
                # 同一种统计量的三对差异。匹配分数仅作描述，不当作距离公理成立。
                ds = (ss + tt) * 0.5 - ts
                da = (aa + tt) * 0.5 - ta
                base = (ss + aa) * 0.5 - sa
                if tag == 'ce01' and key != 'label_agreement':
                    if topic == 'core':
                        truth = [
                            float(next(v['mean'] for v in ref if v['metric'] == key and v['pair'] == p))
                            for p in LABELS
                        ]
                    else:
                        truth = [float(next(v[p] for v in post if v['metric'] == key)) for p in LABELS]
                    np.testing.assert_allclose(scores[0], truth, atol=1e-6)
                r = dict(
                    node=tag,
                    metric=key,
                    **dict(zip(LABELS, scores[0])),
                    delta_sgd=ds[0],
                    delta_adam=da[0],
                    delta_train=base[0],
                    same_start=np.diag(mat[24:88, 88:]).mean()
                )
                # 同一对优化器只改变起点配对。分母排除重复抽到同一个起点的自配对。
                block = mat[24:88, 88:]
                same = w[2] @ np.diag(block)
                retained[tag, key] = same - sa
                gains.append(
                    dict(
                        topic=topic,
                        node=tag,
                        metric=key,
                        same=same[0],
                        different=sa[0],
                        **interval(same - sa)
                    )
                )
                if key in (
                    'matched_kernels',
                    'response1',
                    'response2',
                    'gram',
                    'occlusion',
                    'mean_ablation2',
                    'label_agreement',
                ):
                    paired_matrices[tag + '_' + key] = block
                results[tag, key] = [ts, ta, ds, da, ds - base, da - base]
                for i, opt in enumerate(['sgd', 'adam']):
                    r['A_' + opt] = budgets[0, i * 2]
                    r['B_' + opt] = budgets[0, i * 2 + 1]
                rows.append(r)
    for k in sorted(set(r['metric'] for r in rows)):
        add_diff(diffs, 'init_gain', k, topic, retained['ce30', k], retained['ce01', k])
        for j, fam in enumerate(['cross', 'delta', 'excess_over_training']):
            for i, opt in enumerate(('sgd', 'adam')):
                idx = j * 2 + i
                add_diff(
                    diffs, topic + '_' + fam, k, opt, results['ce30', k][idx], results['ce01', k][idx]
                )
    write('' + topic + '_pairs.csv', rows)


def probes(w, diffs):
    stats = []
    store = {}
    for tag in NODES:
        root = REF / 'channels' if tag == 'ce01' else LEVELS / tag
        m = read(root / 'models.csv')
        cams = read(root / 'channel_validity.csv')
        assert len(m) == len(cams) == 960
        for r, c in zip(m, cams):
            assert (r['method'], r['pool'], r['slot']) == (c['group'], c['pool'], c['slot'])
            r['zero_cam'] = c['cam_zero']
        keys = (
            'accuracy',
            'probe1',
            'probe2',
            'avg_drop1',
            'avg_drop2',
            'mean_drop1',
            'mean_drop2',
            'zero_cam',
        )
        for method in ('A', 'B', 'P', 'sgd', 'adam', 'SMC'):
            select = [r for r in m if r['method'] in (('A', 'B') if method == 'SMC' else (method,))]
            arr = np.array([[float(r[k]) for k in keys] for r in select])
            if method in ('A', 'B', 'SMC'):
                scale = np.array([float(r.get('prob', 1 / 32)) for r in select]).reshape(-1, 32)
                np.testing.assert_allclose(scale.sum(1), 1)
                arr = (scale[:, :, None] * arr.reshape(-1, 32, len(keys))).sum(1)
            stats.append(dict(node=tag, method=method, **dict(zip(keys, arr.mean(0)))))
            if method == 'SMC':
                store[tag, method] = (w[0] @ arr[::2] + w[1] @ arr[1::2]) / 2
            if method in ['sgd', 'adam']:
                store[tag, method] = w[2] @ arr
    for opt in ('sgd', 'adam'):

        def gap(t):
            return np.abs(store[t, 'SMC'] - store[t, opt])

        for j, k in enumerate(keys):
            add_diff(diffs, 'absolute_probe_gap', k, opt, gap('ce30')[:, j], gap('ce01')[:, j])
    write('probes.csv', stats)


def main():
    w = weights()
    differences = []
    gains = []
    paired_matrices = {}
    population(w, differences)
    for topic in ('core', 'channel'):
        paired(topic, w, differences, gains, paired_matrices)
    probes(w, differences)
    write('initialization.csv', gains)
    write('endpoint_tests.csv', adjusted(differences))

    # 保存少量无权重的充分统计量，便于轻量包独立复算配对增益、检索和余弦。
    for tag in NODES:
        with np.load(LEVELS / tag / 'vectors.npz', allow_pickle=False) as z:
            for name in ('SMC', 'sgd', 'adam', 'P'):
                prefix = tag + '_' + name
                paired_matrices[prefix + '_occlusion'] = norm(z[name + '_occlusion'])
                g = norm(z[name + '_gram']).reshape(200, 200)
                paired_matrices[prefix + '_gram'] = g[np.triu_indices(200)]
    np.savez_compressed(OUT / 'vectors.npz', **paired_matrices)
    print('四档核对完成：配对统计、通道干预、初始化差值及分层区间。')


if __name__ == '__main__':
    main()
