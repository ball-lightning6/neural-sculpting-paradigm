"""从公开的群体向量及汇总表复算；不需要 GPU、原始图像文件或训练权重。"""
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
PAIRS = ('SGD_SGD', 'Adam_Adam', 'SMC_SMC', 'Adam_SGD', 'SMC_SGD', 'SMC_Adam')


def rows(name):
    with (ROOT / (name + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def same(x, y):
    np.testing.assert_allclose(x, np.asarray(y, dtype=float), rtol=1e-7, atol=1e-9)


def unpack(x):
    if x.ndim == 2:
        return x
    m = np.empty((200, 200))
    i, j = np.triu_indices(200)
    m[i, j] = m[j, i] = x
    return m.reshape(1, -1)


def responses():
    with np.load(ROOT / 'responses.npz', allow_pickle=False) as data:
        assert len(set(data['ids'])) == 200
        np.testing.assert_array_equal(data['labels'], np.repeat(np.arange(10), 20))
        for row in rows('prediction'):
            metric = row['metric']
            if metric == 'occlusion_raw':
                continue
            x = unpack(data[row['arm'] + '_' + metric])
            y = unpack(data[row['optimizer'] + '_' + metric])
            same((x * y).sum(1).mean(), row['cosine'])
            if row['random']:
                same((unpack(data['P_' + metric]) * y).sum(1).mean(), row['random'])
            if metric == 'occlusion':
                mismatch = np.roll(x.reshape(10, 20, 25), 1, axis=1).reshape(200, 25)
                same((mismatch * y).sum(1).mean(), row['wrong_image'])

        def hits(group, method):
            x = data['prototype' if group == 'pixel_prototype' else group + '_occlusion']
            y = data[method + '_occlusion']
            scores = x.reshape(10, 20, 25) @ y.reshape(10, 20, 25).transpose(0, 2, 1)
            return int(np.sum(scores.argmax(2) == np.arange(20)))

        for row in rows('extra_retrieval'):
            if row['metric'] == 'occlusion' and row['group'] in ('A', 'B', 'P'):
                assert hits(row['group'], row['optimizer']) == int(row['top1'])
        for row in rows('pixel_control'):
            if row['mode'] == 'residual':
                assert hits(row['group'], row['optimizer']) == int(row['hit1'])
        for method in ('sgd', 'adam'):
            print(
                method,
                'A / B / P / pixel (out of 200):',
                [hits(g, method) for g in ('A', 'B', 'P', 'pixel_prototype')],
            )


def pairs():
    scores = {(r['metric'], r['pair']): float(r['mean']) for r in rows('mean_pairs')}
    channels = {(r['metric'], p): float(r[p]) for r in rows('channel_similarity') for p in PAIRS}
    assert len(scores) == 54 and len(channels) == 120
    for key, table, name, col in [
        (9, scores, 'contrasts', 'change'),
        (20, channels, 'channel_contrasts', 'difference'),
    ]:
        checks = rows(name)
        assert len(checks) == 15 * key
        for r in checks:
            d = table[r['metric'], r['comparison']] - table[r['metric'], r['baseline']]
            same(d, r[col])
            low, high = float(r['low_simul']), float(r['high_simul'])
            assert low <= d <= high and int(r['excludes_zero']) == (low > 0 or high < 0)
    print('6 pairs, L2 activation:', [round(channels['response2', p], 3) for p in PAIRS])
    return scores, channels


def diagnostics(scores, channels):
    pools = rows('pool_audit')
    assert len(pools) == 24 and [int(r['seed']) for r in pools] == [
        2027010210 + 1009 * i for i in range(24)
    ]
    assert all(float(r['gate_pass']) == 1 and r['arm'] == 'AB'[i % 2] for i, r in enumerate(pools))
    for row in rows('budget'):
        m = row['measure']
        if m == 'seconds':
            continue
        x, y = [np.mean([float(r[m]) for r in pools[i::2]]) for i in range(2)]
        same([x, y, y - x], [row['A_mean'], row['B_mean'], row['B_minus_A']])
    rms = {r['group']: r for r in rows('rms')}
    for r in rows('balance'):
        w = rms[r['group']]
        same(
            sum(float(w['raw_' + k]) ** 2 for k in ('conv1', 'conv2', 'head')),
            float(w['raw_total']) ** 2,
        )
        for x, y, d, k in [('conv1', 'w2', 184, 's12sq'), ('conv2', 'w3', 1704, 's23sq')]:
            same((float(w['white_' + y]) ** 2 - float(w['white_' + x]) ** 2) / d, r[k])
    training = rows('training')
    assert len(training) == 28 and sum(int(r['reached']) for r in training) == 2304
    for row in rows('comparisons'):
        if row['design'] == 'orig' and row['setting'] == 'base':
            group = 'SGD' if row['optimizer'] == 'sgd' else 'Adam'
            for metric in ('gram', 'matched_kernels', 'response1', 'response2'):
                table = channels if metric.startswith('response') else scores
                for label, p in [('within', group + '_' + group), ('cross', 'SMC_' + group)]:
                    np.testing.assert_allclose(
                        float(row[metric + '_' + label]), table[metric, p], atol=1e-5
                    )
    assert len(rows('channel_validity')) == 960
    print('24 pools, 128 reference endpoints, 2304 initialization controls (including reruns).')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('请勿使用 -O 禁用核验。')
    responses()
    diagnostics(*pairs())
    if (ROOT / 'sweep_means.csv').exists():
        import check_sweep

        check_sweep.run()
    print('OK')
