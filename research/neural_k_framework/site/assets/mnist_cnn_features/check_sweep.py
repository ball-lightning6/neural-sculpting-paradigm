"""仅用 NumPy 和本包的公开数据复核四档方向、检索、配对、初值及泛化。"""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
NODES = ('ce30', 'ce10', 'ce03', 'ce01')
MEASURES = (
    'matched_kernels',
    'response1',
    'response2',
    'gram',
    'occlusion',
    'mean_ablation2',
    'label_agreement',
)


def table(stem):
    with (ROOT / ('sweep_' + stem + '.csv')).open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def close(a, b):
    np.testing.assert_allclose(a, np.asarray(b, dtype=float), atol=1e-8, rtol=1e-7)


def check_means():
    pools = table('pools')
    means = {(r['node'], r['group']): r for r in table('means')}
    trace = {(r['node'], int(r['pool'])): r for r in table('trace')}
    assert len(pools) == 96 and len(trace) == 72
    for node in NODES:
        subset = [r for r in pools if r['tag'] == node]
        assert sorted(int(r['pool']) for r in subset) == list(range(24))
        for r in subset:
            if node != NODES[-1]:
                x = trace[node, int(r['pool'])]
                np.testing.assert_allclose(float(r['ce']), float(x['mean']), atol=3e-6)
                assert float(x['mean']) <= int(node[-2:]) / 100
            assert 0 < float(r['hard_ess']) <= 256.00001
        for g in ('A', 'B', 'smc', 'hard'):
            block = [r for r in subset if g not in ('A', 'B') or r['arm'] == g]
            for key in ('ce', 'acc'):
                field = ('hard_' if g == 'hard' else '') + key
                close(np.mean([float(r[field]) for r in block]), means[node, g][key])
    for r in table('matched'):
        if int(r['seeds']):
            close(float(r['acc_smc']) - float(r['acc_train']), r['acc_gap'])
    for r in table('projection'):
        for opt in ('sgd', 'adam'):
            gap = float(means[r['tag'], opt]['acc']) - float(means[r['tag'], 'slots']['acc'])
            close(100 * gap, r[opt + '_minus_slots_pp'])
            close(float(r[opt + '_minus_slots_cos']) ** 2, r[opt + '_minus_slots_squared_fraction'])


def check_maps(z):
    def unpack(x):
        if x.ndim == 2:
            return x
        i, j = np.triu_indices(200)
        a = np.zeros((200, 200))
        a[i, j] = a[j, i] = x
        return a.reshape(1, -1)

    for r in table('population'):
        k = r['metric']
        if k not in ('gram', 'occlusion'):
            continue
        v = unpack(z[r['node'] + '_' + r['optimizer'] + '_' + k])
        for method, key in [('SMC', 'combined'), ('P', 'prior')]:
            u = unpack(z[r['node'] + '_' + method + '_' + k])
            close((u * v).sum(1).mean(), r[key])
    for r in table('retrieval'):

        def get(method):
            return z[r['node'] + '_' + method + '_occlusion'].reshape(10, 20, 25)

        ref = get(r['optimizer']).transpose(0, 2, 1)
        for method, key in [('SMC', 'combined'), ('P', 'prior')]:
            dots = get(method) @ ref
            assert int((dots.argmax(-1) == np.arange(20)).sum()) == int(r[key])


def check_init(z):
    gains = {}
    for r in table('initialization'):
        key = (r['topic'], r['node'], r['metric'])
        assert key not in gains
        gains[key] = float(r['estimate'])
        close(float(r['same']) - float(r['different']), r['estimate'])
        if r['metric'] in MEASURES:
            # 行是 SGD，列是 Adam；对角为 64 个共享初值，非对角为 4032 个不同初值。
            mat = z[r['node'] + '_' + r['metric']]
            assert mat.shape == (64, 64)
            close(mat.diagonal().mean(), r['same'])
            close(mat[~np.eye(64, dtype=bool)].mean(), r['different'])
    assert len(gains) == 4 * 29
    for topic, n in [('core', 9), ('channel', 20)]:
        pairs = table(topic + '_pairs')
        assert len(pairs) == 4 * n
        for r in pairs:
            close(float(r['same_start']) - float(r['Adam_SGD']), gains[topic, r['node'], r['metric']])
            for method in ('SGD', 'Adam'):
                d = 0.5 * (float(r[method + '_' + method]) + float(r['SMC_SMC'])) - float(
                    r['SMC_' + method]
                )
                close(d, r['delta_' + method.lower()])
    tests = [r for r in table('endpoint_tests') if r['family'] == 'init_gain']
    assert len(tests) == 29
    decreasing = []
    for r in tests:
        vals = [gains[r['method'], n, r['metric']] for n in NODES]
        close(vals[0] - vals[-1], r['estimate'])
        if np.all(np.diff(vals) < 0):
            decreasing.append(r['metric'])
    print(
        'Shared-start gain decreases at every step:',
        len(decreasing),
        '/ 29;',
        len(set(MEASURES) & set(decreasing)),
        '/ 7 displayed metrics.',
    )


def run():
    if not __debug__:
        raise SystemExit('不要用 -O 关闭断言。')
    check_means()
    with np.load(ROOT / 'sweep_vectors.npz', allow_pickle=False) as z:
        check_maps(z)
        check_init(z)
    print('Four levels, 24 pools, retrieval and six pairings: OK')


if __name__ == '__main__':
    run()
