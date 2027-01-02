"""离线描述性分解：逐图硬答案的频率变化与平均正确率方向。
运行：python sweep_projection.py MNIST_CNN_results.zip
输入沿用四档回放（sweep_features.py、sweep_stats.py），无训练、采样或新选模。
"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile
import numpy as np

from sweep_inputs import ROOT, OUT, REF, LEVELS, TRAIN, NODES


def save(name, rows):
    with (OUT / name).open('w', encoding='utf-8-sig', newline='') as f:
        table = csv.DictWriter(f, fieldnames=rows[0].keys())
        table.writeheader()
        table.writerows(rows)
    for row in rows:
        print(' '.join(f'{v:.6f}' if isinstance(v, float) else str(v) for v in row.values()))


def levels():
    with (OUT / 'means.csv').open(encoding='utf-8-sig') as f:
        acc = {(r['node'], r['group']): float(r['acc']) for r in csv.DictReader(f)}
    results = []
    for tag in NODES:
        with np.load(LEVELS / tag / 'core.npz', allow_pickle=False) as data:
            arms, K = data['arms'], data['label_agreement']
        # K 是测试集平均内积。保留对角线比较经验均值，和去自配对的估计量不同。
        def avg(g, split=None):
            w = np.zeros(len(arms))
            for key in ('A', 'B') if g == 'slots' else (g,):
                i = np.flatnonzero(arms == key)
                w[i if split is None else i[split::2]] = 1.0
            return w / w.sum()

        def cosine(x, y):
            return float(x @ K @ y / np.sqrt((x @ K @ x) * (y @ K @ y)))

        def diff(g, i=None):
            return avg(g, i) - avg('slots', i)

        row = dict(
            tag=tag,
            mutual=cosine(diff('sgd'), diff('adam')),
            disjoint01=cosine(diff('sgd', 0), diff('adam', 1)),
            disjoint10=cosine(diff('sgd', 1), diff('adam', 0)),
        )
        for left, right in [('sgd', 'slots'), ('adam', 'slots'), ('sgd', 'adam')]:
            name = left + '_minus_' + right
            x = avg(left) - avg(right)
            gap = acc[tag, left] - acc[tag, right]
            # 每行概率和为 1；因此在逐图零和子空间，正确率方向为 one_hot(y)-1/10。
            length = np.sqrt(x @ K @ x)
            alignment = gap / (length * np.sqrt(0.9))
            assert abs(alignment) <= 1.0
            row.update(
                {
                    name + '_pp': 100 * gap,
                    name + '_cos': float(alignment),
                    name + '_squared_fraction': float(alignment ** 2),
                }
            )
        results.append(row)
    save('projection.csv', results)


def endpoint(archive):
    seal = json.loads((REF / 'sealed.json').read_text('utf8'))
    with archive.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == seal['archive_sha']
    with np.load(ROOT / 'mnist.npz') as f:
        labels = f['ty']
    assert len(labels) == 10000

    def frequencies(models):
        return np.stack([(models == d).mean(0) for d in range(10)], axis=1)

    static = np.zeros((10000, 10))
    with ZipFile(archive) as z:
        for j in range(24):
            with np.load(io.BytesIO(z.read(f'results/pool_{j:02}.npz'))) as f:
                static += frequencies(f['predictions']) / 24
    rows = []
    for method in ('sgd', 'adam'):
        with np.load(TRAIN / (method + '.npz')) as f:
            u = frequencies(f['predictions']) - static
        np.testing.assert_allclose(u.sum(1), 0, atol=1e-12)
        correct = u[np.arange(len(labels)), labels]
        gain = np.maximum(0, correct).mean()
        cost = np.maximum(0, -correct).mean()
        gap = correct.mean()
        np.testing.assert_allclose(gap, gain - cost)
        rows.append(
            dict(
                method=method,
                gap_pp=100 * gap,
                mean_abs_pp=100 * (gain + cost),
                gain_pp=100 * gain,
                loss_pp=100 * cost,
                cancellation=1 - abs(gap) / (gain + cost),
                cos_full=gap / np.sqrt(0.9 * np.square(u).sum(1).mean()),
                cos_correct_only=gap / np.sqrt(np.square(correct).mean()),
            )
        )
    save('projection_full_endpoint.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    levels()
    endpoint(args.archive)
