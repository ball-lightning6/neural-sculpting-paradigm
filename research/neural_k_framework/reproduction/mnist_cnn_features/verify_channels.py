"""抽验可视化中的五份固定模型。逐网络卷积、对偶口径互换、读出与通道干预。"""
import os

for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '2'

import argparse
from pathlib import Path
import csv
import json
import numpy as np
from returned_channels import sources, h, NAMES, DAMP, SHOW
from analyze import conv


def accuracy(z, y):
    return (z.argmax(1) == y).mean()


def main(archive, folder):
    p = h.Panel(False)
    root = folder / 'channels'
    with (root / 'models.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 960 and len({(r['method'], r['pool'], r['slot']) for r in rows}) == 960
    a = np.load(root / 'features.npz', allow_pickle=False)
    ids = np.flatnonzero(np.isin(p.ids, a['examples']))
    ids = ids[np.argsort([SHOW.index(int(p.labels[j])) for j in ids])]
    np.testing.assert_array_equal(p.ids[ids], a['examples'])
    assert min(ids) >= 500
    x = p.pixels.numpy().astype(float)
    y = p.labels
    audit = {}
    y0 = np.eye(10)[y[:500]] - 0.1
    for key, g, t in sources(archive):
        if key in audit:
            continue
        ref = next(r for r in rows if r['method'] == key)
        w = t[0].numpy().astype(float)
        h1 = lambda xx: conv(xx, w[:100].reshape(4, 1, 5, 5), w[100:104])
        h2 = lambda xx: conv(xx, w[104:392].reshape(8, 4, 3, 3), w[392:400])
        dense = lambda h: h.reshape(len(h), 200) @ w[400:2400].reshape(10, 200).T + w[2400:]
        aa = h1(x)
        bb = h2(aa)
        z = dense(bb)
        assert np.isclose(accuracy(z[500:], y[500:]), float(ref['accuracy']))
        for l, act in enumerate((aa, bb), 1):
            np.testing.assert_allclose(act[ids], a[key + f'_map{l}'], atol=8e-5)
            feat = act.reshape(1000, -1)
            feat = feat - feat[:500].mean(0)
            feat /= np.sqrt(np.sum(feat[:500] ** 2) / 500)
            u = feat[:500]
            if l == 1:
                coef = np.linalg.solve(u.T @ u + DAMP * np.eye(u.shape[1]), u.T @ y0)
            else:
                coef = u.T @ np.linalg.solve(u @ u.T + DAMP * np.eye(500), y0)
            assert np.isclose(accuracy(feat[500:] @ coef, y[500:]), float(ref[f'probe{l}']))
            for j in range(act.shape[1]):
                for name, replace in [('drop', 0.0), ('mean', act[:500, j].mean(0))]:
                    new = act[500:].copy()
                    new[:, j] = replace
                    logits = dense(h2(new) if l == 1 else new)
                    assert np.isclose(
                        accuracy(z[500:], y[500:]) - accuracy(logits, y[500:]),
                        float(ref[f'{name}_l{l}c{j+1}']),
                    )
            for ch, row in enumerate(a[key + f'_index{l}']):
                for i, (idx, top, left) in enumerate(row):
                    if idx < 0:
                        continue
                    assert idx < 500
                    size = 5 if l == 1 else 9
                    np.testing.assert_array_equal(
                        a[key + f'_patch{l}'][ch, i], p.raw[idx, top : top + size, left : left + size]
                    )
                    assert np.isclose(
                        act[idx, ch].max(), act[idx, ch, top // (2 * l), left // (2 * l)], atol=5e-5
                    )
        wt = w[400:2400].reshape(10, 8, 5, 5)[SHOW]
        pre = (bb[ids] * wt.mean((2, 3))[:, :, None, None]).sum(1)
        np.testing.assert_allclose(np.maximum(0, pre), a[key + '_gradcam'], atol=2e-5)
        np.testing.assert_allclose(
            a[key + '_contrib'].sum((1, 2)) + w[2400:][SHOW], z[ids, SHOW], atol=4e-5
        )
        altered = np.repeat(x[ids], 25, axis=0)
        for j in range(25):
            y0pos, x0pos = (j // 5) * 4, (j % 5) * 4
            altered[j::25, :, y0pos : y0pos + 9, x0pos : x0pos + 9] = np.float32(
                -p.meta['mean']
            ) / np.float32(p.meta['std'])
        evalz = dense(h2(h1(altered))).reshape(4, 25, 10)
        diff = z[ids, SHOW][:, None] - evalz[np.arange(4), :, SHOW]
        np.testing.assert_allclose(diff.reshape(4, 5, 5), a[key + '_occlusion'], atol=1e-4)
        audit[key] = dict(
            cam_pre_relu_max=pre.max((1, 2)).tolist(),
            min_score_change=diff.min(1).tolist(),
            max_score_change=diff.max(1).tolist(),
        )
    assert len(audit) == len(NAMES)
    (root / 'checks.json').write_text(json.dumps(audit, indent=2), encoding='utf8')
    print(
        'passed',
        list(audit),
        'Adam/8',
        audit['adam']['cam_pre_relu_max'][0],
        audit['adam']['max_score_change'][0],
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('archive', type=Path)
    ap.add_argument('folder', type=Path)
    args = ap.parse_args()
    main(args.archive, args.folder)
