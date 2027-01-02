"""用单网络 NumPy 前向与穷举置换复核，与批量矩阵和 Hungarian 实现分开。"""
import os

for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[v] = '2'
import numpy as np
import argparse
import json
from itertools import permutations
from returned_channels import h, sources
from analyze import conv
from pathlib import Path


def zscore(x):
    x = x - x.mean(-1, keepdims=True)
    return x / np.maximum(1.0e-13, np.linalg.norm(x, axis=-1, keepdims=True))


def raw(t, x, y):
    t = t.numpy().astype(float)
    hidden = lambda x: conv(x, t[104:392].reshape(8, 4, 3, 3), t[392:400])
    pred = lambda x: x.reshape(len(x), -1) @ t[400:2400].reshape(10, 200).T + t[2400:]
    yB = y[500:].reshape(10, 50)[:, :20].reshape(-1)
    margin = lambda z: (z[np.arange(len(z)), yB] - z.mean(1)) * 10 / 9
    first = conv(x, t[:100].reshape(4, 1, 5, 5), t[100:104])
    second = hidden(first)
    points = np.concatenate([np.arange(500 + i, 520 + i) for i in range(0, 500, 50)])
    original = margin(pred(second[points]))
    v = {}
    for j, arr in enumerate([first, second]):
        a, b = arr[points - 500], arr[points]
        n = a.shape[1]
        v[j, 'fit'] = zscore(a.transpose(1, 0, 2, 3).reshape(n, -1))
        v[j, 'response'] = zscore(b.transpose(1, 0, 2, 3).reshape(n, -1))
        sub = b.reshape(10, 20, n, -1)
        v[j, 'within_digit'] = zscore(
            (sub - sub.mean(1, keepdims=True)).transpose(2, 0, 1, 3).reshape(n, -1)
        )
        scores = []
        for ch in range(n):
            w = b.copy()
            w[:, ch] = arr[:500, ch].mean(0)
            val = margin(pred(hidden(w) if j == 0 else w))
            scores.append(original - val)
        v[j, 'mean_ablation'] = zscore(np.stack(scores))
    return v


def check(archive, path):
    panel = h.Panel(False)
    src = {}
    for group, pool, t in sources(archive):
        if group not in src:
            src[group] = raw(t[0], panel.pixels.numpy().astype(float), panel.labels)
        if group == 'sgd':
            src['other'] = raw(t[1], panel.pixels.numpy().astype(float), panel.labels)
    examples = np.load(path / 'matched_examples.npz', allow_pickle=False)
    units = np.load(path / 'channel_units.npz', allow_pickle=False)
    u, v = np.flatnonzero(units['arms'] == 'sgd')[:2]
    errors = []
    out = {}
    for j, n in enumerate([4, 8]):
        perm = np.array(list(permutations(range(n))))
        for k in ('P', 'A', 'B', 'adam', 'other'):
            ref = src['sgd'][j, 'fit'] @ src[k][j, 'fit'].T
            every = ref[np.arange(n), perm].sum(1)
            ix = perm[every.argmax()]
            if k != 'other':
                chosen = examples[k + '_order' + str(j)]
                assert abs(ref[np.arange(n), chosen].sum() - every.max()) < 3e-5
                ix = chosen
            for z in ('fit', 'response', 'within_digit', 'mean_ablation'):
                r = (src['sgd'][j, z] * src[k][j, z][ix]).sum(1)
                if k == 'other':
                    errors.append(float(abs(r.mean() - units[z + str(j + 1)][u, v])))
                elif z != 'fit':
                    errors.append(float(abs(r - examples[k + '_sgd_' + z + str(j)]).max()))
                out[f'{j+1}_{k}_{z}'] = r.tolist()
    print('最大差', max(errors))
    assert max(errors) < 0.0002
    out['max_error'] = max(errors)
    (path / 'matched_checks.json').write_text(json.dumps(out, indent=2), encoding='utf-8')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('archive', type=Path)
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    check(args.archive, args.folder / 'channels')
