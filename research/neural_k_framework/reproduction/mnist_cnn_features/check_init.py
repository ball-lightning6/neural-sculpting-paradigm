"""核对洗牌、初值、前一检查点和真实终点。对固定子集用独立 NumPy 重算。"""
import os

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '3'
from score_init import BASE, HERE, REF, a, FeaturePanel, KEYS, fixed_reference
import torch
import numpy as np
from analyze import conv
from pathlib import Path
import json
import csv


@torch.no_grad()
def run():
    torch.set_num_threads(3)
    with np.load(HERE / 'mnist.npz', allow_pickle=False) as z:
        m = {'mean': float(z['mean']), 'std': float(z['std'])}
        x = a.normalize(z['x'], m)
        y = torch.from_numpy(z['y'])
        ids = np.arange(0, 10000, 20)
        test = a.normalize(z['tx'][ids], m).double().numpy()
        labels = z['ty']
    window = a.first_windows(x)
    n = 0
    files = 0
    max_ce = 0.0
    min_gap = 1.0
    max_old = 0.0
    flips = 0
    old = fixed_reference()
    for stage in ['runs', 'reuse']:
        for f in sorted((HERE / stage).glob('*.npz')):
            with np.load(f, allow_pickle=False) as z:
                if stage == 'reuse':
                    tag, method = f.stem.split('_')
                    with np.load(f.parent / f'full_{method}.npz') as full, np.load(
                        f.parent / f'none_{method}.npz'
                    ) as noise:
                        r = float(z['rho'])
                        np.testing.assert_allclose(
                            z['init'],
                            r ** 0.5 * full['init'] + (1 - r) ** 0.5 * noise['init'],
                            rtol=1e-6,
                            atol=1e-7,
                        )
                        np.testing.assert_array_equal(z['order0'], full['order0'])
                        np.testing.assert_array_equal(
                            np.sort(z['order0'], axis=1), np.tile(np.arange(2000), (8, 1))
                        )
                    pair = 'sgd' if method == 'adam' else 'adam'
                    with np.load(f.parent / f'{tag}_{pair}.npz') as other:
                        np.testing.assert_array_equal(z['order0'], other['order0'])
                        np.testing.assert_array_equal(z['init'], other['init'])
                elif f.stem.startswith('orig_base'):
                    method = f.stem.split('_')[-1]
                    with np.load(HERE / 'pairs' / f.name) as scores:
                        for k in KEYS:
                            for s in ['within', 'cross']:
                                v = abs(scores[s + '_' + k] - old[k, method, s])
                                if s == 'within':
                                    np.fill_diagonal(v, 0.0)
                                max_old = max(max_old, float(v.max()))
                assert (z['step'] % 10 == 0).all() and z['step'].min() > 0
                np.testing.assert_allclose((z['predictions'] == labels).mean(1), z['test_acc'])
                assert np.unique(z['endpoint'], axis=0).shape[0] == len(z['step'])
                for col in ['previous', 'endpoint']:
                    values = torch.from_numpy(z[col])
                    ce = torch.cat(
                        [
                            torch.nn.functional.cross_entropy(
                                a.forward(w, window)[2].double().flatten(0, 1),
                                y.repeat(len(w)),
                                reduction='none',
                            )
                            .view(len(w), -1)
                            .mean(1)
                            for w in values.split(12)
                        ]
                    ).numpy()
                    assert np.isfinite(ce).all()
                    if col == 'previous':
                        min_gap = min(min_gap, float(ce.min() - 0.01))
                        assert np.all(ce > 0.01 - 2e-7)
                        if 'previous_ce' in z.files:
                            max_ce = max(max_ce, float(np.max(abs(ce - z['previous_ce']))))
                    else:
                        assert np.all(ce <= 0.01 + 2.0e-7)
                        max_ce = max(max_ce, float(np.max(abs(ce - z['ce']))))
                for w, pred in zip(z['endpoint'][[0, -1]].astype('f8'), z['predictions'][[0, -1]]):
                    h = conv(test, w[:100].reshape(4, 1, 5, 5), w[100:104])
                    h = conv(h, w[104:392].reshape(8, 4, 3, 3), w[392:400])
                    logits = h.reshape(len(h), 200) @ w[400:2400].reshape(10, 200).T + w[2400:]
                    flips += int((logits.argmax(1) != pred[ids]).sum())
                files += 1
                n += len(z['step'])
    assert n == 2304 and files == 28 and max_ce < 3e-6 and max_old < 1e-5
    record = dict(
        networks=n,
        files=files,
        max_ce_error=max_ce,
        min_previous_minus_target=min_gap,
        previous_and_final_cpu_checks=2 * n,
        original_similarity_max_error=max_old,
        numpy_predictions=2 * files * len(ids),
        flips=flips,
    )
    print(record)
    (HERE / 'init_report' / 'audit.json').write_text(json.dumps(record, indent=2), encoding='utf8')


if __name__ == '__main__':
    run()
