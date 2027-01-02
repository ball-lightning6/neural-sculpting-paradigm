"""从原参数文件按层拆张量，核对尺度、能量矩、输出平移与正齐次重标度。"""
import argparse
import csv
import json
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from returned_norms import read_endpoints
from model import sigma, raw_forward


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return {r['group']: r for r in csv.DictReader(f)}


def check(src, folder):
    out = folder / 'norms'
    a = read(out / 'rms.csv')
    b = read(out / 'balance.csv')
    calc = defaultdict(list)
    delta = []
    data = np.load(Path(__file__).with_name('mnist.npz'))
    imgs = (
        torch.tensor(data['tx'][:32, None], dtype=torch.float64) / 255.0 - data['mean'].item()
    ) / data['std'].item()
    torch.set_num_threads(2)
    for k, i, w, ce in read_endpoints(src, folder):
        t = torch.tensor(w, dtype=torch.float64)
        q = t / sigma('cpu')
        vals = []
        for v in [t, q]:
            blocks = [torch.linalg.vector_norm(l, dim=1) for l in v.split([104, 296, 2010], 1)]
            vals.extend([torch.linalg.vector_norm(v, dim=1), *blocks])
        v1 = vals[5].square()
        v2 = vals[6].square()
        w2 = q[:, 104:392].square().sum(1)
        w3 = q[:, 400:2400].square().sum(1)
        vals.extend([v1 - w2 + 184, v2 - w3 + 1704, 2 * (v1 + w2), 2 * (v2 + w3)])
        calc[k].append(torch.stack(vals).numpy())
        if k in ('A', 'B'):
            calc['SMC'].append(calc[k][-1])
        p = t[0].clone()
        q2 = p.clone()
        q2[:104] *= 1.91
        q2[104:392] *= 0.62 / 1.91
        q2[392:400] *= 0.62
        q2[400:2400] /= 0.62
        z = raw_forward(p, imgs)
        zz = raw_forward(q2, imgs)
        diff = (z - zz).abs().max().item()
        assert diff < 1e-9
        delta.append(diff)
        r = q2[400:2400].reshape(10, 200)
        r -= r.mean(0)
        q2[2400:] -= q2[2400:].mean()
        cc = raw_forward(q2, imgs).softmax(-1)
        torch.testing.assert_close(cc, z.softmax(-1), rtol=1e-10, atol=1e-10)
    for k, items in calc.items():
        v = np.concatenate(items, axis=1)
        xx, yy, aa, bb = v[8:]
        vals = [
            xx.mean(),
            yy.mean(),
            (xx ** 2).mean() / aa.mean(),
            (yy ** 2).mean() / bb.mean(),
            1 - xx.mean() / 184,
            1 - yy.mean() / 1704,
        ]
        np.testing.assert_allclose(
            vals,
            [float(b[k][m]) for m in ('gap12', 'gap23', 'fluct12', 'fluct23', 's12sq', 's23sq')],
            rtol=1e-9,
            atol=1e-9,
        )
        np.testing.assert_allclose(
            (v[:8] ** 2).mean(1) ** 0.5,
            [
                float(a[k][tag + '_' + block])
                for tag in ('raw', 'white')
                for block in ('total', 'conv1', 'conv2', 'head')
            ],
            rtol=1e-10,
        )
    result = dict(
        groups=list(calc), symmetry_examples=len(delta), max_logit_error=max(delta), verified=True
    )
    (out / 'checks.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    print(result)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('src', type=Path)
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    check(args.src, args.folder)
