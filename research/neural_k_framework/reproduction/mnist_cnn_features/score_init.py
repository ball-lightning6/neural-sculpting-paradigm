"""不训练，只复用旧特征口径：独立池、通道匹配/留出和去模板 Gram。"""
import os

for var in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[var] = '4'
from pathlib import Path
import argparse, io, json, zipfile
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
REF = HERE / 'report'
import local_holdout as h
from local_holdout import a
from channel_pairs import scale, PICK, B

KEYS = ('matched_kernels', 'response1', 'response2', 'gram')
BASE = HERE / 'runs'
OUT = HERE / 'pairs'


def fixed_reference():
    old = {}
    root = REF / 'channels'
    for file, col in [
        (REF / 'pairs.npz', ('matched_kernels', 'gram')),
        (root / 'channel_units.npz', ('response1', 'response2')),
    ]:
        with np.load(file, allow_pickle=False) as z:
            codes = z['arms']
            pools = np.flatnonzero(np.isin(codes, ['A', 'B']))
            for k in col:
                mat = z[k]
                old[k, 'static'] = mat[np.ix_(pools, pools)]
                for tag in ['sgd', 'adam']:
                    ix = np.flatnonzero(codes == tag)
                    old[k, tag, 'within'] = mat[np.ix_(ix, ix)]
                    old[k, tag, 'cross'] = mat[np.ix_(ix, pools)]
    return old


class FeaturePanel:
    def __init__(self):
        panel = h.Panel(False)
        self.seal = h.load_json(REF / 'sealed.json')
        assert panel.signature == self.seal['panel_hash']
        self.x = panel.windows
        self.q = np.linalg.qr(panel.templates.T)[0]

    def encode(self, theta):
        k = theta[:, :100].reshape(len(theta), 4, -1).astype('f8')
        data = {'matched_kernels': h.norm(h.center(k))}
        temp = {}
        for w in torch.from_numpy(theta).split(8):
            h1, h2, _ = a.forward(w, self.x)
            for l, x in enumerate([h1, h2], 1):
                for j, idx in enumerate((PICK, B)):
                    arr = scale(x[:, idx].transpose(1, 2).flatten(2)).numpy()
                    temp.setdefault(('response' + str(l), j), []).append(arr)
            g = a.gram(h2).numpy()
            temp.setdefault('gram', []).append(h.norm(g - (g @ self.q) @ self.q.T))
        data.update({key: np.concatenate(parts) for key, parts in temp.items()})
        return data

    def static(self, archive):
        assert h.sha(archive) == self.seal['archive_sha']
        with zipfile.ZipFile(archive) as z:
            weights = []
            for i in range(24):
                raw = z.read('results/pool_%02d.npz' % i)
                r = json.loads(z.read('results/pool_%02d.json' % i))
                assert r['id'] == i and r['sha256'] == a.sha(raw)
                with np.load(io.BytesIO(raw), allow_pickle=False) as f:
                    weights.append(f['theta'][::8].copy())
        return self.encode(np.concatenate(weights))


def compare(features, reference):
    n, m = len(features['gram']), len(reference['gram'])
    slf = features is reference
    scores = {'gram': features['gram'] @ reference['gram'].T}
    for k in KEYS[:-1]:

        def mat(src):
            x = features[src]
            y = reference[src]
            c = x.shape[1]
            return (
                (x.reshape(n * c, -1) @ y.reshape(m * c, -1).T).reshape(n, c, m, c).transpose(0, 2, 1, 3)
            )

        fit = mat(k if k == KEYS[0] else (k, 0))
        val = fit if k == KEYS[0] else mat((k, 1))
        c = fit.shape[-1]
        if slf:
            ii, jj = np.triu_indices(n, 1)
        else:
            ii, jj = np.repeat(np.arange(n), m), np.tile(np.arange(m), n)
        # 让 SMC 的槽位作为行，保持与旧配对分析一致的平局处理。
        ix = np.stack([linear_sum_assignment(fit[i, j], maximize=True)[1] for i, j in zip(ii, jj)])
        v = val[ii[:, None], jj[:, None], np.arange(c)[None, :], ix].mean(1, dtype='f8')
        matrix = np.eye(n, m)
        matrix[ii, jj] = v
        if slf:
            matrix[jj, ii] = v
        scores[k] = matrix
    return scores


def offdiag(m):
    return m[~np.eye(len(m), dtype=bool)].mean()


def compute(path, panel, old, static):
    dest = OUT / path.name
    if dest.exists():
        return
    case = path.stem
    tag = case.split('_')[-1]
    with np.load(path, allow_pickle=False) as z:
        keep = z['step'] >= 0
        n = int(keep.sum())
        if n < 2:
            print('无有效配对', case, n)
            return
        trained = z['endpoint'][keep]
        features = panel.encode(trained)
        within = compare(features, features)
        between = compare(static, features)
        cross = {k: v.reshape(24, 32, n).mean(1).T for k, v in between.items()}
        if case.startswith('orig_base'):
            for k in KEYS:
                for t, ar in [('within', within[k]), ('cross', cross[k])]:
                    check = old[k, tag, t]
                    index = ~np.eye(n, dtype=bool) if t == 'within' else np.ones_like(ar, dtype=bool)
                    print('核验', tag, k, t, float(np.max(abs(ar[index] - check[index]))), flush=True)
                    np.testing.assert_allclose(ar[index], check[index], rtol=1e-5, atol=1e-5)
        alt = panel.encode(z['interpolated'][keep])
        interp = compare(alt, alt)
        val = dict(keep=keep)
        for k in KEYS:
            for name, x in [('within', within), ('cross', cross), ('shell', interp)]:
                val[name + '_' + k] = x[k]
        tmp = dest.with_suffix('.part.npz')
        np.savez_compressed(tmp, **val)
        tmp.replace(dest)
        print(
            case,
            n,
            '组内',
            np.round([offdiag(within[k]) for k in KEYS], 4),
            '跨组',
            np.round([cross[k].mean() for k in KEYS], 4),
            flush=True,
        )


@torch.no_grad()
def main(archive):
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    todo = [
        v for v in sorted(BASE.glob('*.npz')) if not (OUT / v.name).exists() and '.partial' not in v.name
    ]
    if not todo:
        return
    panel = FeaturePanel()
    old = fixed_reference()
    static = panel.static(archive)
    print('静态参照', np.round([offdiag(old[k, 'static']) for k in KEYS], 4), flush=True)
    while todo:
        path = todo.pop(0)
        compute(path, panel, old, static)
        if not todo:
            todo = [
                v
                for v in sorted(BASE.glob('*.npz'))
                if not (OUT / v.name).exists()
                and '.partial' not in v.name
                and int((np.load(v)['step'] >= 0).sum()) > 1
            ]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    main(parser.parse_args().archive)
