"""复核 2000 图 CNN 全部终点范数；固定原初始化坐标，不调先验、不重训。"""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile
import numpy as np

HERE = Path(__file__).resolve().parent
SIGMA = np.repeat(
    np.sqrt(np.array([2 / 25, 1 / 25, 2 / 36, 1 / 36, 1 / 200, 1 / 200])), [100, 4, 288, 8, 2000, 10]
)
BLOCKS = {
    'total': slice(0, 2410),
    'conv1': slice(0, 104),
    'conv2': slice(104, 400),
    'head': slice(400, 2410),
    'w1': slice(0, 100),
    'b1': slice(100, 104),
    'w2': slice(104, 392),
    'b2': slice(392, 400),
    'w3': slice(400, 2400),
    'b3': slice(2400, 2410),
}
SEED = 2027010209


def save(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sqnorm(x):
    return (x * x).sum(1)


def metrics(theta):
    if not (theta.ndim == 2 and theta.shape[1] == 2410 and np.isfinite(theta).all()):
        raise ValueError('期望每行 2410 维有限参数')
    v = theta.astype('f8')
    result = {}
    for tag, t in [('raw', v), ('white', v / SIGMA)]:
        m = {k: np.sqrt(sqnorm(t[:, sl])) for k, sl in BLOCKS.items()}
        np.testing.assert_allclose(sum(m[k] ** 2 for k in ['conv1', 'conv2', 'head']), m['total'] ** 2)
        result.update({tag + '_' + k: arr for k, arr in m.items()})
        result[tag + '_weights'] = np.sqrt(m['w1'] ** 2 + m['w2'] ** 2 + m['w3'] ** 2)
        result[tag + '_head_fraction'] = (m['head'] / m['total']) ** 2
        result[tag + '_head_over_c1'] = m['head'] / m['conv1']
        result[tag + '_w_product'] = m['w1'] * m['w2'] * m['w3']
        for key in ('conv1', 'conv2', 'head'):
            result[tag + '_' + key + '_perparam'] = m[key] / np.sqrt(t[:, BLOCKS[key]].shape[1])
    # 去掉给各类别添加相同 logit 的读出分量；不改动原始权重。
    read = v[:, 400:2400].reshape(-1, 10, 200)
    w3 = read - read.mean(1, keepdims=True)
    b = v[:, 2400:] - v[:, 2400:].mean(1, keepdims=True)
    hs = sqnorm(w3.reshape(len(v), -1)) + sqnorm(b)
    result['head_centered'] = np.sqrt(hs)
    result['total_centered'] = np.sqrt(sqnorm(v[:, :400]) + hs)
    result['white_centered'] = np.sqrt(sqnorm(v[:, :400] / SIGMA[:400]) + 200 * hs)
    # 从每个输出反推计算图的平方路径和；卷积共享位置按展开边重复，不计 ReLU 门的开关。
    u = v[:, :100].reshape(-1, 4, 25)
    a = (u * u).sum(2) + v[:, 100:104] ** 2
    w2 = v[:, 104:392].reshape(-1, 8, 4, 9)
    bprop = np.einsum('noi,ni->no', (w2 * w2).sum(3), a) + v[:, 392:400] ** 2
    term = (w3.reshape(-1, 10, 8, 25) ** 2).sum((1, 3))
    result['path_centered'] = np.sqrt((bprop * term).sum(1) + sqnorm(b))
    return result


def read_endpoints(path, folder):
    meta = json.loads((folder / 'sealed.json').read_text('utf8'))
    with path.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == meta['archive_sha']
    assert not meta['qa'] and meta['completed'] == 24
    with zipfile.ZipFile(path) as z:
        for j in range(24):
            r = json.loads(z.read('results/pool_%02d.json' % j))
            raw = z.read('results/pool_%02d.npz' % j)
            assert r['id'] == j and hashlib.sha256(raw).hexdigest() == r['sha256']
            with np.load(io.BytesIO(raw), allow_pickle=False) as f:
                assert len(f['theta']) == 256 and (f['ce'] <= 0.01).all()
                yield r['arm'], j, f['theta'], f['ce']
    for tag in ('sgd', 'adam'):
        with np.load(HERE / 'results_trained' / (tag + '.npz'), allow_pickle=False) as z:
            if tag == 'sgd':
                initial = z['init']
                yield 'init', -1, initial, np.full(len(initial), np.nan)
            else:
                np.testing.assert_array_equal(initial, z['init'])
            assert (z['observed'][-1] <= 0.01).all()
            yield tag, -1, z['endpoint'], z['observed'][-1]
            yield tag + '_at01', -1, z['interpolated'], z['interpolated_ce']


def main(src, folder):
    out = folder / 'norms'
    out.mkdir(exist_ok=True)
    rows = []
    units = []
    groups = {}
    meta = []
    for arm, pool, w, ce in read_endpoints(src, folder):
        vals = metrics(w)
        keys = list(vals)
        x = np.stack(list(vals.values()), axis=1)
        groups.setdefault(arm, []).append(x)
        for i in range(len(x)):
            rows.append(
                dict(
                    group=arm,
                    pool=pool,
                    slot=i,
                    ce='' if np.isnan(ce[i]) else ce[i],
                    **dict(zip(keys, x[i]))
                )
            )
        if pool >= 0:
            units.append(
                dict(
                    group=arm,
                    pool=pool,
                    n=len(x),
                    ce=ce.mean(),
                    **dict(zip(keys, np.sqrt(np.mean(x * x, axis=0))))
                )
            )
        if arm == 'A' and pool == 0:
            q = w[:4].astype('f8')
            alpha = np.array([0.69, 0.95, 1.2, 1.7])
            beta = np.linspace(0.6, 1.5, 8)
            q[:, :100].reshape(-1, 4, 25)[:] *= alpha[None, :, None]
            q[:, 100:104] *= alpha
            q[:, 104:392].reshape(-1, 8, 4, 9)[:] *= (beta[:, None] / alpha[None, :])[None, :, :, None]
            q[:, 392:400] *= beta
            q[:, 400:2400].reshape(-1, 10, 8, 25)[:] /= beta[None, None, :, None]
            np.testing.assert_allclose(
                metrics(q)['path_centered'], vals['path_centered'][:4], rtol=1e-12
            )
    save(out / 'per_model.csv', rows)
    save(out / 'per_pool.csv', units)
    groups['SMC'] = [*groups['A'], *groups['B']]
    stats = {}
    long = []
    common = {}
    for name, batches in groups.items():
        v = np.vstack(batches)
        grams = np.stack([(q * q).mean(0) for q in batches]) if name in ('SMC', 'A', 'B') else v * v
        common[name] = grams
        rms = np.sqrt(grams.mean(0))
        stats[name] = dict(group=name, n=len(v), units=len(grams), **dict(zip(keys, rms)))
        for j, k in enumerate(keys):
            long.append(
                dict(
                    group=name,
                    metric=k,
                    rms=rms[j],
                    mean=v[:, j].mean(),
                    sd=v[:, j].std(ddof=1),
                    min=v[:, j].min(),
                    q05=np.quantile(v[:, j], 0.05),
                    q95=np.quantile(v[:, j], 0.95),
                    max=v[:, j].max(),
                )
            )
    save(out / 'rms.csv', list(stats.values()))
    save(out / 'detail.csv', long)
    rng = np.random.default_rng(SEED)

    def sample(n):
        return rng.multinomial(n, np.full(n, 1 / n), size=10000) / n

    a, b, t = sample(12), sample(12), sample(64)
    boot = {
        k: np.sqrt((a if k == 'A' else b if k == 'B' else t) @ v)
        for k, v in common.items()
        if k != 'SMC'
    }
    boot['SMC'] = np.sqrt((boot['A'] ** 2 + boot['B'] ** 2) / 2)
    comps = []
    for num, den in [
        ('B', 'A'),
        ('SMC', 'sgd'),
        ('SMC', 'adam'),
        ('sgd', 'adam'),
        ('SMC', 'sgd_at01'),
        ('SMC', 'adam_at01'),
        ('sgd', 'init'),
        ('adam', 'init'),
        ('SMC', 'init'),
    ]:
        for j, k in enumerate(keys):
            ratio = stats[num][k] / stats[den][k]
            interval = np.quantile(boot[num][:, j] / boot[den][:, j], [0.025, 0.975])
            comps.append(
                dict(
                    numerator=num, denominator=den, metric=k, ratio=ratio, lo=interval[0], hi=interval[1]
                )
            )
    save(out / 'ratios.csv', comps)
    for tag in ('raw', 'white'):
        print(tag, '| total, conv1, conv2, head, head fraction(E), centered, path, product')
        for name, row in stats.items():
            K = [tag + '_' + k for k in ['total', 'conv1', 'conv2', 'head']]
            z = [row[k] for k in K]
            print(
                name,
                np.round(
                    z
                    + [
                        (z[-1] / z[0]) ** 2,
                        row['total_centered' if tag == 'raw' else 'white_centered'],
                        row['path_centered'],
                        row[tag + '_w_product'],
                    ],
                    4,
                ),
            )
    print('initial theory', np.linalg.norm(SIGMA), len(SIGMA) ** 0.5)
    save(
        out / 'prior.csv',
        [
            dict(
                block=k,
                d=SIGMA[sl].size,
                raw_theory=np.linalg.norm(SIGMA[sl]),
                white_theory=np.sqrt(SIGMA[sl].size),
            )
            for k, sl in BLOCKS.items()
        ],
    )


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('archive', type=Path)
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    main(args.archive, args.folder)
