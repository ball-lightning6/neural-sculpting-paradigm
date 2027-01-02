"""四档固定槽位、同面板比较；前三档按选中槽的 logw 重新归一。"""
import argparse
import numpy as np
import torch
from scipy.sparse import csr_matrix

import channel_pairs as cp
from returned_channels import probe, deactivate
from local_holdout import Panel, a, load_json, norm, save_csv
from model import load, patches, grouped
from returned_pairs import observe, kernel_matrix
from sweep_inputs import NODES, SLOTS, LEVELS, REF, SCORES, score_file


def inputs(tag):
    for i in range(2):
        yield 'P', i, a.prior(2027010201 + i)[:32], np.ones(32) / 32
    for j in range(24):
        with np.load(score_file(j, tag), allow_pickle=False) as f:
            p = f['prob'][SLOTS]
            yield 'AB'[j % 2], j, torch.from_numpy(f['selected']), p / p.sum()
    for name in ('sgd', 'adam'):
        with np.load(SCORES / f'{name}_{tag}.npz', allow_pickle=False) as f:
            yield name, 0, torch.from_numpy(f['selected']), np.ones(64) / 64


def merger(batches):
    # 池内加权。训练和未训练对照逐起点保留，不能先混合再配对。
    rows = []
    weights = []
    start = 0
    for group, _, t, w in batches:
        if group in ('A', 'B'):
            rows.extend([start] * len(w))
            weights.extend(w)
            start += 1
        else:
            rows.extend(range(start, start + len(t)))
            weights.extend([1.0] * len(t))
            start += len(t)
    assert start == 216 and len(rows) == 960
    m = csr_matrix((weights, (rows, np.arange(len(rows)))), shape=(start, len(rows)))
    np.testing.assert_allclose(np.asarray(m.sum(axis=1)).ravel(), 1)
    return m


@torch.no_grad()
def core(tag, batches, panel, px, prior):
    dest = LEVELS / tag
    units = {}
    raw = {}
    arms = []
    kernels = []
    for group, j, t, w in batches:
        n = len(t)
        single = group not in ('A', 'B')

        def reduce(x):
            return x if single else np.einsum('i,i...->...', w, x)[None]

        arms.extend([group] * (n if single else 1))
        kernels.append(t[:, :100].numpy())
        data, _ = observe(t, panel, prior)
        for key, x in data.items():
            if key in ('gram', 'residual3', 'occlusion', 'occlusion_raw'):
                raw.setdefault(key, []).append(reduce(x))
            vec = norm(x).reshape(n, -1) / (np.sqrt(x.shape[1]) if x.ndim == 3 else 1.0)
            units.setdefault(key, []).append(reduce(vec))
        del data
        pred = torch.cat(
            [torch.cat([grouped(u, p)[0].argmax(2) for p in px], 1) for u in t.split(16)]
        ).numpy()
        freq = np.eye(10)[pred].reshape(n, -1) / 100
        units.setdefault('label_agreement', []).append(reduce(freq))
        if group not in ('A', 'B') or j % 6 == 5:
            print(tag, group, j, flush=True)
    assert len(arms) == 216
    mat = {}
    for k, vs in units.items():
        x = np.vstack(vs)
        mat[k] = x @ x.T
    m = kernel_matrix(kernels, [1] * 960)
    r = merger(batches)
    mat['matched_kernels'] = r @ (r @ m).T
    np.savez_compressed(dest / 'core.npz', arms=arms, **mat)
    arms = np.array(arms)
    vectors = {}
    for k, vs in raw.items():
        x = np.vstack(vs)
        # 保留二层均值内积供整池重抽、保留逐图遮挡以按图重新归一。
        if k == 'gram':
            vectors['gram_inner'] = x @ x.T
        if k == 'occlusion':
            vectors['maps'] = x
        for g in ['P', 'A', 'B', 'sgd', 'adam', 'SMC']:
            ii = np.isin(arms, ('A', 'B')) if g == 'SMC' else arms == g
            vectors[g + '_' + k] = x[ii].mean(0)
            if g in ['sgd', 'adam']:
                for side in (0, 1):
                    vectors[f'{g}{side}_' + k] = x[ii][side::2].mean(0)
    np.savez_compressed(dest / 'vectors.npz', arms=arms, **vectors)
    print(tag, '完成', flush=True)


@torch.no_grad()
def channels(tag, batches, panel):
    dest = LEVELS / tag
    y = torch.from_numpy(panel.labels)
    weights = {(k, p): w for k, p, t, w in batches}
    rows = []

    def probes(k, pool, offset, w, one, two, z):
        correct, zero = deactivate(w, one, two, z, y)
        _, replaced = deactivate(w, one, two, z, y, use_mean=True)
        summary = {'accuracy': correct}
        for l, h in enumerate((one, two), 1):
            summary['probe' + str(l)] = probe(h, y)
            for prefix, damage in [('avg_drop', zero), ('mean_drop', replaced)]:
                summary[prefix + str(l)] = damage[l - 1][:, :, 1].mean(1)
        for j in range(len(w)):
            slot = offset + j
            rows.append(
                dict(
                    method=k,
                    pool=pool,
                    slot=slot * (8 if k in ('A', 'B') else 1),
                    prob=weights[k, pool][slot],
                    **{name: v[j].item() for name, v in summary.items()},
                )
            )

    items = ((k, j, t) for k, j, t, _ in batches)
    ids, obs, examples, cams, signed = cp.gather_batches(items, panel, dest, on_batch=probes)
    assert ids == [(k, p, j) for k, p, t, _ in batches for j in range(len(t))]
    save_csv(dest / 'models.csv', rows)
    r = merger(batches)
    arms = [k for k, p, j in ids if k not in ('A', 'B') or j == 0]
    reduced = {}
    for key, mat in cp.pair_matrices(obs, examples, cams, signed).items():
        v = r @ (r @ mat).T
        np.testing.assert_allclose(v, v.T, atol=1e-5)
        reduced[key] = (v + v.T) / 2
    np.savez_compressed(dest / 'channel_units.npz', arms=arms, **reduced)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nodes', nargs='+', choices=NODES, default=NODES)
    args = parser.parse_args()
    torch.set_num_threads(3)
    panel = Panel(False)
    assert panel.signature == load_json(REF / 'sealed.json')['panel_hash']
    px = [patches(v) for v in load('cpu')['tx'].split(500)]
    with np.load(REF / 'static_forecast.npz', allow_pickle=False) as d:
        prior = (d['P0_gram'] + d['P1_gram']) / 2
    for tag in args.nodes:
        dest = LEVELS / tag
        dest.mkdir(parents=True, exist_ok=True)
        batches = list(inputs(tag))
        core(tag, batches, panel, px, prior)
        if tag != 'ce01':
            channels(tag, batches, panel)


if __name__ == '__main__':
    main()
