"""回传追加诊断：按池等权，保留已封存的两项检验。不更改原始归档。"""
import argparse
import io
import json
from itertools import combinations_with_replacement, permutations
import os
from pathlib import Path
import zipfile

for env in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[env] = '4'

import numpy as np
import torch
import local_holdout as hold
from local_holdout import a, center, norm, Panel, load_json, sha, save_csv, study_maps
from analyze import conv
from verify_zip import verify

HERE = Path(__file__).resolve().parent
ARMS = ('A', 'B', 'sgd', 'adam', 'P')
METRICS = ('neighbor', 'step', 'centroid1', 'centroid2', 'shuffled2', 'decrease', 'head')
DTYPE = np.float64


def empirical(x):
    return dict(mean=float(x.mean()), std=float(x.std(ddof=1)), min=float(x.min()), max=float(x.max()))


def numpy_check(theta, ce, pred, train, target, probe, testids):
    """与云端打包卷积独立；每池两份固定权重用逐网络 float64。
    对同接近舍入边界的标签翻转报告计数，不修改原始分类。
    """
    errors = []
    differences = 0
    for j in [0, len(theta) // 2]:
        t = theta[j].astype('f8')
        x = np.concatenate([train, probe])
        h = conv(x, t[:100].reshape(4, 1, 5, 5), t[100:104])
        h = conv(h, t[104:392].reshape(8, 4, 3, 3), t[392:400])
        logits = h.reshape(len(x), 200) @ t[400:2400].reshape(10, 200).T + t[2400:]
        z = logits[: len(train)]
        value = (np.logaddexp.reduce(z, axis=1) - z[np.arange(len(z)), target]).mean()
        errors.append(float(abs(ce[j] - value)))
        differences += int((logits[len(train) :].argmax(1) != pred[j, testids]).sum())
    assert max(errors) < 1e-6
    return max(errors), differences


def audit(archive, folder, zz, entries):
    data = np.load(HERE / 'mnist.npz', allow_pickle=False)
    testids = np.arange(0, 10000, 10)
    pix = lambda arr: (
        (arr.astype('f4') / np.float32(255.0) - np.float32(data['mean'])) / np.float32(data['std'])
    ).astype('f8')[:, None]
    train = pix(data['x'])
    tx = pix(data['tx'][testids])
    audit = []
    thetas = {}
    predictions = {}
    for r in entries:
        j = r['id']
        key = r['arm'] + str(j)
        with np.load(io.BytesIO(archive.read('results/pool_%02d.npz' % j)), allow_pickle=False) as z:
            theta = z['theta']
            pred = z['predictions']
            ce = z['ce']
            assert np.unique(theta, axis=0).shape[0] == r['hard_unique']
            acc = np.mean(pred == data['ty'], axis=1)
            np.testing.assert_allclose(acc, z['acc'], atol=1e-12, rtol=0.0)
            assert np.max(ce) <= 0.01 and len(ce) == 256 and np.isfinite(theta).all()
            err, flip = numpy_check(theta, ce, pred, train, data['y'], tx, testids)
            thetas[key] = theta[::8].copy()
            # 每个独立池保留所有 256 个槽的全测试集预测频率向量。
            freq = np.stack([(pred == d).mean(0) for d in range(10)], axis=-1)
            predictions[key] = freq
            parent_ess = 1 / np.sum((np.bincount(z['root'], minlength=256) / 256) ** 2)
            assert np.isclose(parent_ess, r['family_ess'])
            observed = zz[key + '_summary'].mean(0)
            row = dict(
                id=j,
                arm=r['arm'],
                seed=r['seed'],
                seconds=r['seconds'],
                K_bits=r['K'],
                test_acc=r['acc'],
                test_ce=r['test_ce'],
                train_ce=r['mean_ce'],
                test_acc_sd=float(acc.std()),
                K_levels=r['level'],
                gate_pass=float((ce <= 0.01).mean()),
                n_unique=r['hard_unique'],
                ancestors=r['roots'],
                family_ess=parent_ess,
                root_max=r['families']['prior'][2],
                soft_accept=r['soft_accept'],
                hard_accept=r['hard_accept'],
                hard_mass=r['mass'],
                late_jump=r['window_rms'],
                frozen_shift=r['second_half_ce'] - r['first_half_ce'],
                old_centroid2=r['centroid2'],
                old_neighbor=r['neighbor'],
                cpu_ce_error=err,
                cpu_test_flips=flip,
                **dict(zip(METRICS, observed))
            )
            for label in ('ce30', 'ce10', 'ce03', 'hard'):
                row['ess_' + label] = r['families'][label][1]
            audit.append(row)
    save_csv(folder / 'pool_audit.csv', audit)
    bygroup = []
    rng = np.random.default_rng(270102)
    ia, ib = rng.integers(0, 12, (2, 8000, 12))
    for k in list(audit[0])[3:]:
        v = np.array([r[k] for r in audit])
        x, y = v[::2], v[1::2]
        draws = y[ib].mean(1) - x[ia].mean(1)
        rec = dict(
            measure=k,
            **{'A_' + key: val for key, val in empirical(x).items()},
            **{'B_' + key: val for key, val in empirical(y).items()},
            B_minus_A=y.mean() - x.mean(),
            lo=np.quantile(draws, 0.025),
            hi=np.quantile(draws, 0.975)
        )
        bygroup.append(rec)
    save_csv(folder / 'budget.csv', bygroup)
    print(
        '独立复算',
        len(audit),
        '池，训练 CE 最大偏差',
        max(v['cpu_ce_error'] for v in audit),
        '预测翻转',
        sum(v['cpu_test_flips'] for v in audit),
        flush=True,
    )
    return thetas, predictions


def observe(t, panel, prior_mean):
    collected = []
    labels = torch.from_numpy(panel.labels)
    for w in t.split(8):
        h1, h2, z = a.forward(w, panel.windows)
        collected.append([a.gram(h1).numpy(), a.gram(h2).numpy(), a.measures(h2)[1].numpy()])
    g1, g2, centroid = [np.concatenate(part) for part in zip(*collected)]
    mi = panel.maps
    cells, heat, ink = study_maps(t, panel.raw[mi], panel.labels[mi], panel.meta)
    funcs = hold.transforms(panel.templates, prior_mean, ink)
    centered = norm(center(heat))
    result = funcs(g2, centered)
    result['gram_raw'] = g2
    result['gram1'] = funcs(g1, centered)['gram']
    result['contribution'] = norm(center(cells))
    return result, centroid


def kernel_matrix(values, sizes):
    x = norm(center(np.concatenate(values).reshape(-1, 4, 25).astype('f8')))
    bounds = np.cumsum([0] + sizes)[:-1]
    lookup = np.repeat(np.arange(len(sizes)), sizes)
    bygroup = []
    for start in range(0, len(x), 48):
        u = x[start : start + 48]
        prod = (u.reshape(-1, 25) @ x.reshape(-1, 25).T).reshape(len(u), 4, len(x), 4)
        best = np.full((len(u), len(x)), -np.inf)
        for perm in permutations(range(4)):
            np.maximum(best, sum(prod[:, i, :, j] for i, j in enumerate(perm)) * 0.25, out=best)
        bygroup.append(np.add.reduceat(best, bounds, axis=1) / np.array(sizes)[None, :])
    full = np.add.reduceat(np.concatenate(bygroup), bounds, axis=0) / np.array(sizes)[:, None]
    np.testing.assert_allclose(full, full.T, atol=1e-10)
    return full


def avg(matrix, same=False):
    return (
        float((matrix.sum() - np.trace(matrix)) / (len(matrix) * (len(matrix) - 1)))
        if same
        else float(matrix.mean())
    )


def summarize_pairs(folder, arms, matrices, basename):
    groups = {k: np.flatnonzero(np.asarray(arms) == k) for k in ARMS if k in arms}
    rows = []
    for metric, s in matrices.items():
        for l, r in combinations_with_replacement(groups, 2):
            u, v = groups[l], groups[r]
            a0 = avg(s[np.ix_(u, u)], True)
            b0 = avg(s[np.ix_(v, v)], True)
            block = s[np.ix_(u, v)]
            paired = (l, r) == ('sgd', 'adam')
            score = avg(block, l == r or paired)
            rows.append(
                dict(
                    metric=metric,
                    left=l,
                    right=r,
                    n_left=len(u),
                    n_right=len(v),
                    within_left=a0,
                    within_right=b0,
                    cross=score,
                    delta=(a0 + b0) * 0.5 - score,
                    paired=float(block.diagonal().mean()) if paired else '',
                )
            )
    save_csv(folder / (basename + '.csv'), rows)
    np.savez_compressed(folder / (basename + '.npz'), arms=np.asarray(arms), **matrices)


@torch.no_grad()
def compute(folder, archive):
    seal = load_json(folder / 'sealed.json')
    assert (
        not seal['qa']
        and seal['archive_sha'] == sha(archive)
        and seal['forecast_sha256'] == sha(folder / 'static_forecast.npz')
    )
    cfg, status, entries = verify(archive)
    assert len(entries) == 24 and status['status'] == 'done' and (folder / 'prediction.csv').exists()
    panel = Panel(False)
    assert seal['panel_hash'] == panel.signature
    with np.load(folder / 'static_forecast.npz', allow_pickle=False) as z:
        zz = {k: z[k] for k in z.files}
    with zipfile.ZipFile(archive) as z:
        thetas, pred = audit(z, folder, zz, entries)
    prior = (zz['P0_gram'] + zz['P1_gram']) / 2
    for i in range(2):
        thetas['P' + str(i)] = a.prior(2027010201 + i)[:32].numpy()
    for name in ('sgd', 'adam'):
        with np.load(HERE / 'results_trained' / (name + '.npz'), allow_pickle=False) as z:
            thetas[name] = z['endpoint']
            pred[name] = z['predictions']
    pred_units = []
    pred_arms = []
    for k, val in pred.items():
        if k in ('sgd', 'adam'):
            pred_arms.extend([k] * len(val))
            pred_units.append(np.eye(10, dtype='f8')[val].reshape(len(val), -1))
        else:
            pred_arms.append(k[0])
            pred_units.append(val.reshape(1, -1))
    probs = np.concatenate(pred_units)
    summarize_pairs(folder, pred_arms, {'label_agreement': probs @ probs.T / 10000}, 'prediction_pairs')
    del pred, probs, pred_units
    units = {}
    arms = []
    weights = []
    sizes = []
    chosen = {}
    for k, v in thetas.items():
        result, cent = observe(torch.from_numpy(v), panel, prior)
        if k in zz or k + '_gram' in zz:
            np.testing.assert_allclose(result['gram_raw'].mean(0), zz[k + '_gram'], atol=2e-9)
            np.testing.assert_allclose(result['occlusion_raw'].mean(0), zz[k + '_heat'], atol=2e-9)
            np.testing.assert_allclose(cent, zz[k + '_summary'][:, 3], atol=1e-12)
        # 常规训练每起点为一个单位；静态的每个池为一个单位；未训练网络按模型独立。
        single = k in ('sgd', 'adam') or k.startswith('P')
        m = len(v) if single else 1
        arms.extend([k if k in ('sgd', 'adam') else k[0]] * m)
        sizes.extend([len(v) // m] * m)
        weights.append(v[:, :100].copy())
        for metric, z in result.items():
            u = norm(z).reshape(len(z), -1) / (np.sqrt(z.shape[1]) if z.ndim == 3 else 1.0)
            units.setdefault(metric, []).append(u if single else u.mean(0, keepdims=True))
        if k in ('sgd', 'adam'):
            for metric, z in result.items():
                chosen[k + '_' + metric] = z.mean(0)
        print('重算', k, flush=True)
    matrices = {}
    for metric, vals in units.items():
        vec = np.vstack(vals)
        matrices[metric] = vec @ vec.T
    matrices['matched_kernels'] = kernel_matrix(weights, sizes)
    summarize_pairs(folder, arms, matrices, 'pairs')
    np.savez_compressed(folder / 'trained_means.npz', **chosen)
    print('完成', len(arms), '个统计单位，含随机对照')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('folder', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    compute(args.folder, args.archive)
