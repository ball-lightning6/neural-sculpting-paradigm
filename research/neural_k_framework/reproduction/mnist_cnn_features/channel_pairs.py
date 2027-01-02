"""在 A 面板确定通道配对，在 B 面板比较逐点响应、笔画偏好及实际消融效应。"""
import os

for var in ('MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[var] = '4'
from pathlib import Path
import argparse
import json
import time
from itertools import combinations_with_replacement

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import csr_matrix, vstack
import torch
import torch.nn.functional as F
from returned_channels import sources, a, h, second, head, am, load_json, save_csv
from returned_tests import estimates, draws, SEED, NBOOT, PAIRS, LABELS

N = 960
STEPS = (4, 8)
GROUPS = ('A', 'B', 'sgd', 'adam', 'P')
PICK = np.arange(500).reshape(10, 50)[:, :20].ravel()
B = PICK + 500
TRAIN = np.arange(500)
EXTRAS = ('response', 'within_digit', 'patch', 'strong', 'mean_ablation', 'am', 'unaligned', 'fit')


def scale(v):
    return F.normalize(v - v.mean(-1, keepdim=True), dim=-1, eps=1e-9)


def tops(x):
    # 对相同图片、相同感受野位置做强响应重叠。边界平分票，不用零响应凑名额。
    k = x.shape[-1] // 100
    bound = x.topk(k, dim=-1, sorted=True).values[:, :, -1:]
    greater = (x > bound).float()
    tie = ((x == bound) & (x > 0)).float()
    keep = greater + tie * ((k - greater.sum(2, keepdim=True)) / tie.sum(2, keepdim=True).clamp_min(1))
    return csr_matrix((keep.flatten(0, 1) / np.sqrt(k)).numpy()), (keep.sum(-1) / k).numpy()


def preferred(acts, images, kernel, stride, count):
    # 每幅输入至多取一次，按峰值降序取不同图上的最强感受野。
    bank = images.unfold(1, kernel, stride).unfold(2, kernel, stride).flatten(1, 2)
    peaks, loc = acts.flatten(3).max(-1)
    ix = torch.argsort(peaks, dim=1, descending=True, stable=True)[:, :count, :]
    xy = loc.gather(1, ix)
    valid = peaks.gather(1, ix) > 0
    patch = bank[ix, xy].float() / 255
    return patch.permute(0, 2, 1, 3, 4), valid.transpose(1, 2)


def intervene(t, x, z, labels, first):
    # 分差＝真类 logit 减其他九类均值。去掉通道携带的个体信息，保持该位置的正常平均值。
    def margin(v):
        return (
            10.0
            / 9.0
            * (v.gather(2, labels.view(1, -1, 1).expand(len(t), -1, 1)).squeeze(-1) - v.mean(-1))
        )

    y = margin(z[:, B].double())
    p = x[:, B].clone()
    scores = []
    for ch in range(p.size(2)):
        old = p[:, :, ch].clone()
        p[:, :, ch] = x[:, :500, ch].mean(1, keepdim=True)
        pred = head(t, second(t, p) if first else p)
        scores.append(y - margin(pred.double()))
        p[:, :, ch] = old
    return torch.stack(scores, dim=1)


def feature_arrays(channels, positions):
    return {
        k: np.empty((N, channels, n), dtype='f4')
        for k, n in {
            'fit': 200 * positions,
            'response': 200 * positions,
            'patch': 25 if channels == 4 else 81,
            'am': 25 if channels == 4 else 81,
            'mean_ablation': 200,
        }.items()
    }


def gather(archive, out):
    seal = load_json(out / 'sealed.json')
    assert not seal['qa'] and seal['archive_sha'] == h.sha(archive)
    panel = h.Panel(False)
    assert panel.signature == seal['panel_hash']
    return gather_batches(sources(archive), panel, out / 'channels')


def gather_batches(batches, panel, output, on_batch=None):
    """固定面板与通道规则；跨档复算可在相同的前向结果上同步测探针和消融。"""
    t0 = time.monotonic()
    observations = [feature_arrays(4, 144), feature_arrays(8, 25)]
    raw = torch.tensor(panel.raw)
    record = []
    ids = []
    examples = {}
    sparse = [[], []]
    sel = [int(B[np.flatnonzero(panel.labels[B] == x)[0]]) for x in [8, 3]]
    cams = np.empty((N, 200, 25), dtype='f4')
    signed = np.empty_like(cams)
    idx = 0
    for key, pool, t in batches:
        for offset in range(0, len(t), 8):
            w = t[offset : offset + 8]
            one, two, z = a.forward(w, panel.windows)
            if on_batch is not None:
                on_batch(key, pool, offset, w, one, two, z)
            n = len(w)
            si = slice(idx, idx + n)
            # 同口径 Grad-CAM：真类单一 logit，不跨类别取差。
            weights = w[:, 400:2400].reshape(n, 10, 8, 5, 5)[:, panel.labels[B]]
            m = (weights.mean((-1, -2))[:, :, :, None, None] * two[:, B]).sum(2).relu().flatten(2)
            cams[si] = scale(m).numpy()
            signed[si] = scale((weights * two[:, B]).sum(2).flatten(2)).numpy()
            info = []
            for l, (x, k, st) in enumerate(((one, 5, 2), (two, 9, 4))):
                arr = observations[l]

                def loc(ix):
                    return x[:, ix].transpose(1, 2).flatten(2)

                v = loc(B)
                arr['fit'][si] = scale(loc(PICK)).numpy()
                arr['response'][si] = scale(v).numpy()
                sp, volume = tops(v)
                sparse[l].append(sp)
                top, ok = preferred(x[:, B], raw[B], k, st, 20)
                avg = (top * ok[..., None, None]).sum(2) / ok.sum(2).clamp_min(1)[..., None, None]
                arr['patch'][si] = scale(avg.flatten(2)).numpy()
                damage = intervene(w, x, z, torch.as_tensor(panel.labels[B]), l == 0)
                arr['mean_ablation'][si] = scale(damage).numpy()
                info.append((volume, ok.float().mean(-1).numpy()))
                if key not in examples:
                    for j in [0]:
                        examples[key + f'_map{l}'] = x[j, sel].numpy().copy()
                        examples[key + f'_prototype{l}'] = avg[j].numpy().copy()
                        examples[key + f'_peaks{l}'] = top[j, :, :3].numpy().copy()
            # 用与通道图谱相同的 16 个起点规则；首个为 A 面板的真实局部。
            start, _ = preferred(two[:, :500], raw[:500], 9, 4, 1)
            for j in range(n):
                sol = am(w[j], np.rint(255 * start[j].numpy()), panel.meta)
                for l in range(2):
                    observations[l]['am'][idx + j] = sol['am' + str(l + 1)].reshape(STEPS[l], -1)
                ids.append((key, pool, offset + j))
                record.append(
                    dict(
                        group=key,
                        pool=pool,
                        slot=(offset + j) * (8 if key in ('A', 'B') else 1),
                        cam_zero=float((m[j].amax(-1) == 0).float().mean()),
                        active_top1=float(info[0][0][j].mean()),
                        active_top2=float(info[1][0][j].mean()),
                        enough_images1=float(info[0][1][j].mean()),
                        enough_images2=float(info[1][1][j].mean()),
                    )
                )
            if key not in examples:
                examples[key] = idx
                examples[key + '_kernels'] = w[0, :100].reshape(4, 5, 5).numpy().copy()
            idx += n
        print('特征', key, pool, idx, round(time.monotonic() - t0, 1), flush=True)
    assert idx == N
    save_csv(output / 'channel_validity.csv', record)
    examples['image'] = panel.raw[sel]
    for l in range(2):
        observations[l]['strong'] = vstack(sparse[l]).tocsr()
    return ids, observations, examples, cams, signed


def multiply(v, chunk=128):
    # 用小批次作内积，以免构建模型对 × 图片 × 通道的完整大张量。
    n, c, d = v.shape
    x = v.reshape(n * c, d)
    out = np.empty((n * c, n * c), dtype=np.float32)
    for i in range(0, len(x), chunk * c):
        out[i : i + chunk * c] = x[i : i + chunk * c] @ x.T
    return out.reshape(n, c, n, c).transpose(0, 2, 1, 3)


def selected_values(matrix, order):
    return np.take_along_axis(matrix, order[:, :, :, None], axis=-1)[..., 0]


def matching(arr, c, l, examples):
    n = len(arr['fit'])
    train = multiply(arr.pop('fit'))
    # 真正跨样本的一对一匹配。每组都采用同一规则；不能取负、旋转或平移。
    order = np.zeros((n, n, c), dtype=np.uint8)
    ii, jj = np.triu_indices(n, 1)
    choices = np.array(
        [linear_sum_assignment(train[i, j], maximize=True)[1] for i, j in zip(ii, jj)], dtype='u1'
    )
    order[ii, jj] = choices
    order[jj, ii] = np.argsort(choices, axis=-1)
    order[np.arange(n), np.arange(n)] = np.arange(c)
    out = {'fit': selected_values(train, order).mean(2)}
    del train
    for k in ('response', 'within_digit', 'patch', 'mean_ablation', 'strong', 'am'):
        if k == 'strong':
            x = arr.pop(k)
            corr = (x @ x.T).toarray().reshape(n, c, n, c).transpose(0, 2, 1, 3)
        elif k == 'am':
            # 同位置像素的绝对差。白/黑常量也有定义，和相关系数不可横比。
            x = arr.pop(k)
            from scipy.spatial.distance import cdist

            x = x.reshape(n * c, -1).astype(float)
            corr = np.empty((n * c, n * c), dtype='f4')
            for i in range(0, n * c, 128):
                corr[i : i + 128] = 1.0 - cdist(x[i : i + 128], x, metric='cityblock') / x.shape[1]
            corr = corr.reshape(n, c, n, c).transpose(0, 2, 1, 3)
        else:
            if k == 'within_digit':
                x = arr.pop('response').reshape(n, c, 10, 20, -1)
                x -= x.mean(3, keepdims=True)
                x = x.reshape(n, c, -1)
                for i in range(0, n, 16):
                    tmp = x[i : i + 16]
                    tmp /= np.maximum(np.linalg.norm(tmp, axis=-1, keepdims=True), 1e-10)
            else:
                x = arr[k]
            corr = multiply(x)
        if k == 'response':
            out['unaligned'] = corr.mean((2, 3))
        scores = selected_values(corr, order)
        out[k] = scores.mean(-1)
        for group in GROUPS:
            i, j = examples['sgd'], examples[group]
            examples[group + f'_order{l}'] = order[i, j].copy()
            examples[group + f'_sgd_{k}{l}'] = scores[i, j].copy()
        del corr, scores
        print('匹配', l + 1, k, flush=True)
    return {k + str(l + 1): v for k, v in out.items()}


def reduce_units(ids, matrices):
    # 汇总时只跨独立池。常规训练和随机模型各以起点为单位。
    arms = []
    sizes = []
    for i, (k, p, j) in enumerate(ids):
        if k not in ('A', 'B') or j == 0:
            arms.append(k)
            sizes.append(1 if k not in ('A', 'B') else 32)
    starts = np.cumsum([0] + sizes)[:-1]
    counts = np.array(sizes)
    assert sum(sizes) == len(ids)
    units = {}
    for key, mat in matrices.items():
        assert np.isfinite(mat).all()
        np.testing.assert_allclose(mat, mat.T, atol=1e-5)
        x = np.add.reduceat(mat.astype('f8'), starts, axis=0)
        units[key] = np.add.reduceat(x, starts, axis=1) / counts[:, None] / counts[None, :]
    return np.array(arms), units


def pair_matrices(observations, examples, cams, signed):
    matrices = {}
    for l, arr in enumerate(observations):
        matrices.update(matching(arr, STEPS[l], l, examples))
    for key, vec in [('gradcam', cams), ('contribution', signed)]:
        x = vec.reshape(N, -1)
        z = x @ x.T
        matrices[key] = z / 200.0
        if key == 'gradcam':
            usable = (np.linalg.norm(vec, axis=-1) > 0.5).astype('f4')
            sizes = usable @ usable.T
            matrices['gradcam_active'] = z / np.maximum(sizes, 1)
            matrices['gradcam_coverage'] = sizes / 200.0
    return matrices


def run(archive, folder):
    torch.set_num_threads(3)
    ids, observations, examples, cams, signed = gather(archive, folder)
    path = folder / 'channels'
    matrices = pair_matrices(observations, examples, cams, signed)
    arms, units = reduce_units(ids, matrices)
    np.savez_compressed(path / 'channel_units.npz', arms=arms, **units)
    np.savez_compressed(path / 'matched_examples.npz', **examples)
    print('矩阵完成', len(matrices), len(arms), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive', type=Path)
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    with torch.no_grad():
        run(args.archive, args.folder)
