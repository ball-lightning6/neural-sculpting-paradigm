"""留出检验之后的 CNN 传统特征诊断。冻结所有主干，不使用优化器更新模型。"""
import os

for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '4'
import argparse
import io
import zipfile
from pathlib import Path
import numpy as np
from scipy.linalg import cho_factor, cho_solve
import torch
from torch.nn import functional as F
import local_holdout as h
from local_holdout import a, HERE, save_csv, load_json

NAMES = ('P', 'A', 'B', 'sgd', 'adam')
SHOW = [8, 3, 4, 9]
DAMP = 0.1


def probe(features, labels):
    # 去掉支持集均值并统一尺度。读出头用正规方程，不改变特征或分类模型。
    x = features.flatten(2).double()
    x = x - x[:, :500].mean(1, keepdim=True)
    x = x / x[:, :500].square().sum(2).mean(1).sqrt().clamp_min(1e-14)[:, None, None]
    u = x[:, :500]
    v = x[:, 500:]
    y = F.one_hot(labels[:500], 10).double() - 0.1
    dual = u.size(-1) > 500
    gram = u @ u.transpose(1, 2) if dual else u.transpose(1, 2) @ u
    gram.diagonal(dim1=1, dim2=2).add_(DAMP)
    rhs = y.expand(len(u), -1, -1) if dual else u.transpose(1, 2) @ y
    sol = torch.from_numpy(
        np.stack([cho_solve(cho_factor(g), b) for g, b in zip(gram.numpy(), rhs.numpy())])
    )
    w = u.transpose(1, 2) @ sol if dual else sol
    residual = u.transpose(1, 2) @ (u @ w - y) + DAMP * w
    assert float(residual.abs().max()) < 1e-8
    return ((v @ w).argmax(2) == labels[500:]).double().mean(1)


def head(w, h2):
    return h2.flatten(2).bmm(w[:, 400:2400].reshape(-1, 10, 200).transpose(1, 2)) + w[:, None, 2400:]


def second(t, h1):
    p, n = h1.shape[:2]
    z = F.conv2d(
        h1.transpose(0, 1).reshape(n, 4 * p, 12, 12),
        t[:, 104:392].reshape(8 * p, 4, 3, 3),
        t[:, 392:400].flatten(),
        stride=2,
        groups=p,
    )
    return z.relu().reshape(n, p, 8, 5, 5).transpose(0, 1)


def deactivate(t, one, two, z, y, use_mean=False):
    # 整个通道置零后重新计算其下游，原头不变。
    correct = (z.argmax(2) == y).reshape(len(t), 2, 500).double().mean(-1)
    effect = []
    for layer, act in enumerate([one, two], 1):
        delta = []
        for ch in range(act.shape[2]):
            masked = act.clone()
            masked[:, :, ch] = act[:, :500, ch].mean(1, keepdim=True) if use_mean else 0.0
            out = head(t, second(t, masked) if layer == 1 else masked)
            pred = out.argmax(2)
            remaining = (pred == y).reshape(len(t), 2, 500).double().mean(-1)
            flips = (pred[:, 500:] != z[:, 500:].argmax(2)).double().mean(-1)
            delta.append(torch.stack([*(correct - remaining).unbind(1), flips], 1))
        effect.append(torch.stack(delta, 1))
    return correct[:, 1], effect


def am(w, top2, meta):
    """固定神经元的连续像素盒 [0,1]，无图像先验。第一层精确，第二层仅报告找到的下界。"""
    assert not w.requires_grad
    w = w.double()
    first = (w[:100].reshape(4, 5, 5) > 0).double()

    def act(z):
        h = F.conv2d((z - meta['mean']) / meta['std'], w[:100].reshape(4, 1, 5, 5), w[100:104], stride=2)
        b = F.conv2d(h.relu(), w[104:392].reshape(8, 4, 3, 3), w[392:400], stride=2)
        return b.reshape(8, -1, 8)[torch.arange(8), :, torch.arange(8)]

    # 每通道同一组起点，再加真实高响应例，取全部访问点的最优值。
    noise = torch.rand(
        (15, 9, 9), generator=torch.Generator().manual_seed(2027010207), dtype=torch.float64
    )
    real = torch.as_tensor(top2[:, 0]).double().clamp_min(0) / 255
    z = torch.cat((real[:, None], noise[None].expand(8, -1, -1, -1)), 1).reshape(-1, 1, 9, 9)
    best = z.clone()
    scores = act(z)
    start = scores[:, 0].clone()
    for it in range(64):
        with torch.enable_grad():
            z = z.detach().requires_grad_(True)
            (g,) = torch.autograd.grad(act(z).sum(), z)
        z = (z.detach() + (0.16 if it < 40 else 0.04) * g.sign()).clamp(0, 1)
        now = act(z)
        best = torch.where((now > scores).reshape(-1, 1, 1, 1), z, best)
        scores = torch.maximum(now, scores)
    vals, index = scores.max(1)
    solved = best.reshape(8, -1, 9, 9)[torch.arange(8), index]
    assert torch.all(vals >= start - 1e-9)
    return dict(am1=first.numpy(), am2=solved.numpy(), best2=vals.numpy(), real2=start.numpy())


def case(w, panel, example, one, two, effect):
    out = {'kernel': w[:100].reshape(4, 5, 5).numpy().copy()}
    for level, (acts, kernel, stride) in enumerate([(one, 5, 2), (two, 9, 4)], 1):
        patches, index = a.top_examples(acts[:500], panel.raw[:500], kernel, stride)
        out[f'patch{level}'] = patches
        out[f'index{level}'] = index
        out[f'map{level}'] = acts[example].numpy().copy()
        out[f'damage{level}'] = effect[level - 1][0].numpy().copy()
    out.update(am(w, out['patch2'], panel.meta))
    # Grad-CAM 按原始真类分数对第二层 ReLU 输出求导；另算同一分数的精确线性分解与输入遮挡。
    u = two[example].double().detach().requires_grad_()
    with torch.enable_grad():
        v = F.linear(u.flatten(1), w[400:2400].double().reshape(10, 200), w[2400:].double())
        logit = v[torch.arange(len(example)), SHOW]
        (grad,) = torch.autograd.grad(logit.sum(), u)
    coeff = w[400:2400].double().reshape(10, 8, 5, 5)[SHOW]
    torch.testing.assert_close(grad, coeff)
    contribution = (grad * u.detach()).sum(1)
    cam = (grad.mean((2, 3), keepdim=True) * u.detach()).sum(1).relu()
    torch.testing.assert_close(contribution.sum((1, 2)) + w[2400:][SHOW].double(), logit.detach())
    patches = a.mask_cases(panel.raw[example], panel.meta)
    masked = a.forward(w[None], patches)[2].reshape(4, 25, 10)
    drop = logit.detach()[:, None] - masked[torch.arange(4), :, SHOW]
    out.update(
        gradcam=cam.numpy(),
        contrib=contribution.numpy(),
        occlusion=drop.reshape(4, 5, 5).numpy(),
        logit=logit.detach().numpy(),
        pred=v.detach().argmax(1).numpy(),
    )
    return out


def sources(archive):
    for i in range(2):
        yield 'P', i, a.prior(2027010201 + i)[:32]
    with zipfile.ZipFile(archive) as z:
        for j in range(24):
            with np.load(io.BytesIO(z.read('results/pool_%02d.npz' % j)), allow_pickle=False) as f:
                yield ('A' if j % 2 == 0 else 'B'), j, torch.from_numpy(f['theta'][::8].copy())
    for name in ('sgd', 'adam'):
        with np.load(HERE / 'results_trained' / (name + '.npz'), allow_pickle=False) as f:
            yield name, 0, torch.from_numpy(f['endpoint'])


@torch.no_grad()
def run(archive, folder):
    torch.set_num_threads(4)
    seal = load_json(folder / 'sealed.json')
    assert not seal['qa'] and seal['archive_sha'] == h.sha(archive)
    panel = h.Panel(False)
    assert seal['panel_hash'] == panel.signature
    out = folder / 'channels'
    out.mkdir(exist_ok=True)
    y = torch.from_numpy(panel.labels)
    ix = np.array([np.flatnonzero(panel.labels[500:] == k)[0] + 500 for k in SHOW])
    art = dict(ids=panel.ids, examples=panel.ids[ix], pics=panel.raw[ix], label=panel.labels)
    rows = []
    pixel = float(probe(panel.pixels[None], y)[0])
    for method, pool, t in sources(archive):
        local = []
        for off in range(0, len(t), 8):
            w = t[off : off + 8]
            one, two, z = a.forward(w, panel.windows)
            correct, effects = deactivate(w, one, two, z, y)
            _, baseline = deactivate(w, one, two, z, y, use_mean=True)
            if off == 0 and method + '_kernel' not in art:
                for name, x in case(w[0], panel, ix, one[0], two[0], effects).items():
                    art[method + '_' + name] = x
            summary = dict(accuracy=correct)
            for layer, h0 in enumerate([one, two], 1):
                damage = effects[layer - 1]
                picked = damage[:, :, 0].argmax(1)
                summary['probe' + str(layer)] = probe(h0, y)
                summary['pick' + str(layer)] = picked
                summary['selected_drop' + str(layer)] = damage[torch.arange(len(w)), picked, 1]
                summary['avg_drop' + str(layer)] = damage[:, :, 1].mean(1)
                summary['mean_drop' + str(layer)] = baseline[layer - 1][:, :, 1].mean(1)
                summary['fixed_mean_drop' + str(layer)] = baseline[layer - 1][
                    torch.arange(len(w)), picked, 1
                ]
                summary['flips' + str(layer)] = damage[:, :, 2].mean(1)
                for channel in range(h0.size(2)):
                    summary[f'drop_l{layer}c{channel+1}'] = damage[:, channel, 1]
                    summary[f'mean_l{layer}c{channel+1}'] = baseline[layer - 1][:, channel, 1]
            for j in range(len(w)):
                local.append(
                    dict(
                        method=method,
                        pool=pool,
                        slot=(off + j) * (8 if method in ('A', 'B') else 1),
                        **{k: v[j].item() for k, v in summary.items()},
                    )
                )
        print(method, pool, '二层线性读出', round(float(np.mean([r['probe2'] for r in local])), 4), flush=True)
        rows.extend(local)
    save_csv(out / 'models.csv', rows)
    result = []
    for method in NAMES:
        selected = [r for r in rows if r['method'] == method]
        vals = {
            k: np.mean([r[k] for r in selected])
            for k in (
                'accuracy',
                'probe1',
                'probe2',
                'avg_drop1',
                'avg_drop2',
                'selected_drop1',
                'selected_drop2',
                'flips1',
                'flips2',
                'mean_drop1',
                'mean_drop2',
                'fixed_mean_drop1',
                'fixed_mean_drop2',
            )
        }
        result.append(dict(method=method, n=len(selected), pixel_probe=pixel, **vals))
    save_csv(out / 'summary.csv', result)
    np.savez_compressed(out / 'features.npz', **art)
    print('完成', len(rows), '份主干，像素参照', pixel)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('archive', type=Path)
    p.add_argument('folder', type=Path)
    args = p.parse_args()
    run(args.archive, args.folder)
