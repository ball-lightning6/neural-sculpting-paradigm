"""静态与训练端点共用的特征提取、遮挡和独立 NumPy 前向。"""
import hashlib
import math
import numpy as np
import torch
import torch.nn.functional as F

N = 1024  # 为重现参照组，生成完整随机带，再取每带前 32 份。


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalize(raw, meta):
    return (torch.tensor(raw, dtype=torch.float32)[:, None] / 255.0 - meta['mean']) / meta['std']


def prior(seed):
    gen = torch.Generator().manual_seed(seed)
    scale = torch.cat(
        [
            torch.full((n,), math.sqrt(k / fan))
            for n, k, fan in [
                (100, 2, 25),
                (4, 1, 25),
                (288, 2, 36),
                (8, 1, 36),
                (2000, 1, 200),
                (10, 1, 200),
            ]
        ]
    )
    return torch.randn((N, 2410), generator=gen, dtype=torch.float32) * scale


def first_windows(x):
    return F.unfold(x, 5, stride=2).transpose(1, 2).contiguous().view(-1, 25)


def forward(t, windows):
    # 第一层共享输入，第二层按模型分组卷积；输出依次为 [模型，图，通道，行，列]。
    p = len(t)
    h1 = (windows @ t[:, :100].reshape(p * 4, 25).T + t[:, 100:104].reshape(-1)).relu_()
    h1 = h1.view(-1, 12, 12, p * 4).permute(0, 3, 1, 2)
    h2 = F.conv2d(
        h1, t[:, 104:392].reshape(p * 8, 4, 3, 3), t[:, 392:400].reshape(-1), stride=2, groups=p
    ).relu_()
    h1 = h1.reshape(-1, p, 4, 12, 12).transpose(0, 1)
    h2 = h2.reshape(-1, p, 8, 5, 5).transpose(0, 1)
    z = h2.flatten(2).bmm(t[:, 400:2400].view(p, 10, 200).transpose(1, 2)) + t[:, None, 2400:]
    return h1, h2, z


def kernels(t):
    a = t[:, :100].view(-1, 4, 5, 5).double()
    a = a - a.mean((-2, -1), keepdim=True)
    # 同时使用水平和垂直相邻点对；去掉每个卷积核的直流分量。
    left = torch.cat([a[:, :, :-1].flatten(2), a[:, :, :, :-1].flatten(2)], -1)
    right = torch.cat([a[:, :, 1:].flatten(2), a[:, :, :, 1:].flatten(2)], -1)
    neighbor = F.cosine_similarity(left, right, dim=-1)
    y, x = np.mgrid[-2:3, -2:3]
    templates = np.stack(
        [
            np.tanh(3 * (x * np.cos(r) + y * np.sin(r) - off))
            for r in np.arange(12) * np.pi / 12
            for off in (-1, 0, 1)
        ]
    )
    m = torch.from_numpy(templates.reshape(-1, 25))
    m = F.normalize(m - m.mean(1, keepdim=True))
    step = (F.normalize(a.flatten(2), dim=-1) @ m.T).abs().amax(2)
    return neighbor, step


def measures(h):
    # 两个面板各 10 类，每类 50 张；只做描述性测量，不更新任何模型参数。
    z = h.flatten(2).double()
    a, b = z.chunk(2, dim=1)
    ca = a.view(len(h), 10, 50, -1).mean(2)
    cb = b.view(len(h), 10, 50, -1).mean(2)
    dist = ca.square().sum(2)[:, None] - 2 * b.bmm(ca.transpose(1, 2))
    correct = dist.argmin(2) == torch.arange(10).repeat_interleave(50)
    ca = ca - ca.mean(1, keepdim=True)
    cb = cb - cb.mean(1, keepdim=True)
    scatter = (z - z.mean(1, keepdim=True)).square().sum(2).mean(1)
    ratio = (ca * cb).sum(2).mean(1) / scatter.clamp_min(1e-15)
    return ratio, correct.double().mean(1)


def gram(h):
    # A 面板每类前 20 张；每个网络分别中心化及归一化后再求池均值。
    z = h[:, :500].reshape(len(h), 10, 50, -1)[:, :, :20].reshape(len(h), 200, -1)
    z = z - z.mean(1, keepdim=True)
    return F.normalize(z.bmm(z.transpose(1, 2)).flatten(1).double(), dim=1)


def study_maps(t, raw, y, meta):
    # B 中每个数字固定 20 例；保持同一参考类，错误预测也照常计入。
    pics = np.repeat(raw[:, None], 25, axis=1)
    ink = []
    for k in range(25):
        row, col = 4 * (k // 5), 4 * (k % 5)
        ink.append(raw[:, row : row + 9, col : col + 9].sum((1, 2)))
        pics[:, k, row : row + 9, col : col + 9] = 0
    win = first_windows(normalize(raw, meta))
    masked = first_windows(normalize(pics.reshape(-1, 28, 28), meta))
    coef = (torch.nn.functional.one_hot(torch.from_numpy(y), num_classes=10).double() * 10 - 1) / 9
    cells, changes = [], []
    for w in t.split(8):
        _, h, z = forward(w, win)
        zm = forward(w, masked)[2].reshape(len(w), len(y), 25, 10)
        delta = torch.einsum('bni,ni->bn', z.double(), coef)
        importance = delta[:, :, None] - torch.einsum('bnsi,ni->bns', zm.double(), coef)
        weights = torch.einsum('bif,ni->bnf', w[:, 400:2400].double().reshape(len(w), 10, 200), coef)
        contrib = (weights * h.flatten(2)).reshape(len(w), len(y), 8, 25).sum(2)
        offset = w[:, 2400:].double() @ coef.T
        assert (contrib.sum(-1) + offset - delta).abs().max() < 1e-4
        cells.append(contrib)
        changes.append(importance)
    return torch.cat(cells).numpy(), torch.cat(changes).numpy(), np.stack(ink, 1).astype(float)


def mask_cases(pics, meta):
    out = np.repeat(pics[:, None, :, :], 25, axis=1)
    for i in range(25):
        a, b = divmod(i, 5)
        out[:, i, 4 * a : 4 * a + 9, 4 * b : 4 * b + 9] = 0
    return first_windows(normalize(out.reshape(-1, 28, 28), meta))


def top_examples(h, raw, kernel, stride):
    # 每幅图至多选一个位置；没有激活的通道不挑同分的背景。
    val, loc = h.flatten(2).max(-1)
    patches = np.full((h.shape[1], 6, kernel, kernel), -1, dtype=np.int16)
    index = np.full((h.shape[1], 6, 3), -1, dtype=np.int32)
    for j in range(h.shape[1]):
        for rank, i in enumerate(torch.argsort(val[:, j], descending=True, stable=True)[:6].tolist()):
            if val[i, j] <= 0:
                break
            y, x = divmod(loc[i, j].item(), h.shape[-1])
            x *= stride
            y *= stride
            patches[j, rank] = raw[i, y : y + kernel, x : x + kernel]
            index[j, rank] = (i, y, x)
    return patches, index


def conv(x, w, b):
    k = w.shape[-1]
    view = np.lib.stride_tricks.sliding_window_view(x, (k, k), axis=(2, 3))[:, :, ::2, ::2]
    return np.maximum(0, np.einsum('ncyxij,ocij->noyx', view, w, optimize=True) + b[None, :, None, None])
