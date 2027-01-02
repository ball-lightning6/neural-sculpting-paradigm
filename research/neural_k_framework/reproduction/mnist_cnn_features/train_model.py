"""训练时的原始全卷积计算，摘自 2000 图实验的 pilot.py。"""
import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

LAYERS = [
    (slice(0, 100), slice(100, 104), (4, 1, 5, 5)),
    (slice(104, 392), slice(392, 400), (8, 4, 3, 3)),
    (slice(400, 2400), slice(2400, 2410), (10, 200)),
]
BLOCKS = [slice(0, 104), slice(104, 400), slice(400, 2410), slice(0, 2410)]
PARAMETERS = 2410


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    os.replace(tmp, path)


def logits(theta, x):
    p, n = len(theta), len(x)
    w, b, shape = LAYERS[0]
    h = F.conv2d(
        x.repeat(1, p, 1, 1),
        theta[:, w].reshape(p * 4, 1, 5, 5),
        theta[:, b].reshape(-1),
        stride=2,
        groups=p,
    ).relu()
    w, b, shape = LAYERS[1]
    h = F.conv2d(
        h, theta[:, w].reshape(p * 8, 4, 3, 3), theta[:, b].reshape(-1), stride=2, groups=p
    ).relu()
    h = h.reshape(n, p, 200).permute(1, 0, 2)
    w, b, shape = LAYERS[2]
    return torch.bmm(h, theta[:, w].reshape(p, 10, 200).transpose(1, 2)) + theta[:, b, None].transpose(
        1, 2
    )


def losses(z, y):
    z = z.double()
    selected = z.gather(2, y[None, :, None].expand(len(z), -1, 1)).squeeze(2)
    return (torch.logsumexp(z, dim=2) - selected).mean(1)


@torch.no_grad()
def scores(theta, x, y, chunk):
    ce, acc = [], []
    for first in range(0, len(theta), chunk):
        z = logits(theta[first : first + chunk], x)
        ce.append(losses(z, y))
        acc.append((z.argmax(2) == y).double().mean(1))
    return torch.cat(ce), torch.cat(acc)


@torch.no_grad()
def test_metrics(theta, d, chunk=32):
    all_ce, all_acc, predictions = [], [], []
    for sub in theta.split(chunk):
        ce = torch.zeros(len(sub), device=theta.device, dtype=torch.float64)
        count = torch.zeros_like(ce)
        pp = []
        for x, y in zip(d["test_x"].split(250), d["test_y"].split(250)):
            z = logits(sub, x)
            ce += losses(z, y) * len(x)
            pred = z.argmax(2)
            count += (pred == y).sum(1)
            pp.append(pred.to("cpu", dtype=torch.uint8))
        all_ce.extend((ce / len(d["test_y"])).cpu().tolist())
        all_acc.extend((count / len(d["test_y"])).cpu().tolist())
        predictions.append(torch.cat(pp, dim=1))
    return {"ce": all_ce, "accuracy": all_acc}, torch.cat(predictions).numpy()


def prior_std(device):
    std = torch.empty(PARAMETERS, device=device)
    for i, (w, b, shape) in enumerate(LAYERS):
        fan_in = math.prod(shape[1:])
        std[w] = math.sqrt((2.0 if i < 2 else 1.0) / fan_in)
        std[b] = math.sqrt(1.0 / fan_in)
    return std


def init(count, scale, device, seed):
    generator = torch.Generator(device=device).manual_seed(seed)
    return (
        torch.randn((count, PARAMETERS), generator=generator, device=device) * prior_std(device) * scale
    )
