"""事后压力测试：同图投影、类平均笔迹和只看墨量的简单对照。未训练新网络。"""
from pathlib import Path
import argparse
import numpy as np
from local_holdout import center, norm, remove_class, save_csv, cos
from returned_secondary import load
from model import ROOT


def maps(pixels, labels):
    with np.load(ROOT / 'mnist.npz', allow_pickle=False) as d:
        mus = np.stack([d['x'][d['y'] == k].astype(float).mean(0) for k in range(10)]) / 255
    original = pixels.astype(float) / 255
    # 负平方距离分类：遮挡后 logit 的“真类减其余均值”衰减，二次项与偏置均抵消。
    energy = original * (mus[labels] - mus.mean(0)) * (20.0 / 9.0)
    out = []
    for k in range(25):
        y, x = 4 * (k // 5), 4 * (k % 5)
        out.append(energy[:, y : y + 9, x : x + 9].sum((1, 2)))
    preds = np.stack(out, axis=1)

    def margin(u):
        vals = -((u[:, None] - mus[None]) ** 2).sum((2, 3))
        return (vals[np.arange(len(vals)), labels] - vals.mean(1)) * 10 / 9

    once = original.copy()
    once[:, 8:17, 12:21] = 0.0
    np.testing.assert_allclose(preds[:, 13], margin(original) - margin(once), atol=1e-10)
    return norm(center(preds))


def filter_maps(heat, ink, how):
    if how == 'raw':
        return heat
    sub = remove_class(heat[None])[0]
    if how == 'class_only':
        return sub
    mass = norm(remove_class(center(ink)[None]))[0]
    return sub - (sub * mass).sum(-1, keepdims=True) * mass


def measure(x, y):
    u, v = norm(x), norm(y)
    all_cos = u.reshape(10, 20, 25) @ v.reshape(10, 20, 25).transpose(0, 2, 1)
    diag = all_cos.diagonal(axis1=1, axis2=2).ravel()
    ranks = 1 + np.sum(all_cos.reshape(200, 20) > diag[:, None] + 1e-12, axis=1)
    loc = x.argmax(1)
    val = y[np.arange(len(y)), loc]
    return dict(
        cosine=diag.mean(),
        hit1=int(sum(ranks == 1)),
        hit3=int(sum(ranks <= 3)),
        area1=int(sum(loc == y.argmax(1))),
        area3=int(sum(np.sum(y > val[:, None], axis=1) < 3)),
        all_other=(all_cos.sum() - diag.sum()) / (200 * 19),
    )


def run(folder):
    means, ink, pics, digits, ids = load(folder)
    prototype = maps(pics, digits)
    output = []
    for mode in ('raw', 'class_only', 'residual'):
        for method in ('sgd', 'adam'):
            y = filter_maps(means[method]['occlusion_raw'], ink, mode)
            expected = means[method]['occlusion_raw' if mode == 'raw' else 'occlusion']
            if mode != 'class_only':
                np.testing.assert_allclose(y, expected, atol=1e-10)
            for k in ['A', 'B', 'P', 'pixel_prototype', 'ink_only']:
                if k == 'ink_only' and mode != 'raw':
                    continue
                raw = (
                    prototype
                    if k == 'pixel_prototype'
                    else center(ink)
                    if k == 'ink_only'
                    else means[k]['occlusion_raw']
                )
                x = filter_maps(raw, ink, mode)
                rec = measure(x, y)
                col = dict(optimizer=method, group=k, mode=mode, **rec)
                if k in ('A', 'B') and mode == 'residual':
                    # 更严苛：再从双方同时投掉每张图上欧氏原型模型的方向。
                    axis = norm(filter_maps(prototype, ink, mode))
                    project = lambda u: u - (u * axis).sum(1, keepdims=True) * axis
                    col['extra_cosine'] = cos(project(x), project(y))
                else:
                    col['extra_cosine'] = ''
                output.append(col)
    save_csv(folder / 'pixel_control.csv', output)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder', type=Path)
    run(p.parse_args().folder)
