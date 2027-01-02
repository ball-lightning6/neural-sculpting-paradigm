"""按 2000 图历史协议补存常规训练权重。仅训练两组参考，不启动采样。"""
import argparse
import os
import platform
import subprocess
import time

import numpy as np
import torch
import train_model as p
from prepare import ROOT, TRAIN_HASH
from model import configure, load
from run import manifest

OUT = ROOT / 'results_trained'
NODES = (0.3, 0.1, 0.03, 0.01)
INIT, ORDER = 2026111410, 2026111411


def check_stop():
    if any((d / 'STOP').exists() for d in (ROOT, OUT, ROOT / 'runs', ROOT / 'reuse')):
        raise RuntimeError('检测到停止标志')


def setup():
    configure()
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('请通过 CUDA_VISIBLE_DEVICES 指定一张空闲 CUDA 卡，不回退到 CPU。')
    torch.cuda.set_device(0)
    return torch.device('cuda:0')


class Monitor:
    """公开版不绑定原机的 NVAPI 和卡号。保留等时冷却、停止标志和核心温度检查。"""

    def __init__(self, device):
        self.device = device
        self.start = time.monotonic()
        self.peaks = {'core': 0}
        self.uid = str(torch.cuda.get_device_properties(device).uuid).lower().removeprefix('gpu-')
        self.check()

    def check(self):
        check_stop()
        cmd = ['nvidia-smi', '--query-gpu=uuid,temperature.gpu', '--format=csv,noheader,nounits']
        rows = subprocess.check_output(cmd, text=True, timeout=8).splitlines()
        (temp,) = [
            int(t)
            for uuid, t in (row.split(',') for row in rows)
            if uuid.strip().lower().removeprefix('gpu-') == self.uid
        ]
        self.peaks['core'] = max(self.peaks['core'], temp)
        if not 0 < temp < 78:
            raise RuntimeError('核心温度触发保护，停止。')

    def cool(self, start):
        torch.cuda.synchronize(self.device)
        duration = time.monotonic() - start
        self.check()
        time.sleep(duration)
        self.check()


def inputs(device):
    manifest()
    d = load(device)
    d.update(test_x=d['tx'], test_y=d['ty'])
    return (
        d,
        dict(baseline_models=64, baseline_max_steps=5000, sgd_lr=0.01, sgd_momentum=0.9, adam_lr=0.003),
    )


def train(name, data, cfg, monitor):
    device = monitor.device
    n = cfg['baseline_models']
    init = p.init(n, 1.0, device, INIT)
    theta = torch.nn.Parameter(init.clone())
    opt = (
        torch.optim.SGD([theta], lr=cfg['sgd_lr'], momentum=cfg['sgd_momentum'])
        if name == 'sgd'
        else torch.optim.Adam([theta], lr=cfg['adam_lr'])
    )
    generator = torch.Generator(device=device).manual_seed(ORDER)
    per_epoch = len(data['x']) // 100
    saved = torch.empty((len(NODES), n, 2410), device=device)
    prev = torch.empty_like(init)
    steps = torch.full((len(NODES), n), -1, dtype=torch.int64, device=device)
    recorded = torch.full_like(steps, float('nan'), dtype=torch.float64)
    before = init.clone()
    start = block = time.monotonic()
    for step in range(cfg['baseline_max_steps'] + 1):
        if step % 10 == 0:
            ce, acc = p.scores(theta, data['x'], data['y'], 32)
            if not bool(torch.isfinite(ce).all()):
                raise RuntimeError('非有限损失')
            for j, bound in enumerate(NODES):
                new = (steps[j] < 0) & (ce <= bound)
                saved[j, new] = theta.detach()[new]
                recorded[j, new] = ce[new]
                steps[j, new] = step
                if j == 3:
                    prev[new] = before[new]
            before.copy_(theta.detach())
            monitor.cool(block)
            block = time.monotonic()
            if step % 300 == 0:
                print(
                    name, step, '已过线', int((steps[-1] >= 0).sum()), '平均CE', float(ce.mean()), flush=True
                )
            if bool(((ce <= 0.01) & (acc == 1.0)).all()):
                break
        if step == cfg['baseline_max_steps']:
            break
        if step % per_epoch == 0:
            order = torch.randperm(len(data['x']), generator=generator, device=device)
        pos = (step % per_epoch) * 100
        ii = order[pos : pos + 100]
        opt.zero_grad(set_to_none=True)
        p.losses(p.logits(theta, data['x'][ii]), data['y'][ii]).sum().backward()
        opt.step()
    assert bool((steps > 0).all()), '没有达到全部既定节点；不能丢掉慢种子'
    elapsed = time.monotonic() - start
    end = saved[-1]
    hit_ce, hit_acc = p.scores(end, data['x'], data['y'], 32)
    last_ce, _ = p.scores(prev, data['x'], data['y'], 32)
    assert bool((last_ce > 0.01).all() and (hit_ce <= 0.01).all())
    assert torch.allclose(hit_ce, recorded[-1], atol=3e-6, rtol=0)
    # 插值只用于小的口径敏感性检查，绝不拿它替换主终点。
    lo, hi = torch.zeros(n, 1, device=device), torch.ones(n, 1, device=device)
    block = time.monotonic()
    for r in range(18):
        mid = (lo + hi) / 2
        val, _ = p.scores(torch.lerp(prev, end, mid), data['x'], data['y'], 32)
        low = val[:, None] > 0.01
        lo, hi = torch.where(low, mid, lo), torch.where(low, hi, mid)
        if r % 3 == 2:
            monitor.cool(block)
            block = time.monotonic()
    interp = torch.lerp(prev, end, hi)
    interp_ce, _ = p.scores(interp, data['x'], data['y'], 32)
    assert (interp_ce - 0.01).abs().max().item() < 3e-6
    block = time.monotonic()
    metrics, pred = p.test_metrics(end, data)
    monitor.cool(block)
    result = dict(
        steps=step,
        all_64_first_hits=True,
        seconds_with_cooling=elapsed,
        mean_ce=hit_ce.mean().item(),
        mean_acc=float(np.mean(metrics['accuracy'])),
        mean_test_ce=float(np.mean(metrics['ce'])),
        mean_train_accuracy=hit_acc.mean().item(),
        max_interpolation_error=float((interp_ce - 0.01).abs().max()),
        ce01_steps=[int(v) for v in steps[-1].cpu().tolist()],
    )
    tensors = dict(
        init=init,
        endpoint=end,
        previous=prev,
        interpolated=interp,
        observed=recorded,
        all_nodes=saved,
        steps=steps,
        previous_ce=last_ce,
        interpolated_ce=interp_ce,
        alpha=hi,
    )
    temp = OUT / f'{name}.partial.npz'
    np.savez_compressed(
        temp,
        **{k: v.cpu().numpy() for k, v in tensors.items()},
        predictions=pred,
        test_ce=np.array(metrics['ce']),
        test_acc=np.array(metrics['accuracy']),
    )
    temp.replace(OUT / f'{name}.npz')
    print(name, '完成', step, result['mean_ce'], result['mean_acc'], '峰温', monitor.peaks, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    check_stop()
    dev = setup()
    monitor = Monitor(dev)
    data, cfg = inputs(dev)
    if args.check_only:
        return
    OUT.mkdir(exist_ok=True)
    if any((OUT / f'{k}.npz').exists() for k in ('sgd', 'adam')):
        raise FileExistsError('已有常规终点，不覆盖')
    lock = OUT / 'RUNNING.lock'
    with lock.open('x', encoding='utf8') as fh:
        fh.write(str(os.getpid()))
    try:
        result = dict(
            python=platform.python_version(),
            torch=str(torch.__version__),
            numpy=np.__version__,
            device=str(dev),
            model=torch.cuda.get_device_name(dev),
            seed=INIT,
            order_seed=ORDER,
            dtype='fp32; CE reduction fp64; TF32 off',
            nodes=NODES,
            package=manifest(),
            train_pixels=TRAIN_HASH,
        )
        for name in ('sgd', 'adam'):
            result[name] = train(name, data, cfg, monitor)
            result['max_temperatures'] = monitor.peaks
            result['peak_MiB'] = torch.cuda.max_memory_allocated(dev) / 2 ** 20
            result['seconds'] = time.monotonic() - monitor.start
            p.save_json(OUT / 'training.json', result)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
