"""交叉设计：每个高斯家族配 8 个小批次序列，成对改变共享程度。"""
from train_init import ROOT, ref, torch, np, p, guard, independent_batch, check_batch
import platform, time, os

OUT = ROOT / 'reuse'
R = 16
J = 8
ANCHOR = 2027010231
JITTER = 2027010232
ORDER = 2027010233
PLAN = {'full': 1.0, 'none': 0.0, 'r90': 0.90, 'r50': 0.5}


def batches(generator, device):
    return torch.stack([torch.randperm(2000, generator=generator, device=device) for _ in range(J)])


def fit(method, key, init, d, cfg, watch):
    device = watch.device
    w = torch.nn.Parameter(init.clone())
    opt = (
        torch.optim.SGD([w], lr=cfg['sgd_lr'], momentum=cfg['sgd_momentum'])
        if method == 'sgd'
        else torch.optim.Adam([w], lr=cfg['adam_lr'])
    )
    gen = torch.Generator(device=device).manual_seed(ORDER)
    stop = torch.full((R * J,), -1, dtype=torch.int64, device=device)
    endpoint = torch.empty_like(init)
    previous = init.clone()
    below = init.clone()
    start = last = time.monotonic()
    progress = []
    for step in range(cfg['baseline_max_steps'] + 1):
        if step % 10 == 0:
            guard()
            if (OUT / 'STOP').exists():
                raise RuntimeError('用户请求停止')
            ce, acc = p.scores(w, d['x'], d['y'], 32)
            if step == 0:
                ce0 = ce.clone()
            if not bool(torch.isfinite(ce).all()):
                raise ArithmeticError('训练出现非有限值')
            ok = (ce <= 0.01) & (stop < 0)
            endpoint[ok] = w.detach()[ok]
            below[ok] = previous[ok]
            stop[ok] = step
            previous.copy_(w.detach())
            progress.append([step, int((stop >= 0).sum()), float(ce.mean())])
            watch.cool(last)
            last = time.monotonic()
            if bool((stop >= 0).all()) or step == cfg['baseline_max_steps']:
                break
        if step % 20 == 0:
            order = batches(gen, device)
            if step == 0:
                sample_order = order.clone()
                assert torch.unique(order, dim=0).shape[0] == J
                assert (order.sort(1).values == torch.arange(2000, device=device)).all()
        i = 100 * (step % 20)
        ix = order[:, i : i + 100].repeat(R, 1)
        opt.zero_grad(set_to_none=True)
        independent_batch(w, d['x'][ix], d['y'][ix]).sum().backward()
        opt.step()
    keep = stop >= 0
    endpoint[~keep] = w.detach()[~keep]
    below[~keep] = endpoint[~keep]
    ce, acc = p.scores(endpoint, d['x'], d['y'], 32)
    low, _ = p.scores(below, d['x'], d['y'], 32)
    assert (low[keep] > 0.01).all() and (ce[keep] <= 0.01).all() and (ce[~keep] > 0.01).all()
    left, right = torch.zeros((R * J, 1), device=device), torch.ones((R * J, 1), device=device)
    for i in range(18):
        u = (left + right) / 2
        f, _ = p.scores(torch.lerp(below, endpoint, u), d['x'], d['y'], 32)
        left, right = torch.where(f[:, None] > 0.01, u, left), torch.where(f[:, None] > 0.01, right, u)
        if i % 3 == 2:
            watch.cool(last)
            last = time.monotonic()
    interp = torch.lerp(below, endpoint, right)
    ice, _ = p.scores(interp, d['x'], d['y'], 32)
    stats, pred = p.test_metrics(endpoint, d)
    watch.cool(last)
    t = time.monotonic() - start
    fp = OUT / f'{key}_{method}.partial.npz'
    tensors = dict(
        init=init,
        endpoint=endpoint,
        previous=below,
        ce=ce,
        step=stop,
        train_acc=acc,
        ce0=ce0,
        interpolated=interp,
        ice=ice,
        order0=sample_order,
    )
    np.savez_compressed(
        fp,
        **{k: v.cpu().numpy() for k, v in tensors.items()},
        family=np.repeat(np.arange(R), J),
        order=np.tile(np.arange(J), R),
        rho=PLAN[key],
        test_acc=stats['accuracy'],
        test_ce=stats['ce'],
        predictions=pred,
        seconds=t,
        history=progress,
    )
    fp.replace(OUT / f'{key}_{method}.npz')
    print(
        key,
        method,
        int(keep.sum()),
        'steps',
        step,
        'test',
        round(float(np.mean(stats['accuracy'])), 6),
        'seconds',
        round(t, 2),
        watch.peaks,
        flush=True,
    )


def main():
    guard()
    ref.check_stop()
    dev = ref.setup()
    watch = ref.Monitor(dev)
    data, cfg = ref.inputs(dev)
    OUT.mkdir(exist_ok=True)
    meta = dict(
        orders=J,
        families=R,
        anchor=ANCHOR,
        noise=JITTER,
        order=ORDER,
        plan=PLAN,
        gpu=torch.cuda.get_device_name(dev),
        torch=str(torch.__version__),
        device=str(dev),
        numpy=np.__version__,
        python=platform.python_version(),
        package=ref.manifest(),
        config=cfg,
        dtype='fp32, fp64 CE, TF32 off',
    )
    anchors = p.init(R, 1.0, dev, ANCHOR).repeat_interleave(J, 0)
    noise = p.init(R * J, 1.0, dev, JITTER)
    check_batch(noise, data)
    (ROOT / 'runs').mkdir(exist_ok=True)
    lock = ROOT / 'runs' / 'RUNNING.lock'
    with lock.open('x', encoding='utf8') as f:
        f.write(str(os.getpid()))
    try:
        for k, rho in PLAN.items():
            init = rho ** 0.5 * anchors + (1 - rho) ** 0.5 * noise
            for method in ('sgd', 'adam'):
                if (OUT / f'{k}_{method}.npz').exists():
                    continue
                guard()
                fit(method, k, init, data, cfg, watch)
                meta.update(
                    max_temps=watch.peaks, peak_MiB=torch.cuda.max_memory_allocated(dev) / 2 ** 20
                )
                p.save_json(OUT / 'metadata.json', meta)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
