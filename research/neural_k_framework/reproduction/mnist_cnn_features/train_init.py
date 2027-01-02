"""小 CNN 初始化干预。只改初始权重，额外新方向独立洗牌组另列。"""
from pathlib import Path
import argparse
import os
import time
import platform

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'runs'
import train_refs as ref
from train_refs import np, torch, p

F = torch.nn.functional
CASES = {
    'base': (1.0, 1.0, 1.0),
    'quarter': (0.25, 0.25, 0.25),
    'half': (0.5, 0.5, 0.5),
    'eighth': (0.125, 0.125, 0.125),
    'conv': (0.25, 0.25, 1.0),
    'head': (1.0, 1.0, 0.25),
    'large': (1.5, 1.5, 1.5),
}
NEW = ['base', 'quarter', 'eighth']
N = 64
TRAIN_INIT = 2027010211
TRAIN_BATCH = 2027010212


def independent_batch(w, x, y):
    # 模型索引 j 只看到第 j 套小批，分组卷积与原实现保持相同布局。
    n, b = y.shape
    u = x.squeeze(2).transpose(0, 1).contiguous()
    for ws, bs, shape in p.LAYERS[:2]:
        u = F.conv2d(
            u, w[:, ws].reshape(n * shape[0], *shape[1:]), w[:, bs].reshape(-1), stride=2, groups=n
        ).relu()
    z = (
        u.reshape(b, n, 200).transpose(0, 1).bmm(w[:, 400:2400].reshape(n, 10, 200).transpose(1, 2))
        + w[:, None, 2400:]
    )
    z = z.double()
    return (torch.logsumexp(z, dim=2) - z.gather(2, y[:, :, None]).squeeze(2)).mean(1)


def check_batch(q, d):
    a = q[:4].clone().requires_grad_(True)
    i = torch.arange(400, device=q.device).reshape(4, 100)
    i = (i * 71 + 13) % len(d['x'])
    l = independent_batch(a, d['x'][i], d['y'][i])
    v = torch.stack(
        [p.losses(p.logits(a[j : j + 1], d['x'][idx]), d['y'][idx])[0] for j, idx in enumerate(i)]
    )
    torch.testing.assert_close(l, v, atol=4e-6, rtol=1e-5)
    (x,) = torch.autograd.grad(l.sum(), a)
    (y,) = torch.autograd.grad(v.sum(), a)
    assert float((x - y).norm() / y.norm()) < 2e-4


def guard():
    for path in [ROOT / 'STOP', OUT / 'STOP', ROOT / 'results_trained' / 'STOP']:
        if path.exists():
            raise RuntimeError('用户暂停标志')


def run_case(name, method, fresh, d, cfg, watch):
    dev = watch.device
    init_seed = TRAIN_INIT if fresh else ref.INIT
    order_seed = TRAIN_BATCH if fresh else ref.ORDER
    base = p.init(N, 1.0, dev, init_seed)
    if not fresh:
        with np.load(ref.OUT / (method + '.npz'), allow_pickle=False) as old:
            np.testing.assert_array_equal(base.cpu().numpy(), old['init'])
    if fresh and name == 'base':
        check_batch(base, d)
    scales = CASES[name]
    initial = base.clone()
    for sl, v in zip(p.BLOCKS[:3], scales):
        initial[:, sl] *= v
    w = torch.nn.Parameter(initial.clone())
    opt = (
        torch.optim.SGD([w], lr=cfg['sgd_lr'], momentum=cfg['sgd_momentum'])
        if method == 'sgd'
        else torch.optim.Adam([w], lr=cfg['adam_lr'])
    )
    rng = torch.Generator(device=dev).manual_seed(order_seed)
    endpoint = initial.clone()
    prev = initial.clone()
    before = initial.clone()
    when = torch.full((N,), -1, device=dev, dtype=torch.long)
    n_batch = len(d['x']) // 100
    begin = block = time.monotonic()
    history = []
    for step in range(cfg['baseline_max_steps'] + 1):
        if step % 10 == 0:
            guard()
            ce, acc = p.scores(w, d['x'], d['y'], 32)
            if not bool(torch.isfinite(ce).all()):
                raise FloatingPointError(f'{name} {method} loss 非有限')
            new = (when < 0) & (ce <= 0.01)
            when[new] = step
            prev[new] = before[new]
            endpoint[new] = w.detach()[new]
            before.copy_(w.detach())
            if step == 0:
                ce0 = ce.clone()
            history.append([step, int((when >= 0).sum()), float(ce.mean()), float(ce.max())])
            if step % 1000 == 0 and step:
                print(name, method, '进度', history[-1], flush=True)
            watch.cool(block)
            block = time.monotonic()
            if bool((when >= 0).all()) or step == cfg['baseline_max_steps']:
                break
        if step % n_batch == 0:
            if fresh:
                # 64 份独立 GPU 随机排列，重新运行时用相同的生成器带。
                order = torch.stack(
                    [torch.randperm(len(d['x']), generator=rng, device=dev) for _ in range(N)]
                )
            else:
                order = torch.randperm(len(d['x']), generator=rng, device=dev)
        start = (step % n_batch) * 100
        ids = order[..., start : start + 100]
        opt.zero_grad(set_to_none=True)
        if fresh:
            loss = independent_batch(w, d['x'][ids], d['y'][ids])
        else:
            loss = p.losses(p.logits(w, d['x'][ids]), d['y'][ids])
        loss.sum().backward()
        opt.step()
    hit = when >= 0
    endpoint[~hit] = w.detach()[~hit]
    prev[~hit] = endpoint[~hit]
    score, acc = p.scores(endpoint, d['x'], d['y'], 32)
    left, _ = p.scores(prev, d['x'], d['y'], 32)
    assert (score[hit] <= 0.01).all() and (left[hit] > 0.01).all() and (score[~hit] > 0.01).all()
    if name == 'base' and not fresh:
        with np.load(ref.OUT / (method + '.npz'), allow_pickle=False) as old:
            np.testing.assert_array_equal(when.cpu().numpy(), old['steps'][-1])
            np.testing.assert_array_equal(endpoint.cpu().numpy(), old['endpoint'])
    lo, hi = torch.zeros((N, 1), device=dev), torch.ones((N, 1), device=dev)
    for j in range(18):
        mid = (lo + hi) / 2
        f, _ = p.scores(torch.lerp(prev, endpoint, mid), d['x'], d['y'], 32)
        below = f[:, None] > 0.01
        lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
        if j % 3 == 2:
            watch.cool(block)
            block = time.monotonic()
    inter = torch.lerp(prev, endpoint, hi)
    ice, _ = p.scores(inter, d['x'], d['y'], 32)
    stats, pred = p.test_metrics(endpoint, d)
    watch.cool(block)
    seconds = time.monotonic() - begin
    prefix = ('new' if fresh else 'orig') + '_' + name + '_' + method
    values = dict(
        init=initial,
        endpoint=endpoint,
        previous=prev,
        interpolated=inter,
        ce0=ce0,
        ce=score,
        previous_ce=left,
        ice=ice,
        step=when,
        train_acc=acc,
    )
    tmp = OUT / (prefix + '.partial.npz')
    np.savez_compressed(
        tmp,
        **{k: x.cpu().numpy() for k, x in values.items()},
        predictions=pred,
        scales=np.array(scales),
        init_seed=init_seed,
        order_seed=order_seed,
        history=np.array(history),
        test_acc=np.array(stats['accuracy']),
        test_ce=np.array(stats['ce']),
        seconds=seconds,
    )
    tmp.replace(OUT / (prefix + '.npz'))
    good = hit.cpu().numpy()
    print(
        prefix,
        '到达',
        good.sum(),
        '步数',
        step,
        '验证准确率',
        np.mean(np.array(stats['accuracy'])[good]) if good.any() else '-',
        '秒',
        round(seconds, 1),
        '核心峰温',
        watch.peaks['core'],
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('suite', choices=['main', 'rest', 'new'])
    parser.add_argument('--cases', nargs='+', choices=list(CASES))
    parser.add_argument('--methods', nargs='+', choices=['sgd', 'adam'], default=['sgd', 'adam'])
    args = parser.parse_args()
    guard()
    ref.check_stop()
    dev = ref.setup()
    watch = ref.Monitor(dev)
    data, cfg = ref.inputs(dev)
    assert cfg['baseline_models'] == N
    fresh = args.suite == 'new'
    plan = (
        args.cases
        or {
            'main': ['base', 'quarter'],
            'rest': ['half', 'eighth', 'conv', 'head', 'large'],
            'new': NEW,
        }[args.suite]
    )
    OUT.mkdir(exist_ok=True)
    lock = OUT / 'RUNNING.lock'
    with lock.open('x', encoding='utf8') as f:
        f.write(str(os.getpid()))
    try:
        meta = dict(
            gpu=torch.cuda.get_device_name(dev),
            device=str(dev),
            torch=str(torch.__version__),
            numpy=np.__version__,
            python=platform.python_version(),
            dtype='fp32, fp64 CE, TF32 off',
            config=cfg,
            stages=plan,
            init_seeds=[ref.INIT, TRAIN_INIT],
            order_seeds=[ref.ORDER, TRAIN_BATCH],
            package=ref.manifest(),
            train_hash=ref.TRAIN_HASH,
        )
        for name in plan:
            for method in args.methods:
                target = OUT / (('new' if fresh else 'orig') + '_' + name + '_' + method + '.npz')
                if target.exists():
                    print('保留已有文件', target.name, flush=True)
                    continue
                guard()
                run_case(name, method, fresh, data, cfg, watch)
                meta.update(
                    max_temps=watch.peaks, peak_MiB=torch.cuda.max_memory_allocated(dev) / 2 ** 20
                )
                p.save_json(OUT / f'{args.suite}_metadata.json', meta)
    finally:
        lock.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
