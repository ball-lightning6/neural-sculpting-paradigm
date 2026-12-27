"""复用历史 MLP、批次、评分与 CUDA Graph；CPU 显式使用逐步更新。"""
import time
from types import SimpleNamespace

import numpy as np
import torch as t
from torch.nn import functional as F

from torch import nn
import order_tasks as o

B = o.BATCH
CALIBRATE = {
    "r30": [512, 768, 1024, 1536, 4096],
    "r110": [384, 512, 640, 1024, 1536, 4096],
    "lights": [1024, 3072, 6144],
    "add": [1024, 2048, 4096, 8192, 32768, 98304],
    "rain": [16384, 65536, 262144],
}


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        layers = []
        layers.append(nn.Linear(config.INPUT_BITS, config.HIDDEN_SIZE))
        layers.append(nn.GELU())
        layers.append(nn.LayerNorm(config.HIDDEN_SIZE))
        layers.append(nn.Dropout(config.DROPOUT_RATE))
        for _ in range(config.NUM_HIDDEN_LAYERS):
            layers.append(nn.Linear(config.HIDDEN_SIZE, config.HIDDEN_SIZE))
            layers.append(nn.GELU())
            layers.append(nn.LayerNorm(config.HIDDEN_SIZE))
            layers.append(nn.Dropout(config.DROPOUT_RATE))
        layers.append(nn.Linear(config.HIDDEN_SIZE, config.OUTPUT_BITS))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def make_model(task, seed, dev):
    t.random.default_generator.manual_seed(seed)
    d, out = o.dimensions(task)
    cfg = SimpleNamespace(INPUT_BITS=d, OUTPUT_BITS=out, HIDDEN_SIZE=256,
                          NUM_HIDDEN_LAYERS=2, DROPOUT_RATE=0.)
    return MLP(cfg).to(dev)


def vec(net):
    return t.nn.utils.parameters_to_vector(net.parameters()).detach()


def optim(net, graph):
    return t.optim.AdamW(net.parameters(), lr=.001, weight_decay=0., fused=True, capturable=graph)


def update(net, opt, x, y):
    opt.zero_grad(set_to_none=True)
    loss = F.binary_cross_entropy_with_logits(net(x), y)
    loss.backward()
    opt.step()


class Eager:
    check_error = None

    def reset(self, net):
        # 训练时直接使用刚在 CPU 初始化的独立模型，指纹在首次更新前采集。
        self.net = net
        self.opt = optim(net, False)

    def step(self, x, y, idx):
        update(self.net, self.opt, x.index_select(0, idx), y.index_select(0, idx))


def sync(guard):
    if guard.dev.type == "cuda":
        t.cuda.synchronize()
    guard.poll()


class Graph:
    def __init__(self, task, guard):
        self.dev = guard.dev
        self.net = make_model(task, 1, self.dev)
        self.opt = optim(self.net, True)
        a, b = o.dimensions(task)
        self.x = t.zeros((B, a), device=self.dev)
        self.y = t.zeros((B, b), device=self.dev)
        s = t.cuda.Stream()
        s.wait_stream(t.cuda.current_stream())
        with t.cuda.stream(s):
            for _ in range(4):
                update(self.net, self.opt, self.x, self.y)
        t.cuda.current_stream().wait_stream(s)
        self.graph = t.cuda.CUDAGraph()
        with t.cuda.graph(self.graph, stream=s):
            update(self.net, self.opt, self.x, self.y)
        sync(guard)
        self.check(task, guard)

    @t.no_grad()
    def reset(self, net):
        self.net.load_state_dict(net.state_dict())
        for state in self.opt.state.values():
            for z in state.values():
                z.zero_()
        assert t.equal(vec(net), vec(self.net))

    def check(self, task, guard):
        ref = make_model(task, 334, self.dev)
        self.reset(ref)
        opt = optim(ref, False)
        for _ in range(8):
            self.x.random_(0, 2)
            self.y.random_(0, 2)
            update(ref, opt, self.x, self.y)
            self.graph.replay()
        err = float((vec(ref)-vec(self.net)).abs().max())
        assert err < 1.e-6, err
        sync(guard)
        self.check_error = err
        print("执行核验", task, "8 步后最大权重差", err, flush=True)

    def step(self, x, y, idx):
        t.index_select(x, 0, idx, out=self.x)
        t.index_select(y, 0, idx, out=self.y)
        self.graph.replay()


def schedule(n, seed, steps):
    rng = np.random.default_rng(20000 + seed)
    # 连续拼接整轮置换，最后不足一批的样本不被丢弃。
    seq = np.empty(steps * B, dtype=np.int64)
    for start in range(0, len(seq), n):
        dst = seq[start:start+n]
        dst[:] = rng.permutation(n)[:dst.size]
    return seq.reshape(steps, B)


@t.no_grad()
def scores(net, x, y, guard, base, pick=None):
    hits, losses = [], []
    for a, b in zip(x.split(8192), y.split(8192)):
        z = net(a)
        if not t.isfinite(z).all():
            raise ArithmeticError("出现非有限输出")
        hits.append((z >= 0) == b.bool())
        losses.append(F.binary_cross_entropy_with_logits(z, b, reduction="none").mean(1))
        guard.poll()
    ok = t.cat(hits)
    loss = t.cat(losses)
    trivial = y.bool() == base

    def aggregate(hit, bce, guess):
        return dict(count=len(hit), exact=float(hit.all(1).float().mean()),
                    bit=float(hit.float().mean()), bce=float(bce.double().mean()),
                    majority=float(guess.float().mean()),
                    bybit=hit.float().mean(0).cpu().tolist())

    r = aggregate(ok, loss, trivial)
    if pick is not None:
        r["novel"] = aggregate(ok[pick], loss[pick], trivial[pick])
    return r


def experiment(task, variant, k, seed, n, steps, graph, guard, data, calibration):
    ids, inputs, pos, values, novel, common = data
    tic = time.perf_counter()
    xx = [inputs[0][:n], inputs[1]]
    if not calibration:
        xx.append(inputs[2])
    yy = [o.labels(z, variant, pos, values, k) for z in xx]
    def tensor(z):
        return t.as_tensor(z, dtype=t.float32, device=guard.dev)
    xs = list(map(tensor, xx))
    ys = list(map(tensor, yy))
    base = ys[0].mean(0) >= .5
    init = make_model(task, seed, guard.dev)
    graph.reset(init)
    perm = schedule(n, seed, steps)
    batches = t.as_tensor(perm, device=guard.dev)
    r = dict(**common, task=task, variant=variant, k=k, n=n, steps=steps,
             init_hash=o.digest(vec(init).cpu().numpy()), batch_hash=o.digest(perm),
             train_hash=o.digest(ids[0][:n]), label_hash=[o.digest(z) for z in yy],
             graph_error=graph.check_error, curve=[], params=vec(init).numel())
    guard.poll()
    points = {64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, steps}
    points.update(range(4096, steps, 1024))
    for i in range(1, steps+1):
        graph.step(xs[0], ys[0], batches[i-1])
        if i % 64 == 0:
            sync(guard)
        if i in points:
            # 曲线上的训练子集只作诊断，末步另报完整训练集。
            fit = scores(graph.net, xs[0][:4096], ys[0][:4096], guard, base)
            valid = scores(graph.net, xs[1], ys[1], guard, base)
            r["curve"].append(dict(step=i, train_probe=fit, valid=valid))
    r["train"] = scores(graph.net, xs[0], ys[0], guard, base)
    if not calibration:
        pick = t.as_tensor(novel, device=guard.dev)
        r["test"] = scores(graph.net, xs[2], ys[2], guard, base, pick)
    sync(guard)
    r.update(health=guard.info(), seconds=time.perf_counter()-tic)
    return r
