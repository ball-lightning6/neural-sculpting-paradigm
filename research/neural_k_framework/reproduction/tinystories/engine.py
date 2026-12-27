"""TinyStories 同数据的可变尺寸串行、粒子并行内核；不启动实验或载入权重。"""

import hashlib
import io
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


V, T, GROUPS, BATCH = 1408, 256, 64, 48
_TARGETS = 1_000_000
# 固定百万档资产身份，不由传入的目录自行声明可信散列。
from paths import HASHES as _HASHES


class _Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3*d, bias=False))
        self.proj = nn.Linear(d, d, bias=False)
        self.ffn = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4*d, bias=False),
                                 nn.GELU(), nn.Linear(4*d, d, bias=False))

    def forward(self, x):
        b, t, d = x.shape
        z = self.qkv(x).view(b, t, 3, self.heads, d // self.heads)
        q, k, v = z.permute(2, 0, 3, 1, 4).unbind(0)
        h = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(h.transpose(1, 2).reshape(b, t, d))
        return x + self.ffn(x)


class _BPE:
    """与 common.cell 一致，缺少 tokenizers 时按原合并表处理普通英文。"""

    def __init__(self, raw, prompts):
        spec = json.loads(raw)["model"]
        self.vocab = spec["vocab"]
        self.ranks = {tuple(m.split() if isinstance(m, str) else m): i
                      for i, m in enumerate(spec["merges"])}
        visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        alt = [i for i in range(256) if i not in visible]
        self.enc = {i: chr(i) for i in visible}
        self.enc.update({i: chr(256+k) for k, i in enumerate(alt)})
        lookup = {s: i for i, s in self.enc.items()}
        self.pieces = {n: bytes(lookup[s] for s in tok)
                       for tok, n in self.vocab.items() if n >= 3}
        try:
            from tokenizers import Tokenizer
        except ImportError:
            self.native = None
        else:
            self.native = Tokenizer.from_str(raw.decode("utf8"))
        if len(self.vocab) != V or any(self.encode(p["text"]) != p["ids"] for p in prompts):
            raise RuntimeError("词表或固定提示与本包不一致")

    def encode(self, text):
        if self.native is not None:
            return [1] + self.native.encode(text, add_special_tokens=False).ids
        parts = re.findall(r"'s|'t|'re|'ve|'m|'ll|'d| ?[^\W\d_]+| ?\d+| ?(?:[^\w\s]|_)+|\s+(?!\S)|\s+", text)
        if "".join(parts) != text:
            raise ValueError("无法分词，请使用普通英文开头。")
        ids = [1]
        for word in parts:
            a = [self.enc[b] for b in word.encode("utf8")]
            while len(a) > 1:
                rank, pair = min((self.ranks.get(p, math.inf), p) for p in zip(a, a[1:]))
                if rank == math.inf:
                    break
                out = []
                i = 0
                while i < len(a):
                    if i+1 < len(a) and (a[i], a[i+1]) == pair:
                        out.append(a[i] + a[i+1])
                        i += 2
                    else:
                        out.append(a[i])
                        i += 1
                a = out
            ids.extend(self.vocab[w] for w in a)
        return ids

    def decode(self, ids):
        return b"".join(self.pieces.get(i, b"") for i in ids).decode("utf8", errors="replace")


@torch.no_grad()
def generate(model, bpe, texts, seed, limit=128, temperature=.8, top_k=40):
    if not texts or not 1 <= limit <= T or temperature <= 0 or not 1 <= top_k <= V-2:
        raise ValueError("请检查提示列表、长度、温度与 top_k。")
    prompts = [bpe.encode(s) for s in texts]
    lengths = [len(p) for p in prompts]
    if max(lengths) + limit > T+1:
        raise ValueError("开头加生成长度超过上下文。")
    dev = model.emb.weight.device
    generator = torch.Generator(device=dev).manual_seed(int(seed))
    ids = torch.zeros((len(texts), max(lengths)+limit), dtype=torch.long, device=dev)
    for i, p in enumerate(prompts):
        ids[i, :len(p)] = torch.tensor(p, device=dev)
    pos = torch.tensor(lengths, device=dev)
    for k in range(limit):
        logits = model(ids[:, :max(lengths)+k], pos-1)
        logits[:, :2] = -torch.inf
        vals, idx = logits.topk(top_k)
        choice = torch.multinomial((vals/temperature).softmax(1), 1, generator=generator)
        ids.scatter_(1, pos[:, None], idx.gather(1, choice))
        pos += 1
    batch = []
    for i, row in enumerate(ids.tolist()):
        piece = row[lengths[i]:lengths[i]+limit]
        ended = 2 in piece
        if ended:
            piece = piece[:piece.index(2)]
        batch.append(dict(prompt=i, seed=seed, ended=ended, text=bpe.decode(piece), tokens=piece))
    return batch


def _chunks(archive, key, spec):
    seq, edges = archive[key], archive[key + "_offsets"]
    if (edges[0] != 0 or edges[-1] != len(seq) or len(seq) != spec["targets"]
            or len(edges) != spec["stories"] + 1 or hashlib.sha256(seq.tobytes()).hexdigest() != spec["sha256"]):
        raise RuntimeError(f"{key} 数据身份不一致")
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        doc = seq[lo:hi]
        if not len(doc) or doc[-1] != 2:
            raise RuntimeError(f"{key} 故事边界不正确")
        prev = np.r_[1, doc[:-1]]
        start = 0
        while start < len(doc):
            # 续块左侧 64 个目标只作上下文；BOS 只出现在一篇故事开头。
            left = max(0, start-64)
            end = min(left+T, len(doc))
            x, y = np.zeros((2, T), dtype=np.int64)
            x[:end-left] = prev[left:end]
            y[start-left:end-left] = doc[start:end]
            rows.append((x, y, end-left))
            start = end
    x, y, lengths = (np.stack(z) for z in zip(*rows))
    if not np.array_equal(y[y != 0], seq):
        raise RuntimeError(f"{key} 计分掩码未能逐一覆盖目标")
    return x, y, lengths


def _partition(lengths, groups):
    rng = np.random.default_rng(731)
    order = np.argsort(lengths, kind="stable")
    pieces = [[] for _ in range(groups)]
    for j in range(0, len(order), groups):
        for k, i in zip(rng.permutation(groups), order[j:j+groups]):
            pieces[k].append(i)
    return pieces


def _batches(rows, pieces, dev):
    x, y, lengths = rows
    blocks = []
    for ids in pieces:
        batches = []
        for j in range(0, len(ids), BATCH):
            ix = ids[j:j+BATCH]
            end = int((max(lengths[ix])+31)//32*32)
            batches.append(tuple(torch.from_numpy(a[ix, :end].copy()).to(dev) for a in (x, y)))
        blocks.append(batches)
    return blocks


def _bank(rows, pieces, dev):
    x, y, _ = rows
    windows = max(map(len, pieces))
    cap = max(np.count_nonzero(y[ids]) for ids in pieces)
    cap = (cap+31)//32*32
    inputs = np.zeros((GROUPS, windows, T), dtype=np.int64)
    pos = np.zeros((GROUPS, cap), dtype=np.int64)
    target = np.zeros_like(pos)
    for k, ids in enumerate(pieces):
        inputs[k, :len(ids)] = x[ids]
        flat = y[ids].reshape(-1)
        keep = np.flatnonzero(flat)
        pos[k, :len(keep)] = keep
        target[k, :len(keep)] = flat[keep]
    if np.count_nonzero(target) != _TARGETS:
        raise RuntimeError("训练目标总数有误")
    return tuple(torch.as_tensor(v, device=dev) for v in (inputs, pos, target))


class _RowLinear(torch.autograd.Function):
    """沿行分 32 块求各粒子的权重梯度，不横跨粒子相加。"""

    @staticmethod
    def forward(ctx, x, w):
        ctx.save_for_backward(x, w)
        return torch.bmm(x, w.transpose(1, 2))

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        dx = torch.bmm(dy, w)
        p, n, d = x.shape
        f = dy.size(2)
        tiles = 32
        rows = n // tiles
        left = dy.reshape(p*tiles, rows, f).transpose(1, 2)
        right = x.reshape(p*tiles, rows, d)
        dw = torch.bmm(left, right).view(p, tiles, f, d).sum(1)
        return dx, dw


def _linear(x, w):
    if x.size(0) > 1 and x.size(1) % 32 == 0 and torch.is_grad_enabled():
        return _RowLinear.apply(x, w)
    return torch.bmm(x, w.transpose(1, 2))


def _logits(weights, x, pos, depth, heads):
    p, b, t = x.shape
    emb = weights["emb.weight"]
    d = emb.size(2)
    h = emb.gather(1, x.reshape(p, -1, 1).expand(-1, -1, d))
    h = (h.view(p, b, t, d) + weights["pos.weight"][:, None, :t]).view(p, b*t, d)

    def linear(z, key):
        return _linear(z, weights[key + ".weight"])

    def norm(z, key):
        u = F.layer_norm(z, (d,), eps=1.e-5)
        return torch.addcmul(weights[key + ".bias"][:, None, :], u,
                             weights[key + ".weight"][:, None, :])

    for i in range(depth):
        k = f"layers.{i}."
        z = linear(norm(h, k+"qkv.0"), k+"qkv.1")
        q, key, v = z.view(p*b, t, 3, heads, d//heads).permute(2, 0, 3, 1, 4).unbind(0)
        a = F.scaled_dot_product_attention(q, key, v, is_causal=True)
        h = h + linear(a.transpose(1, 2).reshape(p, b*t, d), k+"proj")
        z = F.gelu(linear(norm(h, k+"ffn.0"), k+"ffn.1"))
        h = h + linear(z, k+"ffn.3")
    # 仅对有效行及对齐填充行做最终 LN 和词表投影；输出共享 emb 的梯度。
    h = h.gather(1, pos.unsqueeze(-1).expand(-1, -1, d))
    return _linear(norm(h, f"layers.{depth}"), emb)


class _LaneKernel:
    def __init__(self, e, p, parallel_logits):
        self.p = p
        self.shapes = [(n, tuple(a.shape)) for n, a in e.net.named_parameters()]
        self.sizes = e.sizes
        self.data = e.tiles
        self.dev = e.dev
        self.coef = GROUPS / e.n
        self.flat = torch.zeros(p, e.d, device=e.dev, dtype=torch.float32, requires_grad=True)
        self.which = torch.arange(p, device=e.dev, dtype=torch.long) % GROUPS
        self.parallel_logits = parallel_logits
        self.graph = self.results = None

    def compute(self, grad=True):
        with torch.set_grad_enabled(grad):
            x, pos, y = (a.index_select(0, self.which) for a in self.data)
            pieces = self.flat.split(self.sizes, dim=1)
            weights = {name: w.view(self.p, *shape) for (name, shape), w in zip(self.shapes, pieces)}
            logits = self.parallel_logits(weights, x, pos)
        with torch.no_grad():
            logp = F.log_softmax(logits, dim=-1)
            label = y.unsqueeze(-1)
            mask = label.ne(0)
            wanted = logp.gather(2, label).masked_fill_(~mask, 0.)
            loss = -wanted.sum((1, 2), dtype=torch.float64) * self.coef
            if not grad:
                return loss, None
            # 复用 logp 生成 CE 对 logits 的导数。填充行对梯度无贡献。
            grad_out = logp.exp_()
            grad_out.scatter_(2, label, grad_out.gather(2, label)-1.)
            grad_out.mul_(mask).mul_(self.coef)
        g = torch.autograd.grad(logits, self.flat, grad_outputs=grad_out)[0]
        return loss, g

    def capture(self):
        # 仅在显式要求图捕获时进入；调度、温控及随机抽样始终在图外。
        if self.dev.type != "cuda":
            raise ValueError("只有 CUDA 设备可启用图捕获；CPU 使用 use_graph=False")
        with torch.cuda.device(self.dev):
            cur = torch.cuda.current_stream()
            stream = torch.cuda.Stream()
            stream.wait_stream(cur)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.compute()
            cur.wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.results = self.compute()
            self.graph = graph

    def tile(self, ids, grad):
        self.which.copy_(ids)
        if grad and self.graph is not None:
            self.graph.replay()
            return self.results
        return self.compute(grad)


def make_api(width, depth, heads, root):
    """构造独立尺寸的接口；root 指向本次百万档 的 data 上一级目录。"""
    if any(type(k) is not int or k <= 0 for k in (width, depth, heads)) or width % heads:
        raise ValueError("宽度、层数、头数须为正整数，且宽度能被头数整除")
    data = Path(root).resolve() / "data"
    dim = width*(V+T) + depth*(12*width**2 + 4*width) + 2*width

    def asset(name):
        expected = _HASHES[name]
        raw = (data / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise RuntimeError(f"百万档数据校验失败：{name}")
        return raw

    meta = json.loads(asset("manifest.json"))
    if meta["train"]["targets"] != _TARGETS or meta["context"] != T:
        raise RuntimeError("训练目标数或窗口长度有误")
    meta["params"] = dim

    def chunks(archive, key):
        return _chunks(archive, key, meta[key])

    def parallel_logits(weights, x, pos):
        return _logits(weights, x, pos, depth, heads)

    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(V, width)
            self.pos = nn.Embedding(T, width)
            self.layers = nn.Sequential(*(_Block(width, heads) for _ in range(depth)),
                                        nn.LayerNorm(width))

        def forward(self, ids, pos=None):
            h = self.layers(self.emb(ids) + self.pos.weight[:ids.shape[1]])
            if pos is not None:
                h = h[torch.arange(len(ids), device=ids.device), pos]
            return F.linear(h, self.emb.weight)

    class Engine:
        _parallel = False

        def __init__(self, dev):
            self.dev = torch.device(dev)
            self.net = LM().to(device=self.dev, dtype=torch.float32).eval()
            self.params = list(self.net.parameters())
            self.sizes = [p.numel() for p in self.params]
            self.d = sum(self.sizes)
            if self.d != dim:
                raise RuntimeError("实际参数量与架构不符")
            mu, scale = [], []
            for name, par in self.net.named_parameters():
                # LN 增益不是常数。FFN 出投影仍为 .02，只有注意力出投影为 .01。
                mean = float(par.ndim == 1 and name.endswith("weight"))
                sigma = .01 if name.endswith("proj.weight") else .02
                mu.append(torch.full_like(par.flatten(), mean))
                scale.append(torch.full_like(par.flatten(), sigma))
            self.mu, self.scale = torch.cat(mu), torch.cat(scale)
            self.n = _TARGETS
            self.hold = {}
            with np.load(io.BytesIO(asset("stories.npz")), allow_pickle=False) as archive:
                train = chunks(archive, "train")
                pieces = _partition(train[2], GROUPS)
                self.train = _batches(train, pieces, self.dev)
                if self._parallel:
                    self.tiles = _bank(train, pieces, self.dev)
                for key in ("val", "test"):
                    rows = chunks(archive, key)
                    self.hold[key] = _batches(rows, _partition(rows[2], 1), self.dev)[0]
            self.bpe = _BPE(asset("tokenizer.json"), meta["prompts"])

        @torch.no_grad()
        def load(self, q):
            if q.shape != (self.d,):
                raise ValueError(f"串行白化向量应为 ({self.d},)")
            flat = (self.mu + q*self.scale).float()
            for par, w in zip(self.params, flat.split(self.sizes)):
                par.copy_(w.reshape_as(par))

        def eval(self, q, group=None, grad=True):
            self.load(q)
            if grad:
                self.net.zero_grad(set_to_none=True)
            coef = (1. if group is None else GROUPS) / self.n
            total = torch.zeros((), dtype=torch.float64, device=self.dev)
            with torch.set_grad_enabled(grad):
                for k in (range(GROUPS) if group is None else [group]):
                    for x, y in self.train[k]:
                        ce = F.cross_entropy(self.net(x).reshape(-1, V), y.flatten(),
                                             ignore_index=0, reduction="none")
                        loss = ce.sum(dtype=torch.float64) * coef
                        total += loss.detach()
                        if grad:
                            loss.backward()
            g = torch.cat([p.grad.flatten() for p in self.params])*self.scale if grad else None
            return total, g

        @torch.no_grad()
        def holdout(self, key):
            total = torch.zeros(2, dtype=torch.float64, device=self.dev)
            for x, y in self.hold[key]:
                out = self.net(x)
                ce = F.cross_entropy(out.reshape(-1, V), y.flatten(), ignore_index=0, reduction="none")
                total[0] += ce.sum(dtype=torch.float64)
                total[1] += ((out.argmax(-1) == y) & (y != 0)).sum()
            loss, acc = (total / meta[key]["targets"]).tolist()
            return dict(ce=loss, top1=acc, ppl=math.exp(loss))

    class ParallelEngine(Engine):
        _parallel = True

        def __init__(self, dev):
            super().__init__(dev)
            self.group_vec = torch.arange(GROUPS, device=self.dev)
            self.kernel = self.tuning = self.on_tile = None

        def enable(self, p, use_graph):
            if type(p) is not int or p <= 0:
                raise ValueError("并行粒子数须为正整数")
            self.kernel = None
            kernel = _LaneKernel(self, p, parallel_logits)
            if use_graph:
                kernel.flat.detach().copy_(self.mu.expand(p, -1))
                kernel.capture()
            self.kernel = kernel

        @torch.no_grad()
        def batch_eval(self, q, groups=None, grad=True):
            # 图回放可能复用输出缓冲，所以单组返回副本，全组在下次回放前累加。
            kernel = self.kernel
            if kernel is None:
                raise RuntimeError("请先调用 enable(p, use_graph)")
            if q.shape != (kernel.p, self.d):
                raise ValueError(f"并行白化向量应为 ({kernel.p}, {self.d})")
            kernel.flat.detach().copy_(self.mu + q*self.scale)
            if groups is not None:
                if groups.shape != (kernel.p,) or groups.dtype != torch.long:
                    raise ValueError("每个粒子需要一个 int64 组号")
                val, g = kernel.tile(groups, grad)
                if self.on_tile is not None:
                    self.on_tile()
                return val.clone(), g*self.scale if grad else None
            total = torch.zeros(kernel.p, dtype=torch.float64, device=self.dev)
            acc = torch.zeros_like(q, dtype=torch.float32) if grad else None
            for ids in self.group_vec[:, None].expand(-1, kernel.p).unbind():
                val, g = kernel.tile(ids, grad)
                total.add_(val)
                if grad:
                    acc.add_(g)
                if self.on_tile is not None:
                    self.on_tile()
            return total/GROUPS, acc.mul_(self.scale/GROUPS) if grad else None

    return dict(ParallelEngine=ParallelEngine, Engine=Engine, LM=LM, META=meta,
                GROUPS=GROUPS, D=dim, asset=asset, generate=generate, V=V, T=T,
                chunks=chunks, parallel_logits=parallel_logits)
