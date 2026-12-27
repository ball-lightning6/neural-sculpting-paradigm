"""双参照网络。每个输入信号只参与寻址、相减、绝对值、求和和 log1p。"""
import random

import torch as t
from torch import nn


class PairBank(nn.Module):
    """sites 为 [位置, 单元, 端口]。不同位置共用同一组参照，每个端口有独立偏移。"""
    def __init__(self, sites, doubles=2):
        super().__init__()
        slots = t.tensor(sites, dtype=t.long)
        self.register_buffer("sites", slots)
        self.doubles = doubles
        self.refs = nn.Parameter(t.empty(slots.shape[1], 2, slots.shape[2]))
        nn.init.uniform_(self.refs, -.5, .5)

    def forward(self, x):
        v = x.flatten(1).index_select(1, self.sites.flatten()).view(len(x), *self.sites.shape)
        dist = (v.unsqueeze(-2) - self.refs).abs().sum(-1)
        a, b = dist.log1p().unbind(-1)
        out = b - a
        # 固定的数值范围调整，无可学习增益。
        for _ in range(self.doubles):
            out = out + out
        return out


def tiles(size, channels, side, step, units, ports, rng):
    """同一抽线图在各个二维位置平移。索引只由几何关系和随机种子决定。"""
    offsets = []
    for _ in range(units):
        inputs = rng.sample(range(side*side*channels), ports)
        offsets.append([(k//(side*channels))*size*channels + k%(side*channels) for k in inputs])
    starts = [(i*size+j)*channels for i in range(0,size-side+1,step)
              for j in range(0,size-side+1,step)]
    return [[[pos+d for d in ds] for ds in offsets] for pos in starts]


class Digits(nn.Module):
    """28x28 -> 13x13x16 -> 6x6x32 -> 3x3x48 -> 每类 16 张票。"""
    def __init__(self, seed):
        super().__init__()
        rng = random.Random(seed)
        self.banks = nn.ModuleList([
            PairBank(tiles(28,1,4,2,16,16,rng)),
            PairBank(tiles(13,16,3,2,32,24,rng)),
            PairBank(tiles(6,32,2,2,48,32,rng)),
            PairBank(tiles(3,48,3,1,160,48,rng))
        ])

    def encode(self, x):
        for bank in self.banks[:-1]:
            x = bank(x)
        return x

    def votes(self, h):
        return self.banks[-1](h).reshape(len(h),10,16)

    def forward(self, x):
        return self.votes(self.encode(x)).sum(-1)


class Ring(nn.Module):
    """两次取相邻三个位置，再逐点投票。训练没有中间标签。"""
    def __init__(self, size, xor=False):
        super().__init__()
        if xor:
            first = [[[0, 1]]*8]
            second = [[list(range(8))]*12]
            size = 1
        else:
            first = [[[(i+offset)%size for offset in (-1,0,1)]]*8 for i in range(size)]
            second = [[[((i+offset)%size)*8+c for offset in (-1,0,1) for c in range(8)]]*12
                      for i in range(size)]
        last = [[list(range(i*12,(i+1)*12))]*8 for i in range(size)]
        self.banks = nn.ModuleList([PairBank(first,1),PairBank(second),PairBank(last,1)])

    def forward(self, x):
        for bank in self.banks:
            x = bank(x)
        return x.sum(-1)

    def on_size(self, size):
        dst = Ring(size).to(self.banks[0].refs.device)
        with t.no_grad():
            for old,new in zip(self.banks,dst.banks):
                new.refs.copy_(old.refs)
        return dst
