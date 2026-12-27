"""配对对照的 GPT 初始化、无跨篇切窗和整集计分。"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from paths import ROOT

D, T, L, V = 128, 256, 4, 1408
SEED, BS = 20261224, 10


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 3*D, bias=False))
        self.proj = nn.Linear(D, D, bias=False)
        self.ffn = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 4*D, bias=False),
                                 nn.GELU(), nn.Linear(4*D, D, bias=False))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b,t,3,2,64).permute(2,0,3,1,4).unbind(0)
        a = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x+self.proj(a.transpose(1,2).reshape(b,t,d))
        return x+self.ffn(x)


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(V, D)
        self.pos = nn.Embedding(T, D)
        self.layers = nn.Sequential(*(Block() for _ in range(L)), nn.LayerNorm(D))
        for mod in self.modules():
            if isinstance(mod,(nn.Linear,nn.Embedding)):
                nn.init.normal_(mod.weight,std=.02)
        for layer in self.layers[:-1]:
            for mod in (layer.proj,layer.ffn[-1]):
                nn.init.normal_(mod.weight,std=.02/math.sqrt(2*L))

    def forward(self, ids, positions=None):
        h = self.layers(self.emb(ids)+self.pos.weight[:ids.shape[1]])
        if positions is not None:
            h = h[torch.arange(len(ids),device=ids.device),positions]
        return F.linear(h,self.emb.weight)


def chunks(archive, key, device):
    stream, off = archive[key], archive[key+'_offsets']
    parts = []
    for lo,hi in zip(off[:-1],off[1:]):
        doc = stream[lo:hi]
        # 首块最多 256 个目标，之后保留 64 个位置作上下文，不重复计费。
        prev = np.r_[1,doc[:-1]]
        i = 0
        while i<len(doc):
            j = max(i-64,0)
            last = min(len(doc),j+T)
            x,y = np.zeros(T,dtype=np.int64),np.zeros(T,dtype=np.int64)
            x[:last-j] = prev[j:last]
            y[i-j:last-j] = doc[i:last]
            parts.append((x,y))
            i = last
    xx,yy = (np.stack(q) for q in zip(*parts))
    assert np.array_equal(yy[yy!=0],stream)
    return torch.from_numpy(xx).to(device),torch.from_numpy(yy).to(device),len(stream)


def watch(guard,force=False):
    if (ROOT/'STOP').exists():
        raise RuntimeError('收到 STOP')
    guard.poll(force)


@torch.no_grad()
def evaluate(model,data,guard):
    xs,ys,n = data
    total = torch.zeros(2,dtype=torch.float64,device=xs.device)
    for x,y in zip(xs.split(32),ys.split(32)):
        z = model(x)
        ll = F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=0,reduction='none')
        total[0] += ll.sum(dtype=torch.float64)
        total[1] += ((z.argmax(2)==y)&(y!=0)).sum()
        watch(guard)
    ce,acc = (total/n).tolist()
    return dict(ce=ce,ppl=math.exp(ce),top1=acc)
