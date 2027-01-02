"""原版 2410 参数 CNN，白化坐标；全批计算与逐网络核对入口。"""
from pathlib import Path
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from prepare import digest, TRAIN_HASH, LABEL_HASH

ROOT = Path(__file__).resolve().parent
D=2410


def configure():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


def load(device, path=ROOT/'mnist.npz'):
    with np.load(path,allow_pickle=False) as data:
        assert digest(data['x'].tobytes())==TRAIN_HASH and digest(data['y'].tobytes())==LABEL_HASH
        def norm(a):
            return ((torch.tensor(a,device=device,dtype=torch.float32)[:,None]/255.-float(data['mean']))/
                    float(data['std']))
        return dict(x=norm(data['x']),y=torch.tensor(data['y'],device=device,dtype=torch.long),
                    tx=norm(data['tx']),ty=torch.tensor(data['ty'],device=device,dtype=torch.long),
                    panel=torch.tensor(data['panel'],device=device,dtype=torch.long))


def sigma(device):
    parts=[(100,2,25),(4,1,25),(288,2,36),(8,1,36),(2000,1,200),(10,1,200)]
    return torch.cat([torch.full((n,),math.sqrt(c/fan),dtype=torch.float64,device=device)
                      for n,c,fan in parts])


def losses(z,y):
    z=z.double()
    return (torch.logsumexp(z,dim=-1)-z.gather(-1,y[None,:,None].expand(len(z),-1,1)).squeeze(-1)).mean(-1)


def raw_forward(t,x):
    """原始序列，保留第一个 12×12 的完整通道，输入为一份实际权重。"""
    h=F.conv2d(x,t[:100].reshape(4,1,5,5),t[100:104],stride=2).relu()
    h=F.conv2d(h,t[104:392].reshape(8,4,3,3),t[392:400],stride=2).relu()
    return F.linear(h.flatten(1),t[400:2400].reshape(10,200),t[2400:])


def patches(x):
    # 第二层只取 0..10 的行列；不参与输出的第一层最后一行一列无需进入采样核。
    return F.unfold(x[:,:,:25,:25],5,stride=2).transpose(1,2).reshape(-1,25).contiguous()


def grouped(t,px):
    p=len(t)
    h=torch.addmm(t[:,100:104].reshape(-1),px,t[:,:100].reshape(4*p,25).T).relu_()
    h=h.reshape(-1,11,11,4*p).permute(0,3,1,2)
    h=F.conv2d(h,t[:,104:392].reshape(8*p,4,3,3),t[:,392:400].reshape(-1),stride=2,groups=p).relu_()
    h=h.reshape(-1,p,200).transpose(0,1)
    z=h.bmm(t[:,400:2400].reshape(p,10,200).transpose(1,2))+t[:,None,2400:]
    return z,h


class Force:
    def __init__(self,data,lanes,graph=False):
        self.data=data
        self.device=data['x'].device
        self.scale=sigma(self.device)
        self.px=patches(data['x'])
        self.lanes=lanes
        self.graph=None
        self.mode='eager'
        if graph:
            if self.device.type!='cuda':raise ValueError('计算图只用于 CUDA')
            self.capture()

    def once(self,q):
        with torch.enable_grad():
            q=q.detach().requires_grad_(True)
            z,_=grouped((q*self.scale).float(),self.px)
            ce=losses(z,self.data['y'])
            grad,=torch.autograd.grad(ce.sum(),q)
        return ce.detach(),grad.detach()

    def capture(self):
        # 图中没有 RNG、条件分支、参数更新或数据子集。每次返回都断开静态缓冲区别名。
        self.buf=torch.zeros((self.lanes,D),dtype=torch.float64,device=self.device)
        other=torch.cuda.Stream(device=self.device)
        other.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(other):
            for _ in range(3):self.once(self.buf)
        torch.cuda.current_stream(self.device).wait_stream(other)
        self.graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph,stream=other):
            self.output=self.once(self.buf)
        self.mode='cuda_graph'

    def __call__(self,q):
        if len(q)%self.lanes:raise ValueError('粒子数必须是并行度的倍数')
        if self.graph is None:
            rows=[self.once(w) for w in q.split(self.lanes)]
            return tuple(torch.cat(part) for part in zip(*rows))
        ce=q.new_empty(len(q))
        grad=torch.empty_like(q)
        for i,w in enumerate(q.split(self.lanes)):
            sl=slice(i*self.lanes,(i+1)*self.lanes)
            self.buf.copy_(w)
            self.graph.replay()
            ce[sl].copy_(self.output[0])
            grad[sl].copy_(self.output[1])
        return ce,grad

    def ce(self,q):
        return torch.cat([losses(grouped((w*self.scale).float(),self.px)[0],self.data['y'])
                          for w in q.split(self.lanes)])

    def test(self):
        gen=torch.Generator(device=self.device).manual_seed(902174)
        q=torch.randn(self.lanes,D,dtype=torch.float64,device=self.device,generator=gen)
        loss,g=self(q)
        # 不能把因图捕获/通道排布导致的梯度错误悄悄带入 MH。
        v=q[0].detach().requires_grad_()
        z=raw_forward((v*self.scale).float(),self.data['x'])
        ll=F.cross_entropy(z.double(),self.data['y'])
        grad,=torch.autograd.grad(ll,v)
        a=float((ll.detach()-loss[0]).abs())
        b=float((grad-g[0]).norm()/grad.norm().clamp_min(1e-16))
        err=float((self.ce(q)-loss).abs().max())
        if not np.isfinite([a,b,err]).all() or a>3e-5 or b>.003 or err>3e-5:
            raise ArithmeticError(f'完整批量交叉核验失败 ce={a}, relative_grad={b}, fwd={err}')
        return dict(mode=self.mode,lanes=self.lanes,ce_error=a,relative_gradient=b,forward_error=err)

    def speed(self):
        q=torch.randn((self.lanes,D),device=self.device,dtype=torch.float64,
                      generator=torch.Generator(device=self.device).manual_seed(173717))
        def sync():
            if q.is_cuda:torch.cuda.synchronize(self.device)
        self(q)
        sync()
        clocks=[]
        for _ in range(3):
            start=time.perf_counter()
            for _ in range(4):self(q)
            sync()
            clocks.append((time.perf_counter()-start)/4)
        return round(1000*float(np.median(clocks))/self.lanes,5)
