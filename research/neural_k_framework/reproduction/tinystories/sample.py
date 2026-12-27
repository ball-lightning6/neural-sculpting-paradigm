"""V9 百万档与 V10 软桥分叉；仅显式 --run 才申请 GPU。"""
import argparse
import contextlib
import copy
import gc
import hashlib
import json
import math
import os
import pickle
import platform
import shutil
import signal
import statistics
import subprocess
import time
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import torch
import torch as t
from torch.nn import functional as F

from engine import make_api, GROUPS, _TARGETS, _HASHES
from paths import ROOT

SOURCE_TAG = TAG = "fresh01"
V9_SOURCE = OUT = ROOT / ("run_" + TAG)
FORK_STAGE = 1109
GOAL_CE = 3.00
POLICY = "base"
PILOT_SECONDS = 210
FAST_FORCE = "half_tri_8"
LIVE = None
API = LEGACY = None
PILOT_SEED=397741
PROD_SEED=904783
RESUME = False
SEED = 2026122417
N = 16                       # 统计粒子，独立于显存并行度
LANES = 8                    # 正式分叉两端固定为 8
USE_GRAPH = True
RHO = 0.90
TARGET = 3.35
MARKS = (7.0,6.5,6.0,5.5,5.0,4.6,4.2,4.0,3.8,3.6,3.35)
MAX_HOURS = None             # 可设累计采样小时数，仅保存暂停，不关闭机器
SAVE_SECONDS = 120
PREVIEW_SECONDS = 600
LOG_SECONDS = 25
MAX_CORE_C = 78
MAX_BETA = 2.e6
MAX_HOLDS = 64
CESS = .80
RESAMPLE = .75
REFRESH = 16
PROBE = False

CORE_ID='53fd70d0d55e5059b72a801299ed7a22f78bf01fc67c6099ba8c2a5acd754ffb'
VERSION_HASH='89d53bfe4188919c63d7777106644f1602943de641327ef450f78383a81fe18c'

# V9 与 V10 的共有内核，保留原整轮重采样、动量和接受判定。
def normalize(lw):
    # 在小数值上归一化，不以两个百亿级数相减来恢复 log 权重。
    offset=lw.max()
    rel=lw-offset
    norm=torch.logsumexp(rel,0)
    return rel-norm,offset+norm

def ess(logw):
    w=torch.softmax(logw,dim=0)
    return float(1./w.square().sum())

def advance(logw,energy,beta,cap):
    base=energy.min()
    shifted=energy-base
    if beta>=cap or float(shifted.max())<=1e-13:
        return beta,logw.clone(),0.
    lo,hi=0.,min(cap-beta,64.+.20*beta)
    for _ in range(44):
        mid=(lo+hi)*.5
        d=-mid*shifted
        frac=float(torch.exp(2*torch.logsumexp(logw+d,0)-torch.logsumexp(logw+2*d,0)))
        if frac<CESS:
            hi=mid
        else:
            lo=mid
    inc=min(cap,beta+lo)
    if cap-inc<=max(1.e-12,1.e-12*cap):
        inc=cap
    db=inc-beta
    if not db>0:
        raise RuntimeError('β 分辨率耗尽，请检查覆盖度。')
    w,z=normalize(logw-db*shifted)
    return inc,w,float(z-db*base)

def systematic(weights,u):
    cdf = weights.cumsum(0)
    cdf[-1] = 1.
    return torch.searchsorted(cdf,(torch.arange(len(cdf),dtype=torch.float64)+u)/len(cdf),right=True).clamp_max(len(cdf)-1)

def checked(loss,g=None):
    if not math.isfinite(float(loss)) or (g is not None and not bool(torch.isfinite(g).all())):
        raise FloatingPointError('完整训练 CE 或梯度非有限；保留上个有效状态。')

def new_level(s,rng):
    # exp(-β·max(L-ε,0)) 在硬事件内为常数。最终条件化只需指示函数。
    if PROBE:
        s.update(pos=0,stage=s['stage']+1,phase='soft')
        return
    w = s['logw']
    beta=s['beta']
    inside = s['loss']<=TARGET
    mass = float(w.exp()[inside].sum())
    hard = mass>=.5 and int(inside.sum())>=max(2,N//4)
    if hard:
        w,z = normalize(w.masked_fill(~inside,-math.inf))
        z = float(z)
    else:
        beta,w,z = advance(w,(s['loss']-TARGET).clamp_min(0),s['beta'],MAX_BETA)
    pre = ess(w)
    if not math.isfinite(z) or not 1.-1e-6<=pre<=N+1e-6:
        raise FloatingPointError('增量权重异常')
    if not hard:
        s['holds']=s['holds']+1 if beta==s['beta'] else 0
        s['beta']=beta
        s['length']=1 if beta<2.e4 else 4 if beta<2.e5 else 8 if beta<1.e6 else 16
        limit=(16. if beta<2.e4 else 7. if beta<2.e5 else 4.)/math.sqrt(max(1.,beta))
        s['tau']=min(limit,s['tau'])
    s['logZ'] += z
    s['ess_before'] = pre
    if hard or pre < RESAMPLE*N:
        ix = systematic(w.exp(),float(torch.rand((),generator=rng,dtype=torch.float64)))
        for key in ('q','g','loss','root'):
            s[key] = s[key].index_select(0,ix)
        w = torch.full_like(w,-math.log(N))
        s['resamples'] += 1
    s.update(logw=w,pos=0,stage=s['stage']+1,phase='hard' if hard else 'soft')
    if hard:
        assert bool((s['loss']<=TARGET).all())
        norm = float(s['g'].norm(dim=1).median())
        s['angle'] = max(1.e-8,min(.2,1./max(1.,s['beta']*norm)))

def finish_level(s):
    if s['tries']:
        rate = s['sum_prob']/s['tries']
        s.update(last_accept=s['accepts']/s['tries'],last_jump=math.sqrt(s['sq']/s['tries']))
        key,goal,upper = ('tau',.79,1.6) if s['phase']=='soft' else ('angle',.35,.8)
        if not PROBE:
            s[key]=min(upper,max(1.e-8,s[key]*math.exp(.50*(rate-goal))))
        if s['phase']=='soft':
            s['stuck']=s['stuck']+1 if s['accepts']==0 or s['last_jump']<1e-6 else 0
            if s['stuck']>=8 or (not PROBE and s['holds']>=MAX_HOLDS):
                s['alert']='连续无有效移动或达到固定 β 轮数上限。保存暂停，不再提高 β。'
    if s['phase']=='prior':
        s['initial']=s['loss'].tolist()
    if s['phase']=='soft':
        s['trace'].append([s['stage'],s['beta'],float(s['logw'].exp()@s['loss']),
                           s['last_accept'],s['last_jump'],s['tau'],s['length']])
        if len(s['trace'])>96:
            s['trace']=s['trace'][-96:]
    s.update(tries=0,accepts=0,sum_prob=0.,sq=0.)
    if s['phase']=='hard':
        s['hard_round']+=1
        if s['hard_round']>=REFRESH:
            s.update(phase='final',pos=0,finished=[])
        else:
            s.update(pos=0)
    else:
        s.update(phase='select',pos=0)
    s['path'].append([s['stage'],s['beta'],float(s['logw'].exp()@s['loss']),
                       float(s['loss'].min()),s['last_accept'],s['ess_before'],s['hard_round']])
    if len(s['path'])>700:
        s['path'] = s['path'][:400:2]+s['path'][400:]

def serial_one(s,e):
    if s['phase']=='select':
        rng=torch.Generator(device='cpu')
        rng.set_state(s['rng'])
        new_level(s,rng)
        s['rng']=rng.get_state()
    elif s['phase']=='final':
        i=s['pos']
        q=s['q'][i].to(e.dev)
        # 用原始未打包的串行网络再次核验完整硬事件，不用留出集筛选。
        loss,_=e.eval(q,grad=False)
        checked(loss)
        if (not PROBE and float(loss)>TARGET) or abs(float(loss)-float(s['loss'][i]))>1.e-6:
            raise RuntimeError('原网络独立复核未满足硬事件或不一致，暂停。')
        s['n_full']+=1
        s['finished'].append(dict(index=i,train_ce=float(loss),test=e.holdout('test')))
        s['pos']+=1
        if s['pos']==N:
            s['phase']='done'

def snapshot(s):
    take = s['pos'] if s['phase']=='prior' else N
    c = s['loss'][:take]
    w = s['logw'].exp()
    family = torch.bincount(s['root'],weights=w,minlength=N)
    return dict(phase=s['phase'],stage=s['stage'],pos=s['pos'],particles=N,target=TARGET,
                hard_round=s['hard_round'],refresh=REFRESH,beta=s['beta'],
                mode='recovery' if PROBE else 'prior_smc',length=s['length'],moves=s['moves'],
                limit=None,holds=s['holds'],stall=s['stuck'],
                bridge_bits=None if PROBE else -s['logZ']/math.log(2),last_accept=s['last_accept'],last_jump=s['last_jump'],
                accept=s['accepts']/s['tries'] if s['tries'] else None,
                ess_before=s['ess_before'],ess=ess(s['logw']),resamples=s['resamples'],
                ancestors=int((family>0).sum()),family_ess=float(1./(family@family)),
                tau=s['tau'],angle=s['angle'],inside=int((c<=TARGET).sum()),
                avg=float(w[:take]@c/w[:take].sum()) if take else None,
                lo=float(c.min()) if take else None,hi=float(c.max()) if take else None,
                full=s['n_full'],grad=s['n_grad'],mini=s['n_mini'],elapsed=s['elapsed'],
                mass=float(w[:take][c<=TARGET].sum()) if take==N else None)

def full_path(e,q,g,v,beta,h,steps):
    # 每一步使用全训练集梯度。动能与先验用白化坐标的精确旋转。
    c,r=h.cos(),h.sin()
    v=v-(.5*beta*h)*g.double()
    for j in range(steps):
        q,v=c*q+r*v,c*v-r*q
        loss,g=e.batch_eval(q)
        force=g.double()*(loss>TARGET)[:,None]
        v=v-((.5 if j==steps-1 else 1.)*beta*h)*force
    return q,-v,loss,g

def draw_moves(rng,p,d,soft):
    # 使用旧版每粒子的抽取次序。一个粒子的接受或拒绝不改变别人的随机数。
    velocities,factors,uniforms=[],[],[]
    for _ in range(p):
        velocities.append(torch.randn(d,generator=rng,dtype=torch.float64))
        if soft:
            factors.append(.85+.3*float(torch.rand((),generator=rng)))
        uniforms.append(float(torch.rand((),generator=rng,dtype=torch.float64)))
    return (torch.stack(velocities),
            torch.tensor(factors,dtype=torch.float64).reshape(-1,1),
            torch.tensor(uniforms,dtype=torch.float64))

def one(s,e):
    # 完整并行批是最小提交单元，未完成的一批绝不更新 RNG 和粒子位置。
    phase,i=s['phase'],s['pos']
    if phase in ('select','done','final'):
        return serial_one(s,e)
    p=e.kernel.p
    assert i%p==0 and i+p<=N
    sl=slice(i,i+p)
    q=s['q'][sl].to(e.dev)
    if phase=='prior':
        loss,g=e.batch_eval(q)
        loss,g=loss.cpu(),g.cpu()
        if not torch.isfinite(loss).all() or not torch.isfinite(g).all():
            raise FloatingPointError('初始粒子 CE 或梯度非有限')
        s['loss'][sl],s['g'][sl]=loss,g
        s['n_grad']+=p
    else:
        assert phase in ('soft','hard')
        rng=torch.Generator(device='cpu')
        rng.set_state(s['rng'])
        v,factors,u=draw_moves(rng,p,e.d,phase=='soft')
        v=v.to(e.dev)
        if phase=='soft':
            old=s['loss'][sl].to(e.dev)
            g=s['g'][sl].to(e.dev)*(old>TARGET)[:,None]
            tau=(factors*s['tau']).to(e.dev)
            cand,mom,loss,g1=full_path(e,q,g,v,s['beta'],tau,s['length'])
            delta=s['beta']*((loss-TARGET).clamp_min(0)-(old-TARGET).clamp_min(0))
            delta+=.5*(((cand-q)*(cand+q)).sum(1)+((mom-v)*(mom+v)).sum(1))
            if not bool((torch.isfinite(g1).all() & torch.isfinite(delta).all()).item()):
                raise FloatingPointError('非有限梯度或能量差')
            prob=torch.exp(-delta.clamp_min(0))
        else:
            cand=math.cos(s['angle'])*q+math.sin(s['angle'])*v
            loss,_=e.batch_eval(cand,grad=False)
            prob=(loss<=TARGET).double()
        accept=u.to(e.dev)<prob
        jump=(cand-q).square().mean(1)
        data=torch.stack((loss,prob,accept.double(),jump),dim=1).cpu()
        if not torch.isfinite(data).all():
            raise FloatingPointError('非有限 CE、概率或跳距')
        yes=data[:,2].bool()
        s['q'][sl]=torch.where(yes[:,None],cand.cpu(),s['q'][sl])
        s['loss'][sl]=torch.where(yes,data[:,0],s['loss'][sl])
        if phase=='soft':
            s['g'][sl]=torch.where(yes[:,None],g1.cpu(),s['g'][sl])
            s['n_grad']+=p*s['length']
            s['n_full']+=p*(s['length']-1)
            s['moves']+=p
        s['sq']+=float(data[yes,3].sum())
        s['accepts']+=int(yes.sum())
        s['sum_prob']+=float(data[:,1].sum())
        s['tries']+=p
        s['rng']=rng.get_state()
    s['n_full']+=p
    s['pos']+=p
    if s['pos']==N:
        finish_level(s)

def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def encoded(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,allow_nan=False).encode('utf8')

def atomic(path,writer):
    tmp = path.with_name(f"{path.name}.{time.time_ns()}.tmp")
    with tmp.open("xb") as f:
        writer(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def dump(path,data):
    blob = encoded(data)
    atomic(path,lambda f:f.write(blob))

@contextlib.contextmanager
def lock_folder():
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'RUNNING.lock').open('a+b') as lock:
        try:
            if os.name=='nt':
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as ex:
            raise RuntimeError('已有内核在写入此目录，不要重复启动或删除锁文件。') from ex
        yield

def gpu_health():
    cmd = ['nvidia-smi','--query-gpu=uuid,name,temperature.gpu,utilization.gpu,memory.used,memory.total',
           '--format=csv,noheader,nounits']
    lines = subprocess.check_output(cmd,text=True,timeout=6).strip().splitlines()
    rows = [[x.strip() for x in l.split(',')] for l in lines]
    uid = str(getattr(torch.cuda.get_device_properties(0),'uuid','')).lower().replace('gpu-','')
    match = [r for r in rows if uid and r[0].lower().replace('gpu-','')==uid]
    if len(match)!=1:
        if len(rows)!=1:
            raise RuntimeError('不能可靠识别目标 GPU 的温度，暂停。')
        match = rows
    _,name,temp,util,used,total = match[0]
    if '5090' not in name:
        raise RuntimeError('检测到非 5090 读数')
    number = lambda x:int(x) if x.isdigit() else None
    return dict(name=name,core=int(temp),util=number(util),used=number(used),total=number(total))

def carry_step(api,e,s,retain):
    # 父索引使用同一份 V3 系统重采样结果，动量作为扩展状态跟着父粒子走。
    root=s['root']
    s['root']=t.arange(len(root))
    api['serial_one'](s,e)
    parent=s['root']
    s['root']=root[parent]
    if s['phase']!='soft':
        raise RuntimeError('本实验仅允许软桥')
    rng=t.Generator().set_state(s['rng'])
    v,factors,u=api['draw_moves'](rng,len(root),e.d,True)
    if 'p' in s:
        v=retain*s['p'][parent]+math.sqrt(1-retain**2)*v
    v=v.to(e.dev)
    q=s['q'].to(e.dev)
    old=s['loss'].to(e.dev)
    g=s['g'].to(e.dev)*(old>api['TARGET'])[:,None]
    h=(factors*s['tau']).to(e.dev)
    L=s['length']
    beta=s['beta']
    cand,mom,c,gn=api['full_path'](e,q,g,v,beta,h,L)
    delta=beta*((c-api['TARGET']).clamp_min(0)-(old-api['TARGET']).clamp_min(0))
    delta+=.5*(((cand-q)*(cand+q)).sum(1)+((mom-v)*(mom+v)).sum(1))
    if not (t.isfinite(delta).all() and t.isfinite(gn).all()):
        raise FloatingPointError('非有限能量差或梯度')
    prob=t.exp(-delta.clamp_min(0))
    yes=u.to(e.dev)<prob
    jump=(cand-q).square().mean(1)
    s['q']=t.where(yes[:,None],cand,q).cpu()
    s['g']=t.where(yes[:,None],gn,s['g'].to(e.dev)).cpu()
    s['loss']=t.where(yes,c,old).cpu()
    # full_path 返回翻转后的终点动量；接受保留前进方向，拒绝反弹。
    s['p']=t.where(yes[:,None],-mom,-v).cpu()
    s['rng']=rng.get_state()
    n=len(root)
    s.update(tries=n,accepts=int(yes.sum()),sq=float(jump[yes].sum()),
             sum_prob=float(prob.sum()),pos=n,moves=s['moves']+n,
             n_full=s['n_full']+n*L,n_grad=s['n_grad']+n*L)
    api['finish_level'](s)

class PairedEngine:
    # 动量版保留完整动量和位置，梯度内部切成相同的物理批次。
    def __init__(self, engine):
        self.base=engine
        self.dev=engine.dev
        self.d=engine.d
    def batch_eval(self,q):
        p=self.base.kernel.p
        pieces=[self.base.batch_eval(x) for x in q.split(p)]
        return tuple(torch.cat(values,dim=0) for values in zip(*pieces))

class Pause(Exception):
    pass

def run_config(device):
    if not (type(SEED) is int and 0<=SEED<2**62 and type(N) is int and N in (4,8,16,32)
            and type(LANES) is int and LANES in (1,2,4,8,16) and N%LANES==0
            and type(RESUME) is bool and type(USE_GRAPH) is bool and not PROBE
            and 0<=RHO<1 and TARGET in (3.,3.35) and 0<CESS<1 and 0<RESAMPLE<=1
            and 0<MAX_BETA<1e12 and MAX_HOLDS>0 and REFRESH>0
            and min(LOG_SECONDS,SAVE_SECONDS,PREVIEW_SECONDS)>0 and 0<MAX_CORE_C<=78
            and (MAX_HOURS is None or 0<MAX_HOURS<1e5)
            and MARKS and list(MARKS)==sorted(set(MARKS),reverse=True) and MARKS[-1]==TARGET
            and all(0<m<10 and round(m,2)==m for m in MARKS)):
        raise ValueError('配置不合法，请检查并行度、标记点和预算。')
    return dict(protocol='V9-Million-1',kernel=CORE_ID,data=_HASHES,params=API['D'],
                n=N,seed=SEED,lanes=LANES,graph=USE_GRAPH,targets=_TARGETS,groups=GROUPS,
                rho=RHO,marks=list(MARKS),target=TARGET,cess=CESS,resample=RESAMPLE,
                max_beta=MAX_BETA,max_holds=MAX_HOLDS,refresh=REFRESH,
                gpu=device,torch=str(t.__version__),cuda=t.version.cuda,python=platform.python_version(),
                numpy=np.__version__,precision='FP32, whitened q/p and reductions FP64, TF32 off')

def new_state(e):
    rng=t.Generator().manual_seed(SEED)
    q=t.randn((N,e.d),generator=rng,dtype=t.float64)
    return dict(q=q,loss=t.zeros(N,dtype=t.float64),g=t.zeros_like(q,dtype=t.float32),rng=rng.get_state(),
                logw=t.full((N,),-math.log(N),dtype=t.float64),root=t.arange(N),
                phase='prior',pos=0,stage=0,hard_round=0,beta=0.,logZ=0.,tau=.9,angle=.01,
                tries=0,accepts=0,sum_prob=0.,sq=0.,n_full=0,n_grad=0,n_mini=0,
                moves=0,length=1,holds=0,stuck=0,alert='',initial=None,trace=[],
                elapsed=0.,resamples=0,last_accept=None,last_jump=None,ess_before=float(N),
                path=[],finished=None,run_id=f'{TAG}_{time.time_ns()}',series=[],marks=[],
                checkpoint=None,preview_at=None,reported=None,preview_error='')

def validate_state(s):
    shape=(N,API['D'])
    for name in ['q','g']+(['p'] if 'p' in s else []):
        w=s[name]
        if (w.shape!=shape or w.dtype!=(t.float32 if name=='g' else t.float64)
                or not t.isfinite(w).all()):raise ValueError('无效权重或动量：'+name)
    if s['phase'] not in ('prior','select','hard','final','done'):
        raise ValueError('断点阶段异常')
    if s['phase']=='select' and s['stage']>0 and 'p' not in s:
        raise ValueError('软桥断点缺失动量')
    if not (s['loss'].shape==s['logw'].shape==s['root'].shape==(N,)
            and t.isfinite(s['loss']).all() and abs(float(s['logw'].exp().sum())-1)<1.e-6
            and 0<=s['pos']<=N and 0<=s['beta']<=MAX_BETA and t.isfinite(s['logw']).all()
            and int(s['root'].min())>=0 and int(s['root'].max())<N):
        raise ValueError('断点能量、权重或谱系异常')
    if s['phase'] in ('prior','hard') and s['pos']%LANES:
        raise ValueError('断点的并行批不完整')
    t.Generator().set_state(s['rng'])

# V10 同秒候选核及原版 base 路径。
def fast_logits(weights,x,pos,dtype,depth,heads,center_fp32=False):
    p,b,t=x.shape
    emb=weights["emb.weight"]
    d=emb.size(2)
    # 词嵌入的重复 token 高度集中，先按 FP32 查表再转换，反向累加也留在 FP32。
    h=emb.gather(1,x.reshape(p,-1,1).expand(-1,-1,d))
    h=(h.view(p,b,t,d)+weights["pos.weight"][:,None,:t]).view(p,b*t,d)
    if not center_fp32:
        h=h.to(dtype)

    def linear(z,k):
        return torch.bmm(z.to(dtype),weights[k+".weight"].to(dtype).transpose(1,2))

    def norm(z,k):
        u=F.layer_norm(z,(d,),eps=1.e-5)
        return torch.addcmul(weights[k+".bias"].to(u.dtype)[:,None,:],u,
                             weights[k+".weight"].to(u.dtype)[:,None,:])

    for i in range(depth):
        k=f"layers.{i}."
        z=linear(norm(h,k+"qkv.0"),k+"qkv.1")
        q,key,v=z.view(p*b,t,3,heads,d//heads).permute(2,0,3,1,4).unbind(0)
        a=F.scaled_dot_product_attention(q,key,v,is_causal=True)
        h=h+linear(a.transpose(1,2).reshape(p,b*t,d),k+"proj")
        z=F.gelu(linear(norm(h,k+"ffn.0"),k+"ffn.1"))
        h=h+linear(z,k+"ffn.3")
    h=h.gather(1,pos.unsqueeze(-1).expand(-1,-1,d))
    return linear(norm(h,f"layers.{depth}"),"emb")

class ForceKernel:
    def __init__(self,engine,lanes,depth=4,heads=2,precision="half",graph=True):
        self.dev=engine.dev
        self.lanes=lanes
        self.depth,self.heads=depth,heads
        self.precision=precision
        self.dtype={"half":torch.float16,"bf":torch.bfloat16,"res":torch.float16,"single":torch.float32}[precision]
        self.mu,self.scale=engine.mu,engine.scale
        self.data=engine.tiles
        self.groups=len(self.data[0])
        self.n=engine.n
        self.shapes=[(n,tuple(w.shape)) for n,w in engine.net.named_parameters()]
        self.sizes=engine.sizes
        self.flat=torch.empty(lanes,engine.d,dtype=torch.float32,device=self.dev,requires_grad=True)
        self.which=torch.arange(lanes,device=self.dev,dtype=torch.long)%self.groups
        self.indices=torch.arange(self.groups,device=self.dev)[:,None].expand(-1,lanes)
        self.graph=None
        if graph:
            self.capture()

    def compute(self):
        with torch.enable_grad():
            x,pos,y=(a.index_select(0,self.which) for a in self.data)
            pieces=self.flat.split(self.sizes,dim=1)
            weights={n:w.view(self.lanes,*shape) for (n,shape),w in zip(self.shapes,pieces)}
            logits=fast_logits(weights,x,pos,self.dtype,self.depth,self.heads,self.precision=="res")
        with torch.no_grad():
            # 只需要力，不构造损失。对 logits 的导数先按 1/8 计算，避免归一化到 1e-6 再走 FP16。
            g=torch.softmax(logits,dim=-1)
            label=y.unsqueeze(-1)
            g.scatter_(2,label,g.gather(2,label)-1.)
            g.mul_(label.ne(0)).mul_(.125)
        return torch.autograd.grad(logits,self.flat,grad_outputs=g)[0]

    def capture(self):
        self.flat.detach().copy_(self.mu.expand_as(self.flat))
        with torch.cuda.device(self.dev):
            stream=torch.cuda.Stream()
            cur=torch.cuda.current_stream()
            stream.wait_stream(cur)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.compute()
            cur.wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph,stream=stream):
                self.output=self.compute()

    @torch.no_grad()
    def force(self,q,poll=None,order=None):
        if q.shape!=self.flat.shape:
            raise ValueError("代理力并行批大小错误")
        self.flat.detach().copy_(self.mu+q*self.scale)
        groups=self.indices if order is None else order
        acc=torch.zeros_like(self.flat)
        for ids in groups.unbind():
            self.which.copy_(ids)
            if self.graph is not None:
                self.graph.replay()
                acc.add_(self.output)
            else:
                acc.add_(self.compute())
            if poll is not None:
                poll()
        return acc.mul_(self.scale).mul_(8.*self.groups/(self.n*len(groups)))

class ProxyPath:
    """起止为全量原算子，中间步不设接受门。每次只处理一批独立的粒子。"""
    def __init__(self,engine,force,steps):
        self.e=engine
        self.force=force
        self.steps=steps
        self.i=0

    def batch_eval(self,q):
        self.i+=1
        if self.i==self.steps:
            return self.e.batch_eval(q)
        if self.i>self.steps:
            raise RuntimeError("超出预期积分步数")
        g=self.force.force(q,self.e.on_tile)
        # 原积分器以 CE>TARGET 判是否启用力，代理中间点一律启用。此占位符绝不参与 MH。
        return torch.full((len(q),),10.,device=q.device,dtype=torch.float64),g


def banks(e,layout):
    if layout=="raw":
        return [(e.tiles,0)]
    # 从 V9 训练窗口恢复每行的真实长度和原始目标。不能简单地用目标数代替长度，
    # 续窗开头有 64 个不计分的上下文 token。
    bounds,block={"tri":([128,192,256],8192),
                  "small":([128,192,256],4096),
                  "pair":([160,256],8192),
                  "bucket":([96,160,224,256],8192),
                  "micro":([128,192,256],2048)}[layout]
    x,positions,y=[v.cpu().numpy() for v in e.tiles]
    dense=np.zeros_like(x)
    for i,(ix,row) in enumerate(zip(positions,y)):
        keep=row!=0
        assert len(np.unique(ix[keep]))==keep.sum()
        dense[i].reshape(-1)[ix[keep]]=row[keep]
    x=x.reshape(-1,256)
    y=dense.reshape(-1,256)
    lengths=256-np.argmax(y[:,::-1]!=0,axis=1)
    lengths[(y==0).all(1)]=0
    segments=[]
    prev=seen=0
    for width in bounds:
        ix=np.flatnonzero((lengths>prev)&(lengths<=width))
        prev=width
        if not len(ix):
            continue
        size=max(1,block//width)
        count=(len(ix)+size-1)//size
        ids=np.full(count*size,-1,dtype=np.int64)
        ids[:len(ix)]=ix[np.argsort(np.count_nonzero(y[ix],axis=1),kind="stable")]
        # 每块交错长短，避免最短的一批浪费所有词表位置。
        ids=ids.reshape(size,count).T.copy()
        ids[1::2]=ids[1::2,::-1]
        xx=x[ids,:width].copy()
        yy=y[ids,:width].copy()
        xx[ids<0]=0
        yy[ids<0]=0
        cap=int(math.ceil(np.count_nonzero(yy,axis=(1,2)).max()/32)*32)
        places=np.zeros((count,cap),dtype=np.int64)
        targets=np.zeros_like(places)
        for i,row in enumerate(yy.reshape(count,-1)):
            nz=np.flatnonzero(row)
            places[i,:len(nz)]=nz
            targets[i,:len(nz)]=row[nz]
        assert np.count_nonzero(targets)==np.count_nonzero(y[ix])
        seen+=np.count_nonzero(targets)
        segments.append((tuple(torch.as_tensor(v,device=e.dev) for v in (xx,places,targets)),width))
    assert seen==e.n
    return segments

def product(a,b,half):
    if half:
        return torch.bmm(a.half(),b.half(),out_dtype=torch.float32)
    return torch.bmm(a,b)

class Mat(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,w,direction,nt):
        ctx.save_for_backward(x,w)
        ctx.direction=direction
        ctx.nt=nt
        return product(x,w.transpose(1,2),direction in ("both","forward"))

    @staticmethod
    def backward(ctx,g):
        x,w=ctx.saved_tensors
        half=ctx.direction in ("both","back")
        a=g.half() if half else g
        dx=product(a,w,half)
        p,n,d=x.shape
        f=w.shape[1]
        m=ctx.nt
        if n%m:
            raise ValueError("矩阵分块未对齐")
        lhs=a.reshape(p*m,n//m,f).transpose(1,2)
        rhs=x.reshape(p*m,n//m,d)
        dw=product(lhs,rhs,half).view(p,m,f,d).sum(1)
        return dx,dw,None,None

def fused_logits(w,x,pos,depth,method,split):
    p,b,t=x.shape
    emb=w["emb.weight"]
    d=emb.size(2)
    h=emb.gather(1,x.reshape(p,-1,1).expand(-1,-1,d))
    h=(h.view(p,b,t,d)+w["pos.weight"][:,None,:t]).view(p,b*t,d)

    def norm(z,key):
        return torch.addcmul(w[key+".bias"][:,None,:],F.layer_norm(z,(d,),eps=1.e-5),
                             w[key+".weight"][:,None,:])

    def mul(z,key):
        direction=method
        if method=="head":
            direction="both" if key=="emb" else "fp"
        if method=="body":
            direction="fp" if key=="emb" else "both"
        if method=="tail":
            direction="both" if key=="emb" or key.startswith("layers."+str(depth-1)+".") else "fp"
        return Mat.apply(z,w[key+".weight"],direction,split)

    for i in range(depth):
        k=f"layers.{i}."
        z=mul(norm(h,k+"qkv.0"),k+"qkv.1")
        q,key,v=z.view(p*b,t,3,2,d//2).permute(2,0,3,1,4).unbind(0)
        attn=F.scaled_dot_product_attention(q,key,v,is_causal=True)
        h=h+mul(attn.transpose(1,2).reshape(p,b*t,d),k+"proj")
        h=h+mul(F.gelu(mul(norm(h,k+"ffn.0"),k+"ffn.1")),k+"ffn.3")
    h=h.gather(1,pos.unsqueeze(-1).expand(-1,-1,d))
    return mul(norm(h,f"layers.{depth}"),"emb")

class MixedBlock(ForceKernel):
    def __init__(self,e,p,method,parts):
        self.method=method
        self.parts=parts
        super().__init__(e,p,depth=4 if e.d==1001728 else 2,precision="single",graph=True)

    def compute(self):
        with torch.enable_grad():
            x,pos,y=(v.index_select(0,self.which) for v in self.data)
            parts=self.flat.split(self.sizes,dim=1)
            weights={k:z.view(self.lanes,*shape) for (k,shape),z in zip(self.shapes,parts)}
            logits=fused_logits(weights,x,pos,self.depth,self.method,self.parts)
        with torch.no_grad():
            grad=logits.softmax(-1)
            label=y.unsqueeze(-1)
            grad.scatter_(2,label,grad.gather(2,label)-1.)
            grad.mul_(label.ne(0).to(grad.dtype).mul_(.125))
        return torch.autograd.grad(logits,self.flat,grad_outputs=grad)[0]

class Packed:
    def __init__(self,e,p,flavor,layout,parts):
        self.blocks=[]
        self.shapes=[]
        for data,t in banks(e,layout):
            self.shapes.append([list(v.shape) for v in data])
            handle=SimpleNamespace(tiles=data,dev=e.dev,d=e.d,n=e.n,net=e.net,mu=e.mu,scale=e.scale,sizes=e.sizes)
            if flavor in ("half","res","bf"):
                block=ForceKernel(handle,p,depth=4 if e.d==1001728 else 2,precision=flavor)
            elif flavor in ("fp","both","forward","back","body","tail","head"):
                block=MixedBlock(handle,p,flavor,parts)
            else:
                raise ValueError("未知代理力模式")
            self.blocks.append(block)
            if getattr(e,"on_tile",None) is not None:
                e.on_tile()

    def force(self,q,poll=None):
        result=self.blocks[0].force(q,poll)
        for launch in self.blocks[1:]:
            result.add_(launch.force(q,poll))
        return result

def kernel(e,p,mode):
    name,layout,parts=mode.split("_")
    return Packed(e,p,name,layout,int(parts))


@dataclass(frozen=True)
class Recipe:
    # stride 次内步中每隔 stride 步做一次全量更新；k 为中间使用的训练组数。
    stride: int
    k: int
    mode: str = "split"

    def label(self):
        return f"{self.mode}{self.stride}k{self.k}"

class SplitEngine:
    def __init__(self,e,recipe,seed,target,force=None):
        self.e=e
        self.recipe=recipe
        self.dev=e.dev
        self.d=e.d
        self.p=e.kernel.p
        self.G=len(e.group_vec)
        self.target=target
        self.force=force
        if recipe.mode not in ("split","plain","approx","zero"):
            raise ValueError("未知路径")
        if recipe.mode in ("split","approx") and not 1<=recipe.k<=self.G:
            raise ValueError("无效训练组数")
        self.seed=seed
        self.stage=0
        self.calls=self.groups=0

    def select(self,step):
        self.stage=step
        # 每轮独立于当前位置选择组，整条轨迹正反向用同一子集。
        rng=torch.Generator().manual_seed(self.seed+21191*step)
        return torch.randperm(self.G,generator=rng)[:self.recipe.k].to(self.dev)

    @torch.no_grad()
    def subset(self,q,ids):
        self.groups+=len(ids)*len(q)
        lanes=ids[:,None].expand(-1,len(q))
        if self.force is not None:
            return self.force.force(q,self.e.on_tile,order=lanes)
        eng=self.e
        ker=eng.kernel
        ker.flat.detach().copy_(eng.mu+q*eng.scale)
        acc=torch.zeros_like(q,dtype=torch.float32)
        for group in lanes.unbind():
            _,g=ker.tile(group,True)
            acc.add_(g)
            if eng.on_tile is not None:
                eng.on_tile()
        return acc.mul_(eng.scale/len(ids))

    def batch_eval(self,q):
        rows=[self.e.batch_eval(x) for x in q.split(self.p)]
        return tuple(torch.cat(fields) for fields in zip(*rows))

    @torch.no_grad()
    def run(self,q,g,mom,beta,h,steps,ids):
        """单批输入的 g 已含起点阈值；输出未经截断的精确终点梯度供下一轮。"""
        plan=self.recipe
        m=min(steps,plan.stride)
        if steps%m!=0 or len(q)!=self.p or steps<=0:
            raise ValueError("步数或并行维度错误")
        # 两端对称补偿慢力。完整段的慢力半步为 mh/2，内层快力半步为 h/2。
        def correction(pos,exact):
            if m==1 or plan.mode in ("plain","approx"):
                return exact.double()
            if plan.mode=="zero":
                return m*exact.double()
            return m*exact.double()-(m-1)*self.subset(pos,ids).double()
        c,d=h.cos(),h.sin()
        v=mom-(.5*beta*h)*correction(q,g)
        for k in range(1,steps+1):
            q,v=c*q+d*v,c*v-d*q
            if k%m==0:
                loss,g=self.e.batch_eval(q)
                self.calls+=len(q)
                force=correction(q,g*(loss>self.target)[:,None])
            elif plan.mode=="zero":
                continue
            else:
                force=self.subset(q,ids).double()
            v-=((.5 if k==steps else 1.)*beta*h)*force
        return q,-v,loss,g

    def full_path(self,engine,q,g,v,beta,h,steps):
        if engine is not self:
            raise ValueError("路径绑定错误")
        ids=self.select(self.stage)
        result=[self.run(a,b,c,beta,d,steps,ids) for a,b,c,d in
                zip(q.split(self.p),g.split(self.p),v.split(self.p),h.split(self.p))]
        return tuple(torch.cat(fields) for fields in zip(*result))

def delta(q,v,c,mom,old,new,beta,target):
    energy=((new-target).clamp_min(0)-(old-target).clamp_min(0))*beta
    return energy+.5*(((c-q)*(c+q)).sum(1)+((mom-v)*(mom+v)).sum(1))


def frequencies(e,profile):
    if profile=="base":
        return None
    last=str(len(e.net.layers)-1)
    values=[]
    for name,w in e.net.named_parameters():
        freq=1.
        if name.startswith("layers."+last+"."):
            # finalN 同时放大最后一组 LayerNorm 的增益、偏置；gainN 只改增益。
            if profile.startswith("final"):
                freq=float(profile[5:])
            elif profile.startswith("gain") and name.endswith("weight"):
                freq=float(profile[4:])
        if profile.startswith("blend"):
            freq={"emb.weight":1.,"pos.weight":1.25}.get(name,.8 if name.startswith("layers.0.") else 1.)
            if name.startswith("layers."+last+"."):
                freq=float(profile[5:])
        if not 0<freq<200:
            raise ValueError(name)
        values.append(torch.full((w.numel(),),freq,dtype=torch.float64,device=e.dev))
    if not (profile.startswith(("final","gain","blend")) and any(float(v[0])!=1. for v in values)):
        raise ValueError(profile)
    return torch.cat(values)[None,:]


COEFFICIENTS={"base":.25,"min":.1931833275037836,"phase":(3-math.sqrt(3))/6,"bcss":.211781}

class SoftPath:
    def __init__(self,e,target,scheme="base",force=None,anchor=0,scale=None):
        self.e=e
        self.p=e.kernel.p
        self.target=target
        self.coeff=COEFFICIENTS[scheme]
        self.force=force
        self.anchor=anchor
        self.scale=scale
        self.exact_count=self.approx_count=0
        self.dev=e.dev
        self.d=e.d

    def batch_eval(self,q):
        pieces=[self.e.batch_eval(z) for z in q.split(self.p)]
        return tuple(torch.cat(vals) for vals in zip(*pieces))

    def exact(self,i,steps):
        # 位置 0、steps 必须精确；中间的精确锚点必须关于中点对称。
        return (self.force is None or i==steps or
                (self.anchor>0 and (i%self.anchor==0 or (steps-i)%self.anchor==0)))

    @torch.no_grad()
    def run(self,q,g,v,beta,h,steps):
        if steps<1:
            raise ValueError("积分为空")
        b=self.coeff if steps%2==0 else .25
        if self.scale is not None:
            h=h*self.scale
        c,d=h.cos(),h.sin()
        v=v-(2*b*beta*h)*g.double()
        for k in range(1,steps+1):
            q,v=c*q+d*v,c*v-d*q
            if self.exact(k,steps):
                loss,g=self.e.batch_eval(q)
                self.exact_count+=len(q)
                force=g.double()*(loss>self.target)[:,None]
            else:
                force=self.force.force(q,self.e.on_tile).double()
                self.approx_count+=len(q)
            coeff=2*b if k==steps else (2-4*b if k%2 else 4*b)
            v=v-(coeff*beta*h)*force
        return q,-v,loss,g

    def full_path(self,engine,q,g,v,beta,h,steps):
        if engine is not self or len(q)%self.p:
            raise ValueError("粒子批或绑定不一致")
        res=[self.run(a,b,c,beta,d,steps) for a,b,c,d in
             zip(q.split(self.p),g.split(self.p),v.split(self.p),h.split(self.p))]
        return tuple(torch.cat(parts) for parts in zip(*res))

class Observe:
    def __init__(self,path):
        self.path=path

    def __call__(self,engine,q,g,v,beta,h,steps):
        self.h=h.flatten().mean().item()
        self.speed=v.norm(dim=1).mean().item()
        self.inputs=q,v
        self.proposal=self.path.full_path(engine,q,g,v,beta,h,steps)
        return self.proposal

    def report(self,s,old):
        q0,v0=self.inputs
        cand,p,ce,gn=self.proposal
        at_start=self.pre_move
        ds=delta(q0,v0,cand,p,at_start.to(ce.device),ce,s["beta"],TARGET)
        prob=t.exp(-ds.clamp_min(0))
        change=at_start.to(ce.device)-ce
        w=s["logw"].exp()
        pre=float(w@at_start)
        final=float(w@s["loss"])
        out=dict(enter=old,after_selection=pre,reweight_gain=old-pre,move_gain=pre-final,
                 expected_gain=float(w@(prob*change).cpu()),p_accept=float(prob.mean()),
                 dh_min=float(ds.min()),dh_max=float(ds.max()),dh_med=float(ds.median()),
                 mean_h=self.h,vnorm=self.speed)
        self.inputs=self.proposal=None
        return out

class Arm:
    def __init__(self,api,e,initial,name,seed,force=None):
        self.api=api
        self.name=name
        self.e=e
        self.state=copy.deepcopy(initial)
        self.kernel=api.copy()
        self.wall=self.active=0.
        parts=name.split(":")
        self.rho=float(parts[1]) if len(parts)>1 else .90
        if not 0<=self.rho<1:
            raise ValueError("动量系数错误")
        if parts[0].startswith("split"):
            m,k=map(int,parts[0][5:].split("k"))
            self.path=SplitEngine(e,Recipe(m,k),seed+119351,TARGET,force=force)
        else:
            scale=frequencies(e,parts[0])
            scheme=parts[2] if len(parts)>2 else "base"
            self.path=SoftPath(e,TARGET,scheme=scheme,scale=scale,force=force)
        self.observe=Observe(self.path)
        self.kernel["full_path"]=self.observe
        serial=api["serial_one"]
        def capture(s,batch):
            serial(s,batch)
            self.observe.pre_move=s["loss"].clone()
        self.kernel["serial_one"]=capture

    def move(self,g):
        s=self.state
        old=float(s["logw"].exp()@s["loss"])
        if s["phase"]!="select" or s["alert"]:
            raise RuntimeError("不是可分支软桥")
        if int((s["loss"]<=TARGET).sum())>=max(2,len(s["loss"])//4) and float(s["logw"].exp()[s["loss"]<=TARGET].sum())>=.5:
            raise RuntimeError("达到原硬门，软桥比较结束")
        if isinstance(self.path,SplitEngine):
            self.path.stage=s["stage"]+1
            self.path.calls=self.path.groups=0
        else:
            self.path.exact_count=self.path.approx_count=0
        start=g.start()
        self.api["carry_step"](self.kernel,self.path,s,self.rho)
        result=self.observe.report(s,old)
        a=self.api["snapshot"](s)
        assert a["phase"]=="select"
        timing=g.finish(start)
        self.wall+=timing["wall"]
        self.active+=timing["active"]
        if isinstance(self.path,SplitEngine):
            exact=self.path.calls
            sub=self.path.groups/self.path.G
        else:
            exact=self.path.exact_count
            sub=self.path.approx_count
        return dict(arm=self.name,wall=self.wall,active=self.active,timing=timing,full_force=exact,
                    proxy_fge=sub,diagnostic=result,snapshot=a)


@contextlib.contextmanager
def idle_source(folder):
    # V9 的锁文件在释放后仍然存在。只读来源；另持有整套基准独占锁。
    lock=folder/"RUNNING.lock"
    if not lock.is_file():
        raise RuntimeError("未找到 V9 原始运行锁文件。请核对来源目录，不要手工删除锁。")
    with lock.open("rb") as f,(folder.parent/".wall_v10.lock").open("a+b") as out:
        try:
            if os.name=="nt":
                import msvcrt
                out.seek(0)
                msvcrt.locking(out.fileno(),msvcrt.LK_NBLCK,1)
                msvcrt.locking(f.fileno(),msvcrt.LK_NBRLCK,1)
            else:
                import fcntl
                fcntl.flock(out.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
                fcntl.flock(f.fileno(),fcntl.LOCK_SH|fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("原 V9 或另一份对照尚在运行，或卷不支持所需锁。不可并行启动。") from exc
        status=json.loads((folder/"status.json").read_bytes())
        if status.get("status") not in ("paused","done"):
            raise RuntimeError("仅允许从已暂停或已完成的 V9 实验读取，不会抢占原任务。")
        yield status

def check_origin(api,folder,status):
    cfg=json.loads((folder/"config.json").read_bytes())
    if cfg["protocol"]!="V9-Million-1" or cfg["kernel"]!=api["CORE_ID"] or cfg["data"]!=api["_HASHES"]:
        raise ValueError("要求原 V9 百万档的配置和数据")
    keys={"n":"N","lanes":"LANES","seed":"SEED","rho":"RHO","target":"TARGET",
          "cess":"CESS","resample":"RESAMPLE","max_beta":"MAX_BETA","graph":"USE_GRAPH",
          "max_holds":"MAX_HOLDS","refresh":"REFRESH","targets":"_TARGETS","groups":"GROUPS"}
    for k,key in keys.items():
        if cfg[k]!=api[key]:
            raise ValueError(f"只支持原始 V9 默认配置，来源 {k} 不一致")
    if cfg["params"]!=api["API"]["D"] or cfg["params"]!=1_001_728 or cfg["n"]!=16 or cfg["marks"]!=list(api["MARKS"]):
        raise ValueError("参数量或粒子数不符")
    if status.get("n")!=cfg["n"] or status.get("target")!=cfg["target"]:
        raise ValueError("配置与状态不一致")
    return cfg

def near_gate(api,s):
    inside=s["loss"]<=api["TARGET"]
    return float(s["logw"].exp()[inside].sum())>=.5 and int(inside.sum())>=max(2,len(inside)//4)

def load_origin(api,folder,status,cfg,source,e):
    if source != "checkpoint":
        raise ValueError("正式分叉必须使用暂停的完整 checkpoint.pt")
    name=folder/(source+".pt")
    try:
        ck=torch.load(name,map_location="cpu",weights_only=True)
    except (RuntimeError,pickle.UnpicklingError,EOFError) as exc:
        raise ValueError("断点无法安全加载："+str(exc)) from exc
    if ck["config"]!=cfg:
        raise ValueError("断点配置与来源目录不一致")
    s=ck["state"]
    api["validate_state"](s)
    if (s["phase"]!="select" or s["stage"]<=0 or "p" not in s or s["alert"] or near_gate(api,s)):
        raise ValueError("该断点不是可用的软桥整轮。")
    if (s["run_id"]!=status["run_id"] or s["stage"]>status["stage"] or
            (source=="checkpoint" and s["stage"]!=status["stage"])):
        raise ValueError("断点、面板的轮数或来源不符")
    origin="整轮断点：继承 q、梯度、权重、动量、随机状态与步长"
    if not (s["q"].shape==(api["N"],e.d) and s["q"].dtype==torch.float64 and
            s["logw"].shape==s["loss"].shape==s["root"].shape==(api["N"],) and
            s["root"].dtype==torch.int64 and 0<=int(s["root"].min())<=int(s["root"].max())<api["N"] and
            0<=s["holds"]<api["MAX_HOLDS"] and 0<=s["stuck"]<8 and
            torch.isfinite(s["q"]).all() and torch.isfinite(s["loss"]).all() and
            torch.isfinite(s["logw"]).all() and abs(float(s["logw"].exp().sum())-1)<1.e-6 and
            0<s["tau"]<2 and 0<s["beta"]<=api["MAX_BETA"] and
            ("p" not in s or (s["p"].shape==s["q"].shape and s["p"].dtype==torch.float64 and
                               torch.isfinite(s["p"]).all()))):
        raise ValueError("断点张量、权重或日程校验失败")
    if float(s["beta"])<2.e5:
        raise ValueError("此复核专门用于 β≥200000 的低损失档")
    h=hashlib.sha256()
    with name.open("rb") as f:
        for piece in iter(lambda:f.read(2**20),b""):
            h.update(piece)
    return s,dict(source_file=name.name,source_id=status["run_id"],sha256=h.hexdigest(),
                  description=origin,stage=s["stage"],beta=s["beta"],tau=s["tau"],from_checkpoint=source in ("checkpoint","previous"))

class TrialLimit(Exception):
    pass


class InsufficientReserve(Exception):
    pass


class TrialClock:
    def __init__(self,api,dst):
        self.api=api
        self.dst=dst
        self.last=0.
        self.temperature=0
        self.request=False
        self.until=None
        self.every=1
        self.memory_peak=0
        self.queued=0

    def check(self,force=False):
        t0=time.perf_counter()
        if self.request:
            raise KeyboardInterrupt
        if force or t0-self.last>=3:
            if (self.dst/"STOP").exists() or (self.dst.parent/"STOP_BENCH").exists():
                raise KeyboardInterrupt
            status=self.api["gpu_health"]()
            self.last=time.perf_counter()
            self.temperature=max(self.temperature,status["core"])
            self.memory_peak=max(self.memory_peak,status["used"] or 0)
            if not 0<=status["core"]<self.api["MAX_CORE_C"]:
                raise RuntimeError("达到既有 V9 温度保护线")
            if t.cuda.mem_get_info()[0] < 1024**3:
                raise RuntimeError("可用显存不足 1 GiB，中止本次对照，不修改原运行")
        if self.until is not None and time.perf_counter()>=self.until:
            raise TrialLimit("到达分支预算")

    def tile(self,*args):
        # CUDA 图回放异步提交。周期性清空队列，以免半轮未记分却继续占卡很久。
        self.queued+=1
        if self.queued>=16:
            t.cuda.synchronize()
            self.queued=0
        self.check()

    def start(self):
        t.cuda.synchronize()
        self.check()
        return time.perf_counter()

    def finish(self,before):
        t.cuda.synchronize()
        wall=time.perf_counter()-before
        return dict(wall=wall,active=wall,cooling=0.)

    def pause(self):
        t.cuda.synchronize()
        self.check()


def bench_write(out,row):
    with (out/"records.jsonl").open("a",encoding="utf8") as f:
        f.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+"\n")


def memory_point(folder,label):
    free,total=t.cuda.mem_get_info()
    row=dict(point=label,free_mib=free/2**20,total_mib=total/2**20,
             allocated_mib=t.cuda.memory_allocated()/2**20,reserved_mib=t.cuda.memory_reserved()/2**20)
    bench_write(folder,dict(memory=row))
    return row


@t.no_grad()
def verify_start(api,e,s,source,clock):
    # 切换设备或恢复时，不能假设缓存梯度与当前算子仍完全一致。
    t0=clock.start()
    vals,grads=[],[]
    for x in s["q"].split(e.kernel.p):
        val,dg=e.batch_eval(x.to(e.dev))
        vals.append(val.cpu())
        grads.append(dg.cpu())
    vals=t.cat(vals)
    grads=t.cat(grads)
    numerical=float((vals-s["loss"]).abs().max())
    weighted=numerical*s["beta"]
    ref,rg=e.eval(s["q"][0].to(e.dev))
    serial_gap=float(abs(ref.cpu()-vals[0]))
    serial_rel=float((rg.cpu()-grads[0]).norm()/rg.norm().cpu().clamp_min(1.e-10))
    if not (weighted<.05 and serial_gap<=1e-6 and serial_rel<=2e-4 and
            t.isfinite(grads).all() and t.isfinite(vals).all()):
        raise ArithmeticError(f"完整梯度或 CE 核验失败，β 加权差 {weighted:.5g}，串行差 {serial_gap:.5g}")
    cache_rel=None
    if source["from_checkpoint"]:
        cache_rel=float(((s["g"]-grads).norm(dim=1)/grads.norm(dim=1).clamp_min(1.e-10)).max())
        if not cache_rel<=2e-4:
            raise ArithmeticError("断点梯度和当前全量梯度不一致")
    # 仅刷新所有分支公共的初始数值缓存；不改变位置、权重、动量或随机带。
    s.update(loss=vals,g=grads)
    if near_gate(api,s):
        raise ValueError("当前位置已经可以进入硬门，不能比较软桥")
    return dict(serial_ce_error=serial_gap,serial_grad_relative=serial_rel,
                max_beta_ce_error=weighted,cache_relative=cache_rel,seconds=clock.finish(t0)["wall"])


@t.no_grad()
def inspect_force(e,s,force,clock):
    q=s["q"][:e.kernel.p].to(e.dev)
    before=clock.start()
    c,g=e.batch_eval(q)
    t_exact=clock.finish(before)["wall"]
    checks=[]
    for i in range(2):
        before=clock.start()
        grad=force.force(q,clock.tile)
        dt=clock.finish(before)["wall"]
        err=(grad-g).norm(dim=1)
        if not t.isfinite(err).all():
            raise FloatingPointError("非有限代理力")
        item=dict(max_relative=float((err/g.norm(dim=1).clamp_min(1e-12)).max()),
                  max_error=float(err.max()),seconds=dt)
        if i:
            item["repeat"]=float((grad-prev).abs().max())
        checks.append(item)
        prev=grad
    return dict(exact_seconds=t_exact,checks=checks)


def time_summary(records,initial,budget,labels,exposure=None):
    out=[]
    for cutoff in (budget/3,2*budget/3,budget):
        for tag in labels:
            r=[item for item in records if item["arm"]==tag and item["included"] and item["wall"]<=cutoff]
            last=r[-1] if r else None
            actual=budget if exposure is None else exposure.get(tag,0.)
            if actual+1.e-8<cutoff:
                out.append(dict(arm=tag,budget=cutoff,comparable=False,exposure=actual,
                                rounds=len(r),used=last["wall"] if last else 0.))
                continue
            avg=last["snapshot"]["avg"] if last else initial
            diff=initial-avg
            after_first=(r[0]["snapshot"]["avg"]-avg) if r else 0.
            early=[z for z in r if z["wall"]<=2*cutoff/3]
            late_net=(early[-1]["snapshot"]["avg"] if early else initial)-avg
            hits={f"{drop:.3f}":next((z["wall"] for z in r if initial-z["snapshot"]["avg"]>=drop),None)
                  for drop in (.001,.002,.004,.006,.008,.010,.020)}
            out.append(dict(arm=tag,budget=cutoff,comparable=True,exposure=actual,
                            rounds=len(r),used=last["wall"] if last else 0.,
                            end=avg,net=diff,per_min=60*diff/cutoff,after_first=after_first,
                            last_third=late_net,hits=hits,
                            accept=statistics.mean(v["snapshot"]["last_accept"] for v in r) if r else None,
                            p_accept=statistics.mean(v["diagnostic"]["p_accept"] for v in r) if r else None,
                            family=last["snapshot"]["family_ess"] if last else None,
                            beta=last["snapshot"]["beta"] if last else None,
                            reweight=sum(v["diagnostic"]["reweight_gain"] for v in r),
                            moved=sum(v["diagnostic"]["move_gain"] for v in r)))
    return out


@t.no_grad()
def reversal_batch(api,e,s,arm,clock,beta,start,gen):
    # 只作路径探针，不改变权重、不重采样，覆盖一批原位置和含历史动量的随机方向。
    p=e.kernel.p
    ix=slice(start,start+p)
    q=s["q"][ix].to(e.dev)
    ce=s["loss"][ix].to(e.dev)
    grad=s["g"][ix].to(e.dev)*(ce>api["TARGET"])[:,None]
    momentum=t.randn(q.shape,generator=gen,dtype=t.float64).to(e.dev)
    if "p" in s:
        momentum=arm.rho*s["p"][ix].to(e.dev)+math.sqrt(1-arm.rho**2)*momentum
    factor=1.15 if start or p==len(s["q"]) else 1.
    step=factor*min(s["tau"],4./math.sqrt(beta))
    h=t.full((p,1),step,device=e.dev,dtype=t.float64)
    steps=8 if beta<1.e6 else 16
    path=arm.path
    if isinstance(path,SplitEngine):
        random=t.Generator().manual_seed(755123777+s["stage"]+start)
        ids=t.randperm(path.G,generator=random)[:path.recipe.k].to(e.dev)
    def propose(a,b,v):
        if isinstance(path,SplitEngine):
            return path.run(a,b,v,beta,h,steps,ids)
        return path.run(a,b,v,beta,h,steps)
    started=clock.start()
    y,m,c,g=propose(q,grad,momentum)
    dh=delta(q,momentum,y,m,ce,c,beta,api["TARGET"])
    back,reverse,loss,_=propose(y,g*(c>api["TARGET"])[:,None],m)
    report=dict(arm=arm.name,offset=start,beta=beta,h=step,length=steps,
                deltaH=dh.tolist(),proposal_ce=(ce-c).tolist(),
                prob=float((-dh.clamp_min(0)).exp().mean()),time=clock.finish(started)["wall"],
                max_q=float((q-back).abs().max()),max_p=float((momentum-reverse).abs().max()),
                max_scaled_ce_error=float(beta*(ce-loss).abs().max()))
    if not (t.isfinite(dh).all() and t.isfinite(c).all() and math.isfinite(report["max_scaled_ce_error"])
            and report["max_q"]<1.e-3 and report["max_p"]<.01 and report["max_scaled_ce_error"]<.5):
        raise ArithmeticError(f"反向复核未通过，不能推荐该候选：{report}")
    return report


def reversibility_timing(api,e,s,arm,clock):
    # 预测下一层温度而不动正式随机带。每个批次均执行两次映射，后面的批次测最大随机步长。
    beta=api["advance"](s["logw"],(s["loss"]-api["TARGET"]).clamp_min(0),
                        s["beta"],api["MAX_BETA"])[0]
    rng=t.Generator().manual_seed(7150327)
    rows=[reversal_batch(api,e,s,arm,clock,beta,k,rng) for k in range(0,len(s["q"]),e.kernel.p)]
    maxima={name:max(row[name] for row in rows) for name in ("max_q","max_p","max_scaled_ce_error")}
    return dict(arm=arm.name,batches=rows,prob=statistics.mean(r["prob"] for r in rows),
                time=sum(r["time"] for r in rows),**maxima)


def screen(api,engine,state,arms,clock,folder):
    accepted=[]
    skipped={}
    for arm in arms:
        try:
            stat=reversibility_timing(api,engine,state,arm,clock)
        except ArithmeticError as exc:
            # 基线异常应停；候选异常留痕，不能抹去其他有效对照。硬件故障一律上抛。
            bench_write(folder,dict(arm=arm.name,reversal_failure=str(exc)))
            if arm.name=="base":
                raise
            skipped[arm.name]="正反核验失败，不作速度判断"
            print("跳过",arm.name,str(exc),flush=True)
            continue
        bench_write(folder,dict(reversal=stat))
        print("回程",arm.name,"位置、动量误差",stat["max_q"],stat["max_p"],
              "β 加权 CE 偏差",stat["max_scaled_ce_error"],"探针平均接受概率",round(stat["prob"],4),flush=True)
        if stat["prob"]<.05:
            print("警告：探针接受概率偏低。允许正式步长自适应，拒绝仍耗时。",flush=True)
        accepted.append(arm)
    return accepted,skipped


class Counter:
    def __init__(self,path):
        self.path=path

    def __call__(self,engine,q,g,v,beta,h,steps):
        self.h=h.mean()
        return self.path.full_path(engine,q,g,v,beta,h,steps)

    def report(self,s,old):
        w=s["logw"].exp()
        pre=float(w@self.pre_move)
        final=float(w@s["loss"])
        return dict(enter=old,after_selection=pre,reweight_gain=old-pre,move_gain=pre-final,
                    p_accept=self.prob,mean_h=float(self.h))


class TrialArm(Arm):
    def __init__(self,api,e,initial,name,seed,force=None):
        super().__init__(api,e,initial,name,seed,force)
        self.observe=Counter(self.path)
        self.kernel["full_path"]=self.observe
        finish=self.kernel["finish_level"]
        def collect(s):
            self.observe.prob=s["sum_prob"]/s["tries"]
            return finish(s)
        self.kernel["finish_level"]=collect

    def move(self,g):
        row=super().move(g)
        snap=row["snapshot"]
        # V9 原逻辑按每子步一次完整梯度计数。代理和子集只计入折算量。
        row["logical_steps"]=snap["particles"]*snap["length"]
        gap=row["logical_steps"]-row["full_force"]
        for key in ("grad","full"):
            self.state["n_"+key]-=gap
            snap[key]-=gap
        return row


def bench_loop(api,arms,clock,folder,budget):
    # 每臂自己的真实墙钟；超时的半轮全部丢弃。公共载入、诊断和本对照专用落盘在外部计时。
    initial=api["snapshot"](arms[0].state)["avg"]
    records=[]
    labels=[x.name for x in arms]
    stopped={}
    exposure={k:0. for k in labels}
    for i in range(1000):
        pending=False
        order=arms[i%len(arms):]+arms[:i%len(arms)]
        if (i//len(arms))%2:
            order.reverse()
        for arm in order:
            if arm.name in stopped:
                continue
            state=arm.state
            if arm.wall>=budget:
                stopped[arm.name]="用完预算"
                exposure[arm.name]=budget
                continue
            if near_gate(api,state) or state["alert"]:
                stopped[arm.name]=state["alert"] or "进入硬门前停止；不比较软桥以后的速度"
                continue
            pending=True
            clock.check(force=True)
            start=clock.start()
            previous=arm.wall
            clock.until=start+budget-previous
            was_active=arm.active
            try:
                # 与原 V9 相同：本实现所有张量更新重新赋值，只有这两个列表原地追加。
                arm.state=dict(state,trace=state["trace"].copy(),path=state["path"].copy())
                row=arm.move(clock)
                t.cuda.synchronize()
                elapsed=time.perf_counter()-start
                if previous+elapsed>budget:
                    raise TrialLimit("本轮结束时间超过预算")
                arm.wall=previous+elapsed
                arm.active=was_active+elapsed
                row["kernel_and_metrics_s"]=row.pop("timing")["wall"]
                row.update(wall=arm.wall,active=arm.active,included=True,round_seconds=elapsed)
                exposure[arm.name]=arm.wall
                records.append(row)
                bench_write(folder,row)
                print(f"{arm.name}  第 {row['snapshot']['stage']} 轮  {arm.wall:.1f}/{budget}s  "
                      f"CE {row['snapshot']['avg']:.7f}  实际降幅/分 "
                      f"{60*(initial-row['snapshot']['avg'])/arm.wall:.6f}  "
                      f"接受 {row['snapshot']['last_accept']:.1%}",flush=True)
            except TrialLimit as exc:
                arm.state=state
                arm.wall=previous
                arm.active=was_active
                arm.observe.inputs=arm.observe.proposal=None
                t.cuda.synchronize()
                stopped[arm.name]="用完预算，未计入未提交轮"
                exposure[arm.name]=budget
                bench_write(folder,dict(arm=arm.name,discarded_elapsed=time.perf_counter()-start,reason=str(exc)))
            except FloatingPointError as exc:
                arm.state=state
                arm.wall=previous
                arm.active=was_active
                if arm.name=="base":
                    raise
                stopped[arm.name]="候选数值异常，保留此前已完成轮"
                bench_write(folder,dict(arm=arm.name,arithmetic_failure=str(exc)))
                print(arm.name,stopped[arm.name],str(exc),flush=True)
            except BaseException:
                arm.state=state
                arm.wall=previous
                arm.active=was_active
                raise
            finally:
                clock.until=None
            api["dump"](folder/"progress.json",dict(source_ce=initial,stopped=stopped,
                        summary=time_summary(records,initial,budget,labels,exposure)))
        if not pending:
            break
    return time_summary(records,initial,budget,labels,exposure),stopped


def final_table(folder,table,stop,extras):
    labels=list(dict.fromkeys(row["arm"] for row in table))
    lines=["# 5090 软桥计时复核","","从同一池出发。净降幅按加权训练 CE 计算，越大越快。超时的半轮不计入。","",
           "|方案|秒|整轮|末 CE|总降幅|CE/分|去首轮后净降|接受率|",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    print("方案 | 时间 | 完成轮数 | 末 CE | 净下降/分钟 | 扣除首轮后的净降幅")
    for r in table:
        if not r["comparable"]:
            lines.append(f"|{r['arm']}|{r['budget']:.1f}|{r['rounds']}|不可比|早停 {r['exposure']:.1f} 秒||| |")
            print(r["arm"],r["budget"],"提前停止，该档不可比")
            continue
        rate="-" if r["accept"] is None else f"{r['accept']:.1%}"
        lines.append(f"|{r['arm']}|{r['budget']:.1f}|{r['rounds']}|{r['end']:.6f}|"
                     f"{r['net']:.6f}|{r['per_min']:.6f}|{r['after_first']:.6f}|{rate}|")
        print(r["arm"],round(r["budget"],1),r["rounds"],round(r["end"],6),round(r["per_min"],6),
              round(r["after_first"],6))
    end=[r for r in table if r["budget"]==table[-1]["budget"] and r["comparable"]]
    lines+=["","## 总降幅来自哪里","","选择含权重更新与重采样，移动含拒绝。末段是最后三分之一时间的净下降。","",
            "|方案|选择|移动|末段|末 β|末家族 ESS|","|---|---:|---:|---:|---:|---:|"]
    for r in end:
        beta="无" if r["beta"] is None else f"{r['beta']:.0f}"
        fam="无" if r["family"] is None else f"{r['family']:.2f}"
        lines.append(f"|{r['arm']}|{r['reweight']:.6f}|{r['moved']:.6f}|{r['last_third']:.6f}|{beta}|{fam}|")
    lines+=["","## 首次达到同一降幅的秒数","","仅列完成同样预算的分支；空白表示预算内未到达。短暂越线后可能反弹。",""]
    if end:
        lines+=["|净降幅|"+"|".join(r["arm"] for r in end)+"|","|---|"+"---:|"*len(end)]
    for drop in (end[0]["hits"] if end else []):
        times=[r["hits"][drop] for r in end]
        lines.append("|"+drop+"|"+"|".join("" if x is None else f"{x:.2f}" for x in times)+"|")
    lines+=["","## 验证集抽查","","|方案|验证 CE|验证 Top-1|","|---|---:|---:|"]
    for key,v in extras.items():
        lines.append(f"|{key}|{v['val']:.6f}|{v['top1']:.3%}|")
    lines+=["","## 结束原因",""]+[f"- {k}：{stop.get(k,'轮数上限')}" for k in dict.fromkeys([*labels,*stop])]
    lines+=["","若接近硬门提前停止、基线净降幅不为正或完成轮数太少，不作倍数判断。"
            "不同温度与不同起点的收益不能相乘。仅软桥、单池测量，不表明混合充分或语言能力等价。"]
    (folder/"comparison.md").write_text("\n".join(lines)+"\n",encoding="utf8")


def write_rolling(s,cfg):
    s['checkpoint']=now()
    validate_state(s)
    tmp=OUT/'next.pt'
    atomic(tmp,lambda stream:t.save(dict(config=cfg,state=s),stream))
    # 同一文件系统原子更换，保留上一代。写盘中断时可从 previous 启动。
    if (OUT/'checkpoint.pt').is_file():os.replace(OUT/'checkpoint.pt',OUT/'previous.pt')
    os.replace(tmp,OUT/'checkpoint.pt')

def restore(cfg):
    errors=[]
    for name in ('checkpoint.pt','previous.pt'):
        cp=OUT/name
        if not cp.is_file():continue
        try:
            saved=t.load(cp,map_location='cpu',weights_only=True)
            if not isinstance(saved,dict) or 'config' not in saved:raise ValueError('缺少配置')
            s=saved['state']
            validate_state(s)
        except Exception as ex:
            errors.append(name+': '+str(ex)[:160]);continue
        if saved['config']!=cfg:
            raise RuntimeError('运行参数、程序或环境改变。请还原本轮配置，或另换 TAG 冷启动。')
        for m in s['marks']:
            if not (OUT/'snapshots'/m['file']).is_file():
                raise RuntimeError('已有分档权重丢失：'+m['file'])
        if name=='previous.pt':
            print('恢复上一代断点。',errors)
            if (OUT/'checkpoint.pt').exists():
                os.replace(OUT/'checkpoint.pt',OUT/f'unreadable_{time.time_ns()}.pt')
        # 只回放断点之后的数据。旧的超前分档留档，不覆盖或冒用。
        have={m['file'] for m in s['marks']}
        for f in (OUT/'snapshots').glob('ce_*.npz'):
            if f.name not in have:
                os.replace(f,f.with_name('uncommitted_'+str(time.time_ns())+'_'+f.name))
        return s
    raise RuntimeError('没有可用断点。'+str(errors))

def pick_slot(s,code):
    gen=t.Generator(device='cpu').manual_seed(SEED+300007*code)
    return int(t.multinomial(s['logw'].exp(),1,generator=gen))

def atomic_npz(path,**values):
    atomic(path,lambda f:np.savez(f,**values))

def save_mark(s,e,mark,serial):
    code=int(round(mark*100))
    idx=pick_slot(s,code)
    path=OUT/'snapshots'/f'ce_{code:03d}.npz'
    if path.exists():raise RuntimeError('分档文件已存在，请检查输出目录：'+path.name)
    rec=dict(file=path.name,mark=mark,index=idx,elapsed=s['elapsed'],stage=s['stage'],
             avg=float(s['loss']@s['logw'].exp()),ce=float(serial[idx]))
    atomic_npz(path,q=s['q'].numpy(),ce=serial.numpy(),logw=s['logw'].numpy(),root=s['root'].numpy(),
               packed_ce=s['loss'].numpy(),run_id=s['run_id'],beta=s['beta'],phase=s['phase'],
               mark=mark,stage=s['stage'],avg=rec['avg'],elapsed=s['elapsed'],index=idx)
    s['marks'].append(rec)
    print(f"分档 {mark:.2f} | 槽 {idx} | 实际训练 CE {rec['ce']:.6f} | {path.name}",flush=True)

def record_marks(s,e):
    if s['phase'] not in ('select','done'):return []
    present={r['mark'] for r in s['marks']}
    avg=float(s['loss']@s['logw'].exp())
    pending=[m for m in MARKS if m not in present and ('fork' not in s or m<s['fork']['start_ce']) and avg<=m and (m>TARGET or s['phase']=='done')]
    if not pending:return []
    if s['phase']=='done':
        serial=t.tensor([r['train_ce'] for r in s['finished']],dtype=t.float64)
        if len(serial)!=N or not bool((serial<=TARGET).all()):raise RuntimeError('硬门复核失败')
    else:
        serial=t.tensor([float(e.eval(q.to(e.dev),grad=False)[0]) for q in s['q']],dtype=t.float64)
    gap=float((serial-s['loss']).abs().max())
    if not math.isfinite(gap) or gap>1.e-6:raise ArithmeticError(f'快照串并行损失差异 {gap:.3g}')
    for mark in pending:save_mark(s,e,mark,serial)
    dump(OUT/'milestones.json',dict(run_id=s['run_id'],marks=s['marks']))
    return pending

class Guard:
    def __init__(self,request,read,elapsed):
        self.request=request
        self.read=read
        self.last=0.
        self.health={}
        self.start=None
        self.offset=elapsed
        self.check(force=True)
    def elapsed(self):
        return self.offset+(time.monotonic()-self.start if self.start is not None else 0.)
    def check(self,force=False):
        if self.request[0]:
            raise Pause('收到中断，保留最近提交的状态')
        now_t=time.monotonic()
        if force or now_t-self.last>=4:
            if (OUT/'STOP').exists():raise Pause('收到 STOP')
            if MAX_HOURS is not None and self.elapsed()>=MAX_HOURS*3600:
                raise Pause('已到累计预算；提高预算后可续跑')
            try:self.health=self.read()
            except Exception as ex:raise Pause('GPU 读数异常：'+str(ex)[:140]) from ex
            if not 0<=self.health['core']<MAX_CORE_C:
                raise Pause('GPU 核心温度触发保护')
            self.last=now_t

def dashboard(s,cfg,guard,status,note=''):
    a=snapshot(s)
    dt=max(1.e-9,s['elapsed'])
    a.update(status=status,run_id=s['run_id'],n=N,utc=now(),health=guard.health,
             params=cfg['params'],targets=cfg['targets'],lanes=LANES,graph=USE_GRAPH,
             checkpoint=s['checkpoint'],rho=RHO,marks=s['marks'],grad_ms=None,
             recent_per_min=None,ce_per_min=None,note=note or s['preview_error'])
    if 'fork' in s:
        a.update(method=s['fork']['method'],accept=s['last_accept'],proxy=s['fork']['proxy'],
                 branch_stage=s['stage']-s['fork']['stage'],pilot=s['fork'].get('pilot_time',0.))
    else:
        a.update(method="v9")
        if s['n_grad']>0:a['grad_ms']=1000*dt/s['n_grad']
    if s['series'] and a['avg'] is not None:
        a['ce_per_min']=60*(s['series'][0][1]-a['avg'])/dt
        row=next((row for row in reversed(s['series']) if row[0]<=dt-300),s['series'][0])
        if dt-row[0]>=10:a['recent_per_min']=60*(row[1]-a['avg'])/(dt-row[0])
    if a['ancestors']==1:
        a['note']=(a['note']+' | ' if a['note'] else '')+'仅一个初始祖先，不能视为独立样本。'
    with (OUT/'progress.jsonl').open('ab') as f:f.write(encoded(a)+b'\n')
    rows=s['series']
    if len(rows)>1000:
        rows=[rows[i] for i in np.linspace(0,len(rows)-1,1000,dtype=int)]
    dump(OUT/'status.json',dict(a,path=rows))
    fmt=lambda v:'...' if v is None else f'{v:.6f}'
    print(f"{a['utc']} {a['method']} {status} | {dt/60:.1f} 分钟 | {s['phase']} 第 {s['stage']} 轮 | "
          f"CE {fmt(a['avg'])} | 近期降幅/分钟 {fmt(a['recent_per_min'])} | "
          f"β {s['beta']:.5g} | ESS {a['ess']:.2f} | 祖先 {a['ancestors']} | "
          f"命中 {a['inside']}/{N} | 已存 {len(s['marks'])} 档 | {note}",flush=True)

def preview(s,e,mark=None):
    if mark is None:
        idx=pick_slot(s,10000+s['stage'])
        ce=float(s['loss'][idx])
    else:
        rec=next(r for r in s['marks'] if r['mark']==mark)
        idx=rec['index']
        ce=rec['ce']
    q=s['q'][idx]
    e.load(q.to(e.dev))
    prompts=[p['text'] for p in API['META']['prompts']]
    result=API['generate'](e.net,e.bpe,prompts,11)
    data=dict(run_id=s['run_id'],stage=s['stage'],elapsed=s['elapsed'],mark=mark,
              index=idx,ce=ce,val=e.holdout('val'),samples=[dict(x,prefix=prompts[x['prompt']]) for x in result])
    atomic_npz(OUT/'latest.npz',q=q.numpy(),ce=ce,stage=s['stage'],index=idx,run_id=s['run_id'])
    with (OUT/'generations.jsonl').open('ab') as f:f.write(encoded(data)+b'\n')
    dump(OUT/'preview.json',data)
    if mark is not None:dump(OUT/'snapshots'/f'ce_{round(100*mark):03d}.json',data)
    print(f"验证 CE {data['val']['ce']:.5f} | 槽 {idx} 续写 |",prompts[0],result[0]['text'][:220],flush=True)
    s['preview_error']=''
    s['preview_at']=s['elapsed']

def log_level(s):
    record_id=(s['stage'],s['hard_round'])
    if s['reported']==record_id:return
    a=snapshot(s)
    s['series'].append([s['elapsed'],a['avg'],a['lo'],a['ess'],a['family_ess']])
    with (OUT/'rounds.jsonl').open('ab') as f:
        f.write(encoded(dict(time=now(),snapshot=a,loss=s['loss'].tolist(),
                             logw=s['logw'].tolist(),roots=s['root'].tolist()))+b'\n')
    s['reported']=record_id

def run_pool(s,e,cfg,guard):
    batch=PairedEngine(e)
    lastsave=lastlog=s['elapsed']
    guard.start=time.monotonic()
    e.on_tile=LIVE.clock.tile if 'fork' in s else guard.check
    hook=e.net.register_forward_pre_hook(lambda *_:guard.check())
    try:
        while True:
            s['elapsed']=guard.elapsed()
            if s['phase'] in ('select','done'):
                log_level(s)
                marks=record_marks(s,e)
                done=s['phase']=='done'
                if marks or done or s.get('fork',{}).get('force_save') or not s['stage'] and s['preview_at'] is None:
                    persist(s,cfg)
                    lastsave=s['elapsed']
                if marks or s['preview_at'] is None or s['elapsed']-s['preview_at']>=PREVIEW_SECONDS:
                    try:
                        for m in marks or [None]:
                            preview(s,e,m)
                    except Pause:raise
                    except Exception as ex:
                        s['preview_error']='续写未完成：'+str(ex)[:150]
                        s['preview_at']=s['elapsed']
                        print(s['preview_error'],flush=True)
                if done:
                    s['elapsed']=guard.elapsed()
                    dump(OUT/'summary.json',dict(run_id=s['run_id'],final=snapshot(s),
                         marks=s['marks'],particles=s['finished'],warning='均已过硬门，不代表全局混合。'))
                    dashboard(s,cfg,guard,'done','全部通过原始串行硬门。')
                    return s
                if s['alert']:raise Pause(s['alert'])
                # 两次交接都在整轮落档、预览后暂停，保持可读的 status 和完整动量。
                if 'fork' not in s and s['stage'] >= FORK_STAGE:
                    raise Pause('已到 V9 分叉轮，核对 3.60 档与软桥状态后另启 V10。')
                if 'fork' in s and any(m['mark']==3.35 for m in s['marks']):
                    raise Pause('3.35 加权越线快照已保存。')
                if marks or s['stage']<=s.get('fork',{}).get('stage',0)+3:lastlog=-1.e9
            guard.check()
            s['elapsed']=guard.elapsed()
            if s['elapsed']-lastsave>=SAVE_SECONDS:
                persist(s,cfg)
                lastsave=s['elapsed']
            if s['elapsed']-lastlog>=LOG_SECONDS:
                dashboard(s,cfg,guard,'running')
                lastlog=s['elapsed']
            s=next_step(s,e,batch)
    except Pause as ex:
        s['elapsed']=guard.elapsed()
        persist(s,cfg)
        dashboard(s,cfg,guard,'paused',str(ex))
        return s
    except (Exception,KeyboardInterrupt):
        dump(OUT/'last_error.json',dict(utc=now(),error=traceback.format_exc()))
        dashboard(s,cfg,guard,'error','未把错误当拒绝；续跑从上一个有效断点开始。')
        raise
    finally:
        hook.remove()
        e.on_tile=None

def run_on_device(dev,cfg,read,request):
    with lock_folder():
        if (OUT/'STOP').exists():
            print('已发现 STOP，未启动。需要续跑时请先移走 STOP。')
            return
        if RESUME:
            s=restore(cfg)
            if s['phase']=='done' and (OUT/'summary.json').exists():
                print('这次已经完成，未重复运行。');return
            if s['alert']:
                print('此池已经触发停滞保护；保留现有各档。',s['alert']);return
        else:
            if any(p.name != 'RUNNING.lock' for p in OUT.iterdir()):
                raise RuntimeError('输出目录已有数据。续跑请加 --resume，独立重做请使用新目录。')
            s=None
        space=shutil.disk_usage(OUT).free
        need=N*cfg['params']*(65+8*(len(MARKS)-(len(s['marks']) if s else 0)))+512*1024**2
        if space<need:raise RuntimeError(f'可用空间不足，至少预留 {need/2**30:.1f} GiB')
        guard=Guard(request,read,s['elapsed'] if s else 0.)
        print('V9 |',cfg['params'],'参数 |',cfg['targets'],'训练目标 |',N,'粒子 |',
              LANES,'路并行 |',OUT,flush=True)
        eng=API['ParallelEngine'](dev)
        guard.check(force=True)
        try:
            eng.enable(LANES,USE_GRAPH)
            guard.check(force=True)
            eng.on_tile=guard.check
            # 用专用随机流核验一个完整梯度，不消耗粒子池随机数。
            probe=t.randn((LANES,eng.d),generator=t.Generator().manual_seed(1483),dtype=t.float64).to(dev)
            with_guard=eng.net.register_forward_pre_hook(lambda *_:guard.check())
            try:
                ref,g=eng.eval(probe[0])
                val,dg=eng.batch_eval(probe)
            finally:
                with_guard.remove()
            err=abs(float(ref-val[0]))
            rel=float((g-dg[0]).norm()/g.norm().clamp_min(1.e-12))
            if not (err<=1.e-6 and rel<=2.e-4 and t.isfinite(val).all() and t.isfinite(dg).all()):
                raise ArithmeticError(f'完整梯度核验不符：CE 差 {err}, 梯度相对差 {rel}')
            print(f'完整训练核验：CE 差 {err:.2g}，梯度相对差 {rel:.2g}',flush=True)
            del probe,dg,g,val
            if s is None:
                s=new_state(eng)
                (OUT/'snapshots').mkdir(exist_ok=True)
                dump(OUT/'config.json',cfg)
                persist(s,cfg)
            else:
                dump(OUT/'milestones.json',dict(run_id=s['run_id'],marks=s['marks']))
            dashboard(s,cfg,guard,'starting','断点恢复' if RESUME else '从独立标准高斯开始')
            run_pool(s,eng,cfg,guard)
        finally:
            eng.kernel=None
            if dev.type=='cuda':t.cuda.empty_cache()

def launch():
    if not torch.cuda.is_available() or '5090' not in torch.cuda.get_device_name(0):
        raise RuntimeError('请选择支持 RTX 5090 的 PyTorch CUDA 内核。程序不自动回退到 CPU。')
    torch.cuda.set_device(0)
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    cfg=run_config(torch.cuda.get_device_name(0))
    req=[False]
    old=signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT,lambda *_:req.__setitem__(0,True))
    try:
        run_on_device(torch.device('cuda:0'),cfg,gpu_health,req)
    except Pause as ex:
        print('启动阶段暂停，未启动下一轮。',ex)
    except torch.cuda.OutOfMemoryError:
        print('显存不足。先确认没有别的采样任务；本协议固定 8 路并行。')
        raise
    finally:
        signal.signal(signal.SIGINT,old)

def v10_configuration(device):
    c=run_config(device)
    c.update(protocol="V10-Resume-1",kernel=VERSION_HASH,source_kernel=CORE_ID,source_tag=SOURCE_TAG,
             policy=POLICY,pilot_seconds=PILOT_SECONDS,fast_force=FAST_FORCE,production_seed=PROD_SEED)
    return c


def branch_from(source,origin):
    # 此时还没有越过旧门，改阈值只给所有粒子增加同一个能量常数。
    if source["phase"]!="select" or source["alert"] or "p" not in source or source["pos"]!=0:
        raise ValueError("只接受 V9 正常暂停后保存的软阶段整轮，不能从硬门或不完整批次分叉。")
    old=LEGACY["TARGET"]
    if TARGET<old and bool((source["loss"]<=old).any()):
        raise ValueError("已有粒子进入旧门 3.35，不能当作等权平移继续。请保留 V9，另行做桥接。")
    if not math.isfinite(source["logZ"]):
        raise ValueError("原记录的配分函数异常")
    shift=source["beta"]*(old-TARGET)
    s=dict(source)
    avg=float(s["logw"].exp()@s["loss"])
    # 原轨迹的里程碑和预览都留在 V9；这里从分叉点起独立记录时钟。
    s.update(run_id=f"{TAG}_{time.time_ns()}",logZ=s["logZ"]-shift,elapsed=0.,
             checkpoint=None,series=[],reported=None,marks=[],trace=[],path=[],
             preview_at=None,preview_error="",finished=None,
             fork=dict(origin=origin,old_target=old,new_target=TARGET,logZ_shift=-shift,
                       stage=s["stage"],old_elapsed=source["elapsed"],start_ce=avg,
                       method="pending",proxy=0.,window=[],previous_mode=None,pilot_time=0.,
                       force_save=False,changes=[],base_rate=None))
    validate_state(s)
    return s


def persist(s,cfg):
    if 'fork' not in s:
        return write_rolling(s,cfg)
    s["fork"]["force_save"]=False
    # 为 3.35 的首个加权越线，另留带动量、权重、缓存梯度和 RNG 的完整分支状态。
    if TARGET==3. and any(v["mark"]==3.35 and v["stage"]==s["stage"] for v in s["marks"]):
        marker=OUT/"snapshots"/"ce_335.pt"
        if not marker.exists():
            validate_state(s)
            atomic(marker,lambda stream:t.save(dict(state=s,config=cfg),stream))
    write_rolling(s,cfg)


class BranchClock(TrialClock):
    def __init__(self,guard):
        super().__init__(globals(),OUT)
        self.guard=guard

    def check(self,force=False):
        self.guard.check(force=force)
        now_t=time.perf_counter()
        if force or now_t-self.last>=3:
            self.last=now_t
            if t.cuda.mem_get_info()[0]<1024**3:
                raise Pause("可用显存不足 1 GiB，保留上次完整状态。")
        if self.until is not None and now_t>=self.until:
            raise TrialLimit("短测预算结束")


def choose(table,stopped,labels):
    final={r["arm"]:r for r in table if r["comparable"]}
    if not final:
        return "base",None,{}
    upto=max(r["budget"] for r in table)
    baseline=final.get("base")
    if baseline is None or baseline["budget"]!=upto or baseline["rounds"]<2:
        return "base",None,{}
    rate=baseline["per_min"]
    # 固定时间优先；候选不能只靠第一轮、调权或频繁拒绝获胜。
    scores={}
    for name in labels:
        if name=="base" or name not in final:
            continue
        r=final[name]
        if (r["budget"]==upto and r["rounds"]>=2 and r["accept"]>=.40
                and r["moved"]>0 and r["after_first"]>0 and r["per_min"]>max(0.,rate*1.15)
                and "用完预算" in stopped.get(name,"")):
            scores[name]=r["per_min"]
    return (max(scores,key=scores.get) if scores else "base"),rate,scores


def branch_guard(s,row):
    f=s["fork"]
    if f["method"]=="base":
        return ""
    z=row["snapshot"]
    if s["stuck"]>=3:
        return "连续三轮未有效移动"
    ratio=s["tau"]*math.sqrt(s["beta"])/max(1.e-12,f["scale0"])
    if ratio<.30:
        return "调整后的相对步长已缩至起点三成以下"
    win=f["window"]
    duration=row["timing"]["wall"]
    win.append([duration,row["diagnostic"]["enter"]-z["avg"],z["last_accept"]])
    seconds=sum(x[0] for x in win)
    while len(win)>2 and seconds-win[0][0]>=480:
        seconds-=win.pop(0)[0]
    if seconds>=480 and len(win)>=4:
        rate=60*sum(x[1] for x in win)/seconds
        acceptance=statistics.mean(x[2] for x in win)
        slow=rate<.5*max(0.,f.get("base_rate") or 0.)
        if rate<=0 or (slow and (acceptance<.55 or ratio<.55)):
            return "最近八分钟整池推进不足"
    return ""


class Adapter:
    def __init__(self,engine,clock):
        self.e=engine
        self.clock=clock
        self.fast=None
        self.arm=None

    def build_force(self,s,folder):
        t.cuda.empty_cache()
        self.clock.check(force=True)
        if t.cuda.mem_get_info()[0]<11*1024**3:
            raise InsufficientReserve("代理图建图余量不足 11 GiB")
        self.fast=kernel(self.e,LANES,FAST_FORCE)
        self.clock.check(force=True)
        report=inspect_force(self.e,s,self.fast,self.clock)
        bench_write(folder,dict(force=report))
        print("全语料中间力相对误差",report["checks"][-1]["max_relative"],flush=True)

    def make_arm(self,s,name,seed):
        proxy=name.endswith(":proxy")
        if proxy and self.fast is None:
            raise RuntimeError("中间力未准备好")
        arm=TrialArm(globals(),self.e,s,name.removesuffix(":proxy"),seed,self.fast if proxy else None)
        arm.name=name
        return arm

    def select(self,s):
        folder=OUT/("pilot_"+str(time.time_ns()))
        folder.mkdir()
        # 估计核使用另一条随机带。只选算法，所有诊断和短测权重随后丢弃。
        probe=dict(s,rng=t.Generator().manual_seed(PILOT_SEED).get_state())
        labels=["base","base:proxy","split8k2"] if POLICY=="auto" else list(dict.fromkeys(["base",POLICY]))
        failed={}
        if "base:proxy" in labels:
            try:
                self.build_force(s,folder)
            except (InsufficientReserve,FloatingPointError) as exc:
                labels.remove("base:proxy")
                failed["base:proxy"]=str(exc)
                self.fast=None
                print("跳过全语料中间力：",str(exc),flush=True)
        arms=[self.make_arm(probe,name,PILOT_SEED) for name in labels]
        print("正反核验中，原 V9 断点不变。候选：",labels,flush=True)
        arms,fails=screen(globals(),self.e,probe,arms,self.clock,folder)
        failed.update(fails)
        labels=[a.name for a in arms]
        method="base"
        base_rate=None
        scores={}
        table=[]
        stopped={}
        if POLICY=="auto" and len(arms)>1:
            seconds=max(PILOT_SECONDS,320 if s["beta"]>=1.e6 else 0)
            print("同秒短测，每组",seconds,"秒。此时正式池未移动。",flush=True)
            table,stopped=bench_loop(globals(),arms,self.clock,folder,seconds)
            method,base_rate,scores=choose(table,stopped,labels)
            final_table(folder,table,{**stopped,**failed},{})
        elif POLICY!="auto" and POLICY in labels:
            method=POLICY
        dump(folder/"selection.json",dict(chosen=method,baseline_rate=base_rate,candidates=scores,
            never_use_trial_weights=True,skipped=failed,stopped=stopped,summary=table))
        s["fork"].update(method=method,base_rate=base_rate,probe=folder.name,
                         scale0=s["tau"]*math.sqrt(s["beta"]))
        if method=="base:proxy":
            print("选择全语料混合精度中间力，始末完整核验。",flush=True)
        elif method=="split8k2":
            print("选择子集补偿，始末完整核验。",flush=True)
        else:
            print("没有切入加速核，使用 V9 全量计算推进新目标。",flush=True)
        print("正式起点仍为第",s["stage"],"轮，CE",snapshot(s)["avg"],flush=True)

    def activate(self,s):
        mode=s["fork"]["method"]
        if mode=="pending":
            raise RuntimeError("缺少方案")
        if mode!="base:proxy":
            self.fast=None
            gc.collect()
            t.cuda.empty_cache()
        self.arm=self.make_arm(s,mode,PROD_SEED)
        self.arm.state=None

    def fallback(self,s,reason):
        f=s["fork"]
        event=dict(utc=now(),stage=s["stage"],previous=f["method"],reason=reason)
        f["changes"].append(event)
        f.update(method="base",window=[],force_save=True)
        print("自动切回原始全量梯度，硬门未变：",reason,flush=True)
        bench_write(OUT,dict(fallback=event))
        self.arm=None
        self.activate(s)

    def move(self,s):
        a=self.arm
        # 与原版相同的整轮提交协议；半轮中断时所有历史和随机数都归属于旧池。
        trial=dict(s,trace=s["trace"].copy(),path=s["path"].copy(),fork=copy.deepcopy(s["fork"]))
        a.state=trial
        try:
            row=a.move(self.clock)
        except FloatingPointError as exc:
            if a.name=="base":
                raise
            trial=dict(s,fork=copy.deepcopy(s["fork"]))
            self.fallback(trial,str(exc))
            return trial
        finally:
            a.state=None
        trial["fork"]["proxy"]+=row["proxy_fge"]
        bench_write(OUT,dict(run_id=s["run_id"],soft=row))
        reason=branch_guard(trial,row)
        if reason:
            self.fallback(trial,reason)
        return trial


def next_step(s,e,batch):
    if s['phase']!='select':
        one(s,e)
        return s
    # 只在已完成的整轮上作硬门判定，条件和 V3 的 new_level 一致。
    inside=s['loss']<=TARGET
    if int(inside.sum())>=max(2,N//4) and float(s['logw'].exp()[inside].sum())>=.5:
        serial_one(s,e)
        assert s['phase']=='hard'
        s.pop('p',None)
        return s
    if 'fork' in s:
        return LIVE.move(s)
    # 试走时不破坏上一个完整状态。重采样和翻转仍使用 V9 的原实现。
    trial=dict(s,trace=s['trace'].copy(),path=s['path'].copy())
    carry_step(globals(),batch,trial,RHO)
    return trial

def load_pool(status,cfg,e):
    # 目标按目录隔离；已有分支必须恢复，不允许因失败而偷偷另起炉灶。
    if (OUT/"checkpoint.pt").is_file() or (OUT/"previous.pt").is_file():
        s=restore(cfg)
        if s["fork"]["new_target"]!=TARGET or not s["fork"]["origin"]["from_checkpoint"]:
            raise ValueError("续跑来源不一致")
        print("恢复 V10 已提交状态：",s["stage"],s["phase"],flush=True)
        return s
    if any(p.name != 'RUNNING.lock' for p in OUT.iterdir()):
        raise RuntimeError("分支目录已有数据且没有可读断点，请勿覆盖。")
    if status["status"]!="paused" or status["phase"]!="select":
        raise RuntimeError("请在 V9 的软阶段中断一次并等到 paused。不能使用硬门后状态。")
    c=check_origin(LEGACY,V9_SOURCE,status)
    src,info=load_origin(LEGACY,V9_SOURCE,status,c,"checkpoint",e)
    if (src["q"].dtype!=t.float64 or src["g"].dtype!=t.float32
            or src["beta"]<2.e5 or src["beta"]>LEGACY["MAX_BETA"]):
        raise ValueError("需要 V9 的低 CE 软阶段断点")
    if [m["mark"] for m in src["marks"]] != list(LEGACY["MARKS"][:-1]) or snapshot(src)["avg"] <= 3.45:
        raise ValueError("需要 7.00 至 3.60 十档齐备且尚未越过 3.45 的 V9 整轮")
    s=branch_from(src,info)
    (OUT/"snapshots").mkdir(exist_ok=False)
    dump(OUT/"config.json",cfg)
    dump(OUT/"origin.json",dict(source=info,start_ce=s["fork"]["start_ce"],
                                shift=s["fork"]["logZ_shift"],target=TARGET))
    persist(s,cfg)
    print("已新建分支",OUT,"从第",s["stage"],"轮继续，β",s["beta"],"CE",snapshot(s)["avg"],flush=True)
    return s


def on_device(dev,cfg,read,req):
    global LIVE
    with idle_source(V9_SOURCE) as status,lock_folder():
        if (OUT/"STOP").exists():
            print("新分支有 STOP。需要继续时请先移走该标记。")
            return
        if shutil.disk_usage(OUT).free<4*1024**3 and not (OUT/"checkpoint.pt").exists():
            raise RuntimeError("首次分叉请预留 4 GiB 空间用于断点和分档")
        if shutil.disk_usage(OUT).free<1024**3:
            raise RuntimeError("磁盘剩余不足 1 GiB，暂不恢复")
        guard=Guard(req,read,0.)
        clock=BranchClock(guard)
        clock.check(force=True)
        t.cuda.empty_cache()
        if t.cuda.mem_get_info(dev)[0]<16*1024**3:
            raise RuntimeError("可用显存不足 16 GiB。请确认 V9 已退出并释放显存。")
        e=API["ParallelEngine"](dev)
        s=load_pool(status,cfg,e)
        if s["phase"]=="done" and (OUT/"summary.json").exists():
            print("该分支已完成，不会重复执行。")
            return
        if s["alert"]:
            print("已触发停滞保护，不自动清除。",s["alert"])
            return
        guard.offset=s["elapsed"]
        started=time.perf_counter()
        hook=None
        try:
            e.enable(LANES,USE_GRAPH)
            e.on_tile=clock.tile
            hook=e.net.register_forward_pre_hook(lambda *_:clock.tile())
            clock.check(force=True)
            LIVE=Adapter(e,clock)
            dump(OUT/"milestones.json",dict(run_id=s["run_id"],marks=s["marks"]))
            dashboard(s,cfg,guard,"starting","准备核验或短测；原 V9 不变。")
            if s["phase"]=="select" and not near_gate(globals(),s):
                checks=verify_start(globals(),e,s,{"from_checkpoint":True},clock)
                bench_write(OUT,dict(stage=s["stage"],verification=checks))
                if s["fork"]["method"]=="pending":
                    LIVE.select(s)
                    s["fork"]["pilot_time"]=time.perf_counter()-started
                    persist(s,cfg)
                elif s["fork"]["method"]=="base:proxy":
                    LIVE.build_force(s,OUT)
                LIVE.activate(s)
            hook.remove()
            hook=None
            dashboard(s,cfg,guard,"running","V10 推进；分支计时不含原 V9 和准备。")
            run_pool(s,e,cfg,guard)
        except Pause as exc:
            # 建图、复核或试跑被打断时，不保存临时试验权重。
            dashboard(s,cfg,guard,"paused","准备阶段中断："+str(exc))
        finally:
            if hook is not None:
                hook.remove()
            e.on_tile=None
            e.kernel=None
            LIVE=None


def start_branch():
    if not torch.cuda.is_available() or "5090" not in torch.cuda.get_device_name(0):
        raise RuntimeError("需要RTX 5090 和支持该设备的 PyTorch，不会回退 CPU。")
    torch.cuda.set_device(0)
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    torch.set_default_dtype(torch.float32)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    cfg=v10_configuration(torch.cuda.get_device_name(0))
    req=[False]
    old=signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT,lambda *_:req.__setitem__(0,True))
    try:
        on_device(torch.device("cuda:0"),cfg,gpu_health,req)
    except Pause as exc:
        print("启动阶段已中断：",exc)
    except torch.cuda.OutOfMemoryError:
        print("显存不足，原 V9 断点未改，已提交 V10 状态可保留。请先释放其他 GPU 内核。")
        raise
    finally:
        signal.signal(signal.SIGINT,old)


def main():
    global API, RESUME, FORK_STAGE, POLICY, LEGACY, TARGET, TAG, OUT, MARKS, MAX_BETA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", choices=("v9", "v10"))
    parser.add_argument("--run", action="store_true", required=True, help="确认执行正式 GPU 采样")
    parser.add_argument("--resume", action="store_true", help="仅 V9 从断点续跑；V10 自动识别已有分支")
    parser.add_argument("--fork-stage", type=int, help="仅 V9，在指定整轮暂停，默认 1109")
    parser.add_argument("--policy", choices=("base", "auto"), help="仅 V10，默认固定原实验选中的 base")
    args = parser.parse_args()
    if ROOT.is_symlink() or V9_SOURCE.is_symlink():
        parser.error("请使用独立的实际工作目录")
    API = make_api(128,4,2,ROOT)
    assert API["D"] == 1001728 and API["GROUPS"] == 64
    if args.version == "v9":
        if args.policy or (args.fork_stage is not None and args.fork_stage < 1):
            parser.error("V9 仅接受正的暂停轮和 --resume")
        if args.fork_stage is not None:
            FORK_STAGE = args.fork_stage
        RESUME = args.resume
        launch()
        return
    if args.resume or args.fork_stage is not None:
        parser.error("V10 自动识别断点；首次分叉只读 V9 已暂停的整轮")
    POLICY = args.policy or "base"
    LEGACY={k:globals()[k] for k in (
        "API","N","LANES","SEED","RHO","TARGET","CESS","RESAMPLE","MAX_BETA","MAX_HOLDS",
        "REFRESH","_TARGETS","GROUPS","USE_GRAPH","MARKS","CORE_ID","_HASHES","validate_state")}
    TARGET=GOAL_CE
    TAG="v10_%03d"%round(TARGET*100)
    OUT=ROOT/("run_"+TAG)
    if OUT.resolve()==V9_SOURCE.resolve() or OUT.is_symlink():
        raise RuntimeError("分支目录冲突。")
    MARKS=tuple(m for m in (3.45,3.40,3.35,3.30,3.25,3.20,3.15,3.10,3.05,3.00) if m>=TARGET)
    # 只调整软桥上限；原 64 轮停滞保护和硬门后的 16 轮刷新保持原样。
    MAX_BETA=4_000_000. if TARGET==3.0 else LEGACY["MAX_BETA"]
    start_branch()


if __name__ == "__main__":
    main()
