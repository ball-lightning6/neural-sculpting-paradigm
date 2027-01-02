"""V9 思路的全参数 CNN 版。调温、重采样只在各独立池内进行。"""
import math
import numpy as np
import torch

from model import D

EPS=.01
CESS=.94
RESAMPLE=.70
RHO=.90
CAP=2.e6
LEVELS=1400
BURN=48
FROZEN=128
HARD=128
MARKS=(.30,.10,.03)
F64=torch.float64


def energy(ce):
    return (ce-EPS).clamp_min(0)


def advance(logw,loss,beta,goal=CESS):
    """CPU 双精度计算 CESS；在 log 空间更新归一化质量。"""
    h=np.maximum(0.,loss-EPS)
    a=h.min()
    y=h-a
    weights=np.exp(logw)
    hi=min(CAP-beta,4+.18*beta)
    lo=0.
    for _ in range(40):
        mid=(hi+lo)*.5
        r=np.exp(-mid*y)
        v=weights@r
        if v*v >= goal*(weights@(r*r)):lo=mid
        else:hi=mid
    new=min(CAP,beta+lo)
    if CAP-new < 1.e-7:new=CAP
    inc=new-beta
    if inc<=0 and beta!=CAP:raise ArithmeticError('逆温度推进低于精度')
    z=logw-inc*y
    normal=float(np.logaddexp.reduce(z))
    return new,z-normal,normal-inc*a


def systematic(w,rng):
    # 先随机排序，避免槽位顺序在系统重采样中反复继承。
    order=rng.permutation(len(w))
    cdf=w[order].cumsum()
    cdf[-1]=1.
    idx=np.searchsorted(cdf,(np.arange(len(w))+rng.random())/len(w),side='right')
    return order[idx]


def path(force,q,g,ce,p,beta,h,length):
    # 标准高斯先验的精确旋转 + 对称半踢步。梯度不含先验，门内势能为常数。
    cs,sn=h.cos(),h.sin()
    p=p-(.5*beta*h)*(ce>EPS)[:,None]*g
    for j in range(length):
        q,p=cs*q+sn*p,cs*p-sn*q
        ce,g=force(q)
        p=p-((.5 if j==length-1 else 1.)*beta*h)*(ce>EPS)[:,None]*g
    return q,p,ce,g


def leap(force,q,g,ce,p,beta,h,length,uniform):
    cand,v,c,grad=path(force,q,g,ce,p,beta,h,length)
    d=beta*(energy(c)-energy(ce))+.5*(((cand-q)*(cand+q)).sum(1)+((v-p)*(v+p)).sum(1))
    prob=torch.exp(-d.clamp_min(0))
    yes=uniform<prob
    jump=(cand-q).square().mean(1)*yes
    # 扩展相空间：接受时保留末端方向，拒绝时动量反弹。
    stats=torch.stack([yes.double().mean(),prob.mean(),jump.mean(),d.abs().max(),
                       torch.isfinite(grad).all().double()])
    return (torch.where(yes[:,None],cand,q),torch.where(yes[:,None],grad,g),
            torch.where(yes,c,ce),torch.where(yes[:,None],v,-p),stats)


def family(root,w):
    f=np.bincount(root,weights=w,minlength=len(w))
    return int(np.count_nonzero(f)),float(1./(f@f)),float(f.max())


def schedule(beta):
    # CNN 的训练 CE 是每图均值，不能照搬语言模型的百万 token 温度刻度。
    return 4 if beta<20 else 6 if beta<200 else 10 if beta<2000 else 14


class Pool:
    def __init__(self,force,n,seed,depth,guard,restore=None):
        self.force,self.n,self.depth,self.guard=force,n,depth,guard
        self.dev=force.device
        self.rng=np.random.default_rng(seed+100000000)
        self.gen=torch.Generator(device=self.dev).manual_seed(seed)
        if restore is not None:
            self.s=restore['s']
            for k in ['q','p','ce','g']:
                setattr(self,k,restore[k].to(self.dev))
            self.gen.set_state(restore['torch_rng'])
            self.rng.bit_generator.state=restore['np_rng']
            ages=self.s.pop('ages')
            self.ages=ages
            return
        self.q=self.noise()
        self.p=self.noise()
        self.ce,self.g=force(self.q)
        if not torch.isfinite(self.g).all() or not torch.isfinite(self.ce).all():
            raise ArithmeticError('初始损失或梯度异常')
        self.ages={'prior':np.arange(n,dtype=np.int64)}
        self.s=dict(seed=seed,n=n,depth=depth,beta=0.,h=.41,phase='anneal',level=0,hold=0,
                    logw=np.full(n,-math.log(n)),logZ=0.,resamples=0,
                    attempts=0,frozen=0,hard=0,stalls=0,force_steps=1,trace=[],parents=[],
                    hard_logmass=None,hard_anchor=None,angle=None,alarms=[],samples={},entry=None,
                    bank=[])

    def noise(self):
        return torch.randn((self.n,D),device=self.dev,generator=self.gen,dtype=F64)

    def u(self):
        return torch.rand(self.n,device=self.dev,generator=self.gen,dtype=F64)

    def save(self):
        return dict(s={**self.s,'ages':self.ages},torch_rng=self.gen.get_state(),np_rng=self.rng.bit_generator.state,
                    **{name:getattr(self,name).cpu() for name in ('q','p','ce','g')})

    def resample(self,w):
        s=self.s
        parent=systematic(w,self.rng)
        s['parents'].append((len(s['trace']),parent.astype('i4')))
        ix=torch.as_tensor(parent,device=self.dev,dtype=torch.long)
        for k in ('q','ce','g','p'):
            setattr(self,k,getattr(self,k).index_select(0,ix))
        for k in self.ages:self.ages[k]=self.ages[k][parent]
        s['logw']=np.full(self.n,-math.log(self.n))
        s['resamples']+=1

    def record(self,phase,ac,pr,jump,ess_before,nt,delta):
        s=self.s
        ce=self.ce.cpu().numpy()
        w=np.exp(s['logw'])
        fam={k:family(v,w) for k,v in self.ages.items()}
        row=dict(iter=len(s['trace']),phase=phase,level=s['level'],beta=s['beta'],h=s['h'],
                 mean=float(w@ce),low=float(ce.min()),high=float(ce.max()),
                 mass=float(w@(ce<=EPS)),inside=int((ce<=EPS).sum()),
                 ess_before=ess_before,ess=float(1./(w@w)),families=fam,roots=fam['prior'][0],
                 family_ess=fam['prior'][1],ac=ac,prob=pr,rms_jump=jump,max_abs_dH=delta,
                 steps=nt,resamples=s['resamples'],force_steps=s['force_steps'],
                 bridge_bits=-s['logZ']/math.log(2),angle=s['angle'])
        if not np.isfinite([row['mean'],row['bridge_bits'],jump,pr,delta]).all():
            raise FloatingPointError('非有限统计量')
        s['trace'].append(row)
        return row

    def transition(self):
        """仅在完整转移轮边界存档，恢复不跳过随机数。"""
        s=self.s
        if s['phase']=='done':raise RuntimeError('完成后禁止再推进')
        if s['phase']=='hard':return self.hard_move()
        if s['phase']=='anneal':
            if s['level']>=LEVELS:raise ArithmeticError('达到调温层数上限')
            old=s['beta']
            s['beta'],s['logw'],inc=advance(s['logw'],self.ce.cpu().numpy(),old)
            s['logZ']+=inc
            s['hold']=s['hold']+1 if s['beta']==old else 0
            if s['hold']>=80:raise ArithmeticError('抵达逆温度上限仍未达到硬门')
            s['level']+=1
            w=np.exp(s['logw'])
            pre=float(1./(w@w))
            copied=pre<RESAMPLE*self.n
            if copied:self.resample(w)
            length=schedule(s['beta'])
            moves=2*self.depth
            tune=True
            tag='anneal'
        else:
            copied=s['frozen']==0
            pre=float(self.n)
            length=14
            moves=1
            tune=s['frozen']<BURN
            tag='warm' if tune else 'frozen'
        aggregate=[]
        for i in range(moves):
            # 分裂出的副本第一步全刷新动量，以后保留 V9 的 90%。
            retain=0. if (copied and i==0) else RHO
            v=retain*self.p+math.sqrt(1-retain**2)*self.noise()
            h=s['h']*(.85+.30*self.u()[:,None])
            self.q,self.g,self.ce,self.p,stats=leap(
                self.force,self.q,self.g,self.ce,v,s['beta'],h,length,self.u())
            ac,prob,jump,delta,valid=stats.cpu().tolist()
            if not valid or not np.isfinite([ac,prob,jump,delta]).all():
                raise ArithmeticError('HMC 轨迹含非有限数；不将数值错误当拒绝')
            if tune:
                s['h']=min(1.,max(1e-7,s['h']*math.exp(.54*(prob-.79))))
            aggregate.append((ac,prob,jump,delta))
            s['force_steps']+=length
            self.guard()
        ac,pr,sq,_=np.mean(aggregate,axis=0).tolist()
        s['stalls']=s['stalls']+1 if ac==0 or sq<1e-16 else 0
        if s['stalls']>=16:raise ArithmeticError('连续 16 轮无有效移动')
        row=self.record(tag,ac,pr,math.sqrt(sq),pre,moves*length,max(x[3] for x in aggregate))
        if tag=='anneal':
            for mark in MARKS:
                k=f'ce{round(mark*100):02d}'
                if row['mean']<=mark and k not in self.ages:
                    self.ages[k]=np.arange(self.n,dtype=np.int64)
                    s['samples'][k]=dict(theta=(self.q*self.force.scale).float().cpu().numpy().copy(),
                                         logw=s['logw'].copy(),loss=self.ce.cpu().numpy().copy(),
                                         beta=s['beta'],root=self.ages['prior'].copy(),stage=s['level'])
            if row['mass']>=.45 and row['inside']>=self.n//3:
                self.resample(np.exp(s['logw']))
                s.update(phase='frozen',frozen=0,attempts=s['attempts']+1)
        else:
            s['frozen']+=1
            if s['frozen']==BURN:
                s['h']*=.92
                s['entry']=self.q.cpu().clone()
            if s['frozen']>BURN and (s['frozen']-BURN)%32==0:
                # 固定温度、固定基准步长下的等间隔状态，拒绝后的停留也保留。
                s['bank'].append((self.q.cpu().clone(),self.ce.cpu().clone()))
            if s['frozen']>=BURN+FROZEN*self.depth:
                costs=torch.stack([v[1] for v in s['bank']]).numpy()
                ok=costs<=EPS
                mass=float(ok.mean())
                if mass<.25:
                    if s['attempts']>=5:raise ArithmeticError('后窗过门质量反复不足')
                    s['phase']='anneal'
                    s['bank']=[]
                else:
                    # 在真门内软铰链势恰好为零；只需乘指示函数，无额外温度偏向。
                    s['hard_logmass']=math.log(mass)
                    s['logZ']+=s['hard_logmass']
                    norm=float(self.g.norm(dim=1).median().item())
                    s['angle']=min(.12,max(1e-7,1./max(1.,s['beta']*norm)))
                    # 从全部合格的 (留样轮, 槽) 等权系统重采样；窗口间无重采样，家系相同。
                    candidates=np.flatnonzero(ok.ravel())
                    u=self.rng.random()
                    shuffled=self.rng.permutation(candidates)
                    take=shuffled[np.floor((np.arange(self.n)+u)*len(candidates)/self.n).astype(int)]
                    parent=take%self.n
                    self.ages['hard']=np.arange(self.n,dtype=np.int64)
                    for k in self.ages:self.ages[k]=self.ages[k][parent]
                    s['parents'].append((len(s['trace']),parent.astype('i4')))
                    s['resamples']+=1
                    self.q=torch.cat([v[0] for v in s['bank']])[take].to(self.dev)
                    self.ce=torch.as_tensor(costs.ravel()[take],device=self.dev)
                    s['hard_anchor']=dict(loss=costs,mass=mass,take=take,
                        root=self.ages['prior'].copy(),theta=(self.q*self.force.scale).float().cpu().numpy().copy())
                    s['bank']=[]
                    s['phase']='hard'
        return row

    def hard_move(self):
        s=self.s
        angle=s['angle']
        cand=math.cos(angle)*self.q+math.sin(angle)*self.noise()
        loss=self.force.ce(cand)
        if not bool(torch.isfinite(loss).all()):raise ArithmeticError('硬门 CE 非有限')
        ok=loss<=EPS
        jump=float(((cand-self.q).square().mean(1)*ok).mean().sqrt())
        self.q=torch.where(ok[:,None],cand,self.q)
        self.ce=torch.where(ok,loss,self.ce)
        ac=float(ok.double().mean())
        s['hard']+=1
        if s['hard']<=32:s['angle']=min(.25,max(1e-8,angle*math.exp(.6*(ac-.35))))
        row=self.record('hard',ac,ac,jump,float(self.n),1,0.)
        if s['hard']>=HARD:
            s['phase']='done'
        self.guard()
        return row
