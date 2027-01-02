"""本地/云端共用的数值检查、只读报告与原子导出。"""
import hashlib
import json
import math
from pathlib import Path
import os
import time
import zipfile

import numpy as np
import torch

from model import grouped,patches,raw_forward,losses
from sampler import EPS,MARKS


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def put(path,write):
    tmp=path.with_name(path.name+'.part')
    with tmp.open('wb') as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,path)


def dumps(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,default=lambda v:v.item())


def objfile(path,obj):
    put(path,lambda f:f.write((dumps(obj)+'\n').encode()))


def store(path,arrays,compact=False):
    saver=np.savez_compressed if compact else np.savez
    put(path,lambda f:saver(f,**arrays))


def checkpoint(path,tree):
    # 不反序列化 Python 对象：只允许树状 JSON 与数值数组。
    arrays={}
    def cast(v):
        if isinstance(v,np.ndarray) or torch.is_tensor(v):
            key='a'+str(len(arrays))
            arr=v.cpu().numpy() if torch.is_tensor(v) else v
            if arr.dtype.hasobject:raise ValueError('非法断点类型')
            arrays[key]=arr
            return {'$tensor' if torch.is_tensor(v) else '$array':key}
        if isinstance(v,dict):return {k:cast(a) for k,a in v.items()}
        if isinstance(v,(tuple,list)):return [cast(x) for x in v]
        return v
    arrays['header']=np.frombuffer(dumps(cast(tree)).encode(),dtype=np.uint8)
    store(path,arrays)


def restore(path):
    with np.load(path,allow_pickle=False) as z:
        def read(v):
            if isinstance(v,dict):
                if '$array' in v:return z[v['$array']]
                if '$tensor' in v:return torch.from_numpy(z[v['$tensor']])
                return {k:read(a) for k,a in v.items()}
            if isinstance(v,list):return [read(a) for a in v]
            return v
        return read(json.loads(z['header'].tobytes()))


def measures(h):
    a,b=h.flatten(2).double().chunk(2,1)
    mean=a.reshape(len(h),10,50,-1).mean(2)
    dist=mean.square().sum(-1)[:,None]-2*b.bmm(mean.transpose(1,2))
    return (dist.argmin(2)==torch.arange(10,device=b.device).repeat_interleave(50)).double().mean(1)


def kernel_shape(t):
    x=t[:,:100].reshape(-1,4,5,5).double()
    x=x-x.mean((2,3),keepdim=True)
    u=torch.cat([x[:,:,:-1].flatten(2),x[:,:,:,:-1].flatten(2)],2)
    v=torch.cat([x[:,:,1:].flatten(2),x[:,:,:,1:].flatten(2)],2)
    return torch.nn.functional.cosine_similarity(u,v,dim=2).mean(1)


@torch.no_grad()
def evaluate(pool,check):
    s=pool.s
    d=pool.force.data
    n=pool.n
    assert s['phase']=='done'
    theta=(pool.q*pool.force.scale).float()
    # 按实际导出的 FP32 权重，用非分组的原始结构在完整训练集上做独立 FP64 核验。
    x=d['x'].double()
    train=[]
    for i,row in enumerate(theta):
        z=raw_forward(row.double(),x)
        train.append(torch.stack([torch.nn.functional.cross_entropy(z,d['y']),
                                  (z.argmax(1)==d['y']).double().mean()]))
        if i%16==15:
            check()
    ce,fit=torch.stack(train).T
    err=float((ce-pool.ce).abs().max())
    if not torch.isfinite(ce).all() or err>3.e-6 or (pool.ce>EPS).any():
        raise ArithmeticError('与非分组独立卷积核复核不符')
    bad=int((ce>EPS).sum().item())
    obs=patches(d['tx'][d['panel']])
    cent=[]; acc=[]; test_ce=[]; guesses=[]
    for row in theta.split(min(pool.force.lanes,32)):
        cent.append(measures(grouped(row,obs)[1]))
        preds=[];ces=[]
        for xx,yy in zip(d['tx'].split(1000),d['ty'].split(1000)):
            z,_=grouped(row,patches(xx))
            preds.append(z.argmax(2))
            ces.append(losses(z,yy)*len(yy))
        pred=torch.cat(preds,1)
        acc.append((pred==d['ty']).double().mean(1))
        test_ce.append(torch.stack(ces).sum(0)/len(d['ty']))
        guesses.append(pred.byte().cpu().numpy())
        check()
    acc,cent,test_ce=torch.cat(acc),torch.cat(cent),torch.cat(test_ce)
    shape=kernel_shape(theta)
    anchor=s['hard_anchor']
    a0=torch.from_numpy(anchor['theta']).to(theta.device)
    root=s['trace'][-1]
    window=[x for x in s['trace'] if x['phase']=='frozen']
    early,late=np.split(np.array([r['mean'] for r in window]),2)
    acceptance=float(np.mean([r['ac'] for r in window]))
    hard_accept=float(np.mean([r['ac'] for r in s['trace'][-64:]]))
    origins=torch.from_numpy(pool.ages['hard']).long()
    motion=float((pool.q.cpu()-s['entry'][origins]).square().mean().sqrt())
    alerts=[]
    if root['roots']<=1:alerts.append('单初始祖先')
    if root['family_ess']<4:alerts.append('初始家系偏少')
    if root['families']['hard'][1]<n/5:alerts.append('终窗来源集中')
    if acceptance<.45 or acceptance>.995:alerts.append('冻结接受异常')
    if hard_accept<.10 or hard_accept>.92:alerts.append('硬门接受异常')
    if motion<.025:alerts.append('后窗位移小')
    if abs(early.mean()-late.mean())>.0001:alerts.append('后窗CE漂移')
    if bad:alerts.append('串行FP64过门不一致')
    stats=dict(id=s['id'],arm='A' if pool.depth==1 else 'B',n=n,seed=s['seed'],level=s['level'],
               K=-float(s['logZ'])/math.log(2),beta=s['beta'],mean_ce=float(ce.mean()),max_ce=float(ce.max()),
               mean_fit=float(fit.mean()),n_above=bad,err=err,acc=float(acc.mean()),test_ce=float(test_ce.mean()),
               centroid2=float(cent.mean()),neighbor=float(shape.mean()),roots=root['roots'],
               families=root['families'],family_ess=root['family_ess'],mass=anchor['mass'],soft_accept=acceptance,
               hard_accept=hard_accept,window_rms=motion,hard_unique=int(np.unique(theta.cpu().numpy(),axis=0).shape[0]),
               first_half_ce=float(early.mean()),second_half_ce=float(late.mean()),
               start_neighbor=float(kernel_shape(a0).mean()),flags=alerts,seconds=s['seconds'])
    arrays=dict(theta=theta.cpu().numpy(),ce=ce.cpu().numpy(),packed_ce=pool.ce.cpu().numpy(),fit=fit.cpu().numpy(),
                root=pool.ages['prior'],acc=acc.cpu().numpy(),test_ce=test_ce.cpu().numpy(),centroid2=cent.cpu().numpy(),
                neighbor=shape.cpu().numpy(),predictions=np.concatenate(guesses),gate_theta=anchor['theta'],
                bank_ce=anchor['loss'],bank_pick=anchor['take'],entry_theta=(s['entry']*pool.force.scale.cpu()).float().numpy(),
                parent=np.stack([p[1] for p in s['parents']]),parent_at=np.array([p[0] for p in s['parents']]),
                **{'lineage_'+k:v for k,v in pool.ages.items()})
    return stats,arrays


def report(rows,total):
    text=['# MNIST CNN 独立静态池','',f'已完成 {len(rows)}/{total} 池。A 常规，B 加倍移动。完整池逐一列出，未按结果筛选。',
          '样本数不等于独立重复数。K 是有限自适应池的点估计，不能当成绝对真值。准确率为单网络均值。','',
          '|池|档|CE|测试准确率|二层中心判别|核相邻余弦|K (bit)|初始祖先|家系 ESS|硬门前质量|后窗 RMS 位移|提示|',
          '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        text.append('|{id:02d}|{arm}|{mean_ce:.6f}|{acc:.3%}|{centroid2:.3%}|{neighbor:.3f}|{K:.1f}|{roots}|{family_ess:.1f}|{mass:.3f}|{window_rms:.3f}|'.format(**r)+
                    ('、'.join(r['flags']) or '无已设告警')+'|')
    for arm in ['A','B']:
        rr=[r for r in rows if r['arm']==arm]
        if not rr:continue
        text+=['',f'## {arm} 档：{len(rr)} 个独立池'+('（探索）' if len(rr)<4 else '')]
        for k,desc in [('acc','测试准确率'),('centroid2','二层最近中心'),('neighbor','核相邻余弦'),('K','K')]:
            v=np.array([r[k] for r in rr])
            text.append(f'- {desc}：等池均值 {v.mean():.5f}，池间范围 {v.min():.5f} 至 {v.max():.5f}。')
    if any(r['n_above'] for r in rows):text+=['','**逐网络 FP64 复核存在越界；以上对照只能作诊断，必须先复核。**']
    text+=['','二层判别用旧面板，不能算新留出预测。所有测试只在采样完成后执行。新笔迹干预留待结果包回传后单独检验。']
    return '\n'.join(text)+'\n'


def published(out,config):
    rows=[]
    for j in range(config['pools']):
        name=f'pool_{j:02d}'
        f=out/(name+'.json')
        if not f.exists():break
        row=json.loads(f.read_text('utf8'))
        if (row['id']!=j or row['package']!=config['package'] or row['seed']!=config['seeds'][j]
            or sha(out/(name+'.npz'))!=row['sha256'] or sha(out/(name+'.jsonl'))!=row['log_sha256']):
            raise ValueError('已完成池的身份或哈希不符：'+name)
        rows.append(row)
    if len(list(out.glob('pool_*.json')))!=len(rows):raise ValueError('池序号不连续')
    return rows


def publish(out,config,rows):
    put(out/'report.md',lambda f:f.write(report(rows,config['pools']).encode('utf-8')))
    files=['report.md','config.json','status.json','device_test.json']
    for r in rows:
        files.extend(f"pool_{r['id']:02d}."+e for e in ('json','jsonl','npz'))
    def create(f):
        with zipfile.ZipFile(f,'w',allowZip64=True) as z:
            for name in files:
                if (out/name).is_file():
                    z.write(out/name,'results/'+name,compress_type=zipfile.ZIP_STORED if name.endswith('.npz') else zipfile.ZIP_DEFLATED)
    put(out.parent/'MNIST_CNN_results.zip',create)
