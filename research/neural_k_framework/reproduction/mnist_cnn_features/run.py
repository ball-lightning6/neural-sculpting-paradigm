"""AutoDL 一键入口。每个独立池结束后发布结果。"""
import argparse
import gc
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import torch

import deliver as io
import model
import sampler as sm

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'results'
N=256
POOLS=24
SEEDS=[2027010210+1009*i for i in range(POOLS)]


def gpu_status():
    cmd=['nvidia-smi','--query-gpu=uuid,name,temperature.gpu,memory.used,memory.total,utilization.gpu',
         '--format=csv,noheader,nounits']
    lines=subprocess.check_output(cmd,text=True,timeout=7).strip().splitlines()
    rows=[[x.strip() for x in line.split(',')] for line in lines]
    uid=str(getattr(torch.cuda.get_device_properties(0),'uuid','')).lower().removeprefix('gpu-')
    match=[r for r in rows if uid and r[0].lower().removeprefix('gpu-')==uid]
    if len(match)==1:rows=match
    if len(rows)!=1 or '5090' not in rows[0][1]:raise RuntimeError('无法唯一识别 5090 温度')
    _,name,temp,used,total,util=rows[0]
    return dict(name=name,core=int(temp),used_mb=used,total_mb=total,util=util)


class Stop(Exception):
    pass


class Watch:
    def __init__(self,out,limit):
        self.out=out
        self.limit=limit
        self.base=0.
        self.start=time.monotonic()
        self.last=-1e9
        self.requested=''
        self.health={}
        self.peak=0

    def elapsed(self):
        return self.base+time.monotonic()-self.start

    def interrupt(self,*args):
        self.requested='收到中断'

    def check(self,force=False):
        if self.requested:raise Stop(self.requested)
        if self.elapsed()>=self.limit:raise Stop('已到累计预算，提高 HOURS 后可继续')
        now=time.monotonic()
        if force or now-self.last>=4:
            if (ROOT/'STOP').exists() or (self.out/'STOP').exists():raise Stop('收到 STOP')
            try:self.health=gpu_status()
            except Exception as e:raise Stop('温度读取失败：'+str(e)[:130]) from e
            self.peak=max(self.peak,self.health['core'])
            if not 0<self.health['core']<78:raise Stop('温度触发保护')
            self.last=now


def manifest():
    hashes=json.loads((ROOT/'SHA256.json').read_text('utf8'))
    if not hashes or not all(io.sha(ROOT/name)==v for name,v in hashes.items()):
        raise ValueError('数据或采样代码已变动。请重新解压原包，不与旧结果混用。')
    return io.sha(ROOT/'SHA256.json')


def preflight():
    digest=manifest()
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('请使用只有一张可见 RTX 5090 的 CUDA PyTorch 环境，不回落到 CPU。')
    dev=torch.device('cuda:0')
    torch.cuda.set_device(dev)
    gpu=torch.cuda.get_device_name(0)
    if '5090' not in gpu:raise RuntimeError('本包仅供 RTX 5090。')
    if torch.cuda.mem_get_info()[0]<5*2**30 or shutil.disk_usage(ROOT).free<2*2**30:
        raise RuntimeError('需至少 5 GiB 空闲显存、2 GiB 空闲磁盘。')
    if os.getenv('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE')=='1':raise RuntimeError('请先关闭强制 TF32')
    model.configure()
    return dev,dict(package=digest,gpu=gpu,python=sys.version.split()[0],torch=str(torch.__version__),
                    cuda=torch.version.cuda,numpy=np.__version__,cudnn=torch.backends.cudnn.version(),
                    particles=N,pools=POOLS,seeds=SEEDS,depth=[1+i%2 for i in range(POOLS)],
                    eps=sm.EPS,cess=sm.CESS,resample=sm.RESAMPLE,rho=sm.RHO,
                    burn=sm.BURN,frozen=sm.FROZEN,hard=sm.HARD,precision='fp32 network; fp64 q, p, CE and weights')


def reversal(force):
    gen=torch.Generator(device=force.device).manual_seed(7177717)
    q,v=[torch.randn(force.lanes,model.D,generator=gen,device=force.device,dtype=torch.float64) for _ in range(2)]
    loss,g=force(q)
    t=torch.full((force.lanes,1),.04,dtype=q.dtype,device=q.device)
    u,w,ce,grad=sm.path(force,q,g,loss,v,2.,t,4)
    a,b,_,_=sm.path(force,u,grad,ce,-w,2.,t,4)
    err=float(torch.maximum((a-q).abs().max(),(b+v).abs().max()))
    if not math.isfinite(err) or err>5e-4:raise ArithmeticError(f'正反检查异常 {err}')
    return err


def choose(data,watch,lanes,graph,existing):
    # 独立的测试带只看数值误差和吞吐。不按后验表现挑选并行批次。
    options=[existing['lanes']] if existing else ([lanes] if lanes else [16,32,64])
    modes=[existing['graph']] if existing else ([True,False] if graph else [False])
    tests=[]
    for capture in modes:
        best=None
        for b in options:
            watch.check(True)
            try:
                f=model.Force(data,b,capture)
                record=f.test()
                record.update(reverse=reversal(f),ms=f.speed())
                tests.append(record)
                print('启动核验',record,flush=True)
                if best is None or record['ms']<best['ms']:best=record
                del f
            except (RuntimeError,ArithmeticError) as e:
                if existing:raise
                tests.append(dict(lanes=b,graph=capture,error=str(e)[:240]))
                print('候选不可用',tests[-1],flush=True)
            gc.collect()
            torch.cuda.empty_cache()
        if best is not None:
            f=model.Force(data,best['lanes'],capture)
            f.test()
            return f,dict(tests=tests,selected=best)
    raise RuntimeError('启动检查未通过；不启动正式任务')


def status(out,cfg,watch,rows,pool,phase,note=''):
    snap=pool.s['trace'][-1] if pool and pool.s['trace'] else {}
    message=dict(status=phase,completed=len(rows),target=cfg['pools'],seconds=watch.elapsed(),
                 budget_seconds=watch.limit,health=watch.health,peak=watch.peak,updated=time.time(),
                 latest=snap,note=note,pool=pool.s['id'] if pool else None,
                 arm=('A' if pool.depth==1 else 'B') if pool else None)
    io.objfile(out/'status.json',message)
    text=f"[{phase}] 已完成 {len(rows)}/{cfg['pools']} | 累计 {watch.elapsed()/60:.1f} 分钟"
    if snap:
        text+=(f" | 池 {pool.s['id']:02} {message['arm']} {snap['phase']} #{snap['iter']} | "
               f"CE {snap['mean']:.6f} | β {snap['beta']:.5g} | 接受 {snap['ac']:.2f}"
               f" | 祖先 {snap['roots']} | 入门 {snap['inside']}/{pool.n}")
    print(text+' '+note,flush=True)


def save_state(out,cfg,pool,watch):
    name=out/'checkpoint.npz'
    if name.exists():os.replace(name,out/'previous.npz')
    io.checkpoint(name,dict(package=cfg['package'],elapsed=watch.elapsed(),state=pool.save()))


def resume(out,cfg,index):
    fail=[]
    for name in ['checkpoint.npz','previous.npz']:
        if not (out/name).is_file():continue
        try:
            rec=io.restore(out/name)
            assert rec['package']==cfg['package']
            st=rec['state']['s']
            if st['id']<index:continue
            assert (st['id'],st['seed'],st['n'],st['depth'])==(index,cfg['seeds'][index],cfg['particles'],cfg['depth'][index])
            return rec
        except Exception as e:fail.append(f'{name}: {e}')
    if fail:raise RuntimeError('断点不匹配或已损坏：'+str(fail))
    return None


def commit(out,config,pool,watch):
    s=pool.s
    record,arrays=io.evaluate(pool,watch.check)
    watch.check(True)
    n=f"pool_{s['id']:02}"
    soft=out/'soft'
    soft.mkdir(exist_ok=True)
    # 软档不伪装成低损失硬门样本，另存到持久盘。
    for label,values in s['samples'].items():
        io.store(soft/f'{n}_{label}.npz',values,compact=True)
    io.store(out/(n+'.npz'),arrays,compact=True)
    io.put(out/(n+'.jsonl'),lambda f:f.write(''.join(io.dumps(r)+'\n' for r in s['trace']).encode()))
    record.update(sha256=io.sha(out/(n+'.npz')),log_sha256=io.sha(out/(n+'.jsonl')),
                  package=config['package'],total_seconds=watch.elapsed(),peak_core=watch.peak)
    io.objfile(out/(n+'.json'),record)
    return record

def execute(out,config,data,force,watch):
    rows=io.published(out,config)
    idx=len(rows)
    pool=None
    current=resume(out,config,idx) if idx<config['pools'] else None
    last_time=float(rows[-1]['total_seconds']) if rows else 0.
    if (out/'status.json').exists():
        last_time=max(last_time,float(json.loads((out/'status.json').read_text('utf8'))['seconds']))
    watch.base=max(last_time,float(current['elapsed']) if current else 0.)
    if idx==config['pools']:
        status(out,config,watch,rows,None,'done','已全部完成，未重复派发。')
        io.publish(out,config,rows)
        return
    try:
        for i in range(idx,config['pools']):
            watch.check(True)
            depth=config['depth'][i]
            # 一整轮是可提交边界；停止标志在轮间读取，绝不保存一半的状态。
            pool=sm.Pool(force,config['particles'],config['seeds'][i],depth,lambda:None,
                         restore=current['state'] if current else None)
            s=pool.s
            if current is None:s.update(id=i,seconds=0.)
            current=None
            start=watch.elapsed()-s['seconds']
            status(out,config,watch,rows,pool,'running',f"随机带 {s['seed']}，移动预算 ×{depth}")
            save_state(out,config,pool,watch)
            last_save=last_log=watch.elapsed()
            while s['phase']!='done':
                watch.check()
                old=s['phase']
                trace=pool.transition()
                now=watch.elapsed()
                s['seconds']=now-start
                if now-last_save>=60 or s['phase']!=old:
                    save_state(out,config,pool,watch)
                    last_save=now
                if now-last_log>=25 or s['phase']!=old or trace['iter'] in (0,9,29):
                    status(out,config,watch,rows,pool,'running')
                    last_log=now
            status(out,config,watch,rows,pool,'verify','核对全部权重，未用测试数据选模')
            rec=commit(out,config,pool,watch)
            rows.append(rec)
            pool=None
            status(out,config,watch,rows,None,'saved',f"已保存 {rec['id']:02} | 训练 CE {rec['mean_ce']:.6f} | "
                   f"准确率 {rec['acc']:.3%} | 二层 {rec['centroid2']:.3%} | "+'；'.join(rec['flags']))
            io.publish(out,config,rows)
            if rec['n_above']>0:
                print('注意：原始串行网络存在极小边界差异，全部原样保留，汇总标记为待复核。',flush=True)
        status(out,config,watch,rows,None,'done','已完成；请下载结果并手动关机。')
    except Stop as e:
        if pool is not None:save_state(out,config,pool,watch)
        status(out,config,watch,rows,pool,'paused',str(e))
    except (Exception,KeyboardInterrupt):
        io.put(out/'error.txt',lambda f:f.write(traceback.format_exc().encode('utf8')))
        status(out,config,watch,rows,pool,'error','未提交当前不完整的一轮，保留上次断点。')
        raise
    finally:
        io.publish(out,config,rows)


def main():
    import fcntl
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hours',type=float,default=8.,help='累计软预算，不含完整打包和停机')
    parser.add_argument('--lanes',type=int,choices=[0,8,16,32,64],default=0)
    parser.add_argument('--eager',action='store_true')
    args=parser.parse_args()
    if not 0<args.hours<1e4:raise ValueError('小时数必须为正常正数')
    OUT.mkdir(exist_ok=True)
    with (OUT/'RUNNING.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('本目录已在运行，不重复启动。')
        dev,base=preflight()
        watch=Watch(OUT,args.hours*3600)
        old=signal.signal(signal.SIGINT,watch.interrupt)
        try:
            check=OUT/'config.json'
            existing=json.loads(check.read_text(encoding='utf-8')) if check.exists() else None
            if existing:
                if any(existing[k]!=v for k,v in base.items()):raise ValueError('恢复环境或程序变动，拒绝混合结果')
            elif list(OUT.glob('pool_*')) or (OUT/'checkpoint.npz').exists():
                raise RuntimeError('存在没有配置的旧结果，不自动覆盖')
            watch.check(True)
            data=model.load(dev)
            fn,tests=choose(data,watch,args.lanes,not args.eager,existing)
            cfg={**base,'lanes':fn.lanes,'graph':fn.graph is not None}
            if existing:
                if existing!=cfg:raise RuntimeError('并行度或计算图模式变化')
            else:
                io.objfile(OUT/'device_test.json',tests)
                io.objfile(check,cfg)
            print(f"正式池 {POOLS} × {N}；并行 {fn.lanes}，{fn.mode}。预算累计 {args.hours:g} 小时。",flush=True)
            execute(OUT,cfg,data,fn,watch)
        except Stop as e:
            print('启动前暂停：',str(e),flush=True)
        finally:
            signal.signal(signal.SIGINT,old)


if __name__=='__main__':
    main()
