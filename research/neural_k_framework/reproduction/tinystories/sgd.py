"""单条无动量、无权重衰减的 SGD 对照；保留相同的初始化、批次、梯度裁剪和配对规则。"""
import json
import math
import time

import numpy as np
import torch as t
from torch.nn import functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters, clip_grad_norm_

from runtime import require_run
from fit import DATA, lm, DEV, OUT, TOL, guarded, Pace, write, to_prior, inputs

SEED = 20261224
EPOCHS = 10
BUDGET = 554*EPOCHS
PILOT = 192
RATES = (.03, .1, .3, .8)


def path(peak, data, pace, stop):
    x, y, n = data
    t.default_generator.manual_seed(SEED)
    net = lm.GPT().to(DEV).train()
    opt = t.optim.SGD(net.parameters(), lr=peak, momentum=0., weight_decay=0.)
    shuffle = np.random.default_rng(SEED)
    yield 0,net,0.,0.
    for epoch in range(EPOCHS):
        order = t.tensor(shuffle.permutation(len(x)),device=DEV)
        for j, ids in enumerate(order.split(lm.BS)):
            step = epoch*554+j+1
            # 45 步预热，随后在预定 10 个 epoch 内余弦衰减，末端为峰值的 5%。
            lr = peak*min(1.,step/45)*(.05+.475*(1+math.cos(math.pi*(step-1)/BUDGET)))
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            z = net(x.index_select(0,ids))
            loss = F.cross_entropy(z.flatten(0,1),y.index_select(0,ids).flatten(),ignore_index=0)
            loss.backward()
            norm = clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            pace.poll()
            yield step,net,float(loss.detach()),float(norm)
            if step==stop:
                return


def run(g):
    t0 = time.perf_counter()
    rows, hashes = inputs()
    plan = json.loads((OUT/"plan.json").read_bytes())
    assert plan["data"] == hashes and plan["rows"] == rows
    if (OUT/"sgd_plan.json").exists():
        raise FileExistsError("已存在 SGD 计划，不覆盖")
    with np.load(DATA/"stories.npz",allow_pickle=False) as data:
        train = lm.chunks(data,"train",DEV)
    assert train[2]==1_000_000 and math.ceil(len(train[0])/lm.BS)==554
    pilots = []
    pace = Pace(g)
    for lr in RATES:
        for step,model,_,_ in path(lr,train,pace,PILOT):
            pass
        ce = lm.evaluate(model.eval(),train,pace)["ce"]
        pilots.append(dict(lr=lr,ce=ce))
        print("SGD 短测",lr,ce,flush=True)
    peak = min(pilots,key=lambda r:r["ce"])["lr"]
    meta = dict(seed=SEED,device=DEV,gpu=t.cuda.get_device_name(DEV),torch=str(t.__version__),
                data=hashes,peak=peak,pilots=pilots,pilot_steps=PILOT,epochs=EPOCHS,
                batch=lm.BS,clip=1.,momentum=0.,weight_decay=0.,tolerance=TOL)
    write(OUT/"sgd_plan.json",meta)
    probe = lm.GPT().to(DEV).eval()
    mu,scale = [v.cpu() for v in to_prior(probe)]
    cache, measures, best = {}, {}, {}

    def score(step):
        if step not in measures:
            w = cache[step]
            vector_to_parameters(w.to(DEV),probe.parameters())
            ce = lm.evaluate(probe,train,pace)["ce"]
            assert math.isfinite(ce)
            measures[step] = ce
            for r in rows:
                k,err = r["code"],abs(ce-r["ce"])
                if k not in best or (err,step)<best[k][:2]:
                    best[k] = (err,step,w)
        return measures[step]

    left, clipped = 0, 0
    for step,model,_,norm in path(peak,train,pace,BUDGET):
        clipped += int(norm>1.)
        cache[step] = parameters_to_vector(model.parameters()).detach().cpu()
        if step==0:
            first = score(0)
            assert abs(first-json.loads((OUT/f"fit_{SEED}.json").read_bytes())["candidates"]["0"])<1.e-6
            continue
        if step-left < (64 if step<=256 else 128) and step%554:
            continue
        ce = score(step)
        print("SGD",step,"全量训练 CE",round(ce,6),"测量次数",len(measures),flush=True)
        for r in rows:
            a,b,target = left,step,r["ce"]
            if (score(a)-target)*(ce-target)>=0:
                continue
            while b-a>1:
                mid = (a+b)//2
                if (score(a)-target)*(score(mid)-target)<=0:
                    b=mid
                else:
                    a=mid
        if ce<=rows[-1]["ce"]:
            break
        left = step
        cache.clear()
    selected = []
    for r in rows:
        k = r["code"]
        err,idx,w = best[k]
        q = (w.double()-mu)/scale
        assert t.equal((mu+q*scale).float(),w)
        name = f"sgd_{SEED}_{k}.npz"
        with (OUT / name).open("xb") as f:
            np.savez(f, q=q.numpy(), step=idx, train_ce=measures[idx], mark=r["mark"], seed=SEED)
        selected.append(dict(code=k,step=idx,train=measures[idx],delta=measures[idx]-r["ce"],
                             matched=err<=TOL,file=name))
    write(OUT/"sgd_fit.json",dict(**meta,selected=selected,candidates=measures,steps=step,
                                    clipped=clipped,seconds=time.perf_counter()-t0,thermal=g.info()))
    print("SGD 已冻结",[(v["code"],v["step"],round(v["delta"],6)) for v in selected],flush=True)


if __name__ == "__main__":
    require_run()
    with guarded() as guard:
        run(guard)
