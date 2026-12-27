"""复查 Lights Out 唯一逆序：原测试的配对错题、新留出集、另换训练种子。"""
import time
import math
import numpy as np
import order_run as run
from order_run import o, t

N = 6144
STEPS = 2048
FRESH = 1_000_000
SEEDS = (659, 1701, 1702, 1703, 1704, 1705)


def draw(seed, ids, pos, *, small=False):
    count = 256 if small else FRESH
    # 沿用三档共同的严格筛法；原训练、验证、测试的原始输入均不再使用。
    rng = np.random.default_rng(910000 + seed)
    raw = rng.integers(0, 1 << 25, 512 if small else 1_400_000, dtype=np.uint32)
    raw = raw[~np.isin(raw, np.concatenate(ids))]
    seen = np.unique(o.projected(ids[0],25,pos,10))
    raw = raw[~np.isin(o.projected(raw,25,pos,10),seen)]
    fresh = raw[np.sort(np.unique(raw, return_index=True)[1])[:count]]
    assert fresh.size == count and not np.intersect1d(fresh,np.concatenate(ids)).size
    assert not np.isin(o.projected(fresh,25,pos,10),seen).any()
    return fresh


@t.no_grad()
def errors(net, ids, k, pos, values, guard):
    x = o.bits(ids,25)
    y = o.labels(x,"lights",pos,values,k)
    records = []
    for i in range(0,len(x),8192):
        a,b = [t.as_tensor(z[i:i+8192],dtype=t.float32,device=guard.dev) for z in (x,y)]
        logits = net(a)
        assert t.isfinite(logits).all()
        records.append(((logits>=0) != b.bool()).cpu().numpy())
        guard.poll()
    return np.concatenate(records)


def discord(a,b):
    i = int((a & ~b).sum())
    j = int((~a & b).sum())
    n = i+j
    p = min(1., (2 * sum(math.comb(n,z) for z in range(min(i,j)+1))) / 2**n)
    return dict(n=len(a),wrong=[int(a.sum()),int(b.sum())],both=int((a&b).sum()),
                original_only=i,fixed_only=j,paired_p=p)


def compare(pair):
    z = discord(*(a.any(1) for a in pair))
    z["bit_errors"] = [a.sum(0).tolist() for a in pair]
    z["direct_errors"] = [int(a[:,[10,16,20]].any(1).sum()) for a in pair]
    z["cross_errors"] = [int(a[:,[7,11,13,17]].any(1).sum()) for a in pair]
    return z


def run_pair(seed, graph, guard, pos, values, main_pair, *, small=False):
    start = time.perf_counter()
    n, steps = (64, 2) if small else (N, STEPS)
    ids,x,_,_,_,_ = o.data_for("lights",seed,n,small=small)
    novel = ~np.isin(o.projected(ids[2],25,pos,10),o.projected(ids[0],25,pos,10))
    fresh = draw(seed,ids,pos,small=small)
    assert int(pos[0])==15 and values[0]==0
    out = dict(seed=seed,position=[4,1],value=0,fresh_hash=o.digest(fresh),train_hash=o.digest(ids[0]))
    # 第一组在末步评估，第二组沿用原模型、AdamW 状态及置换流续训。
    extra = [[],[]]
    old = []
    for k in (0,1):
        record = run.experiment("lights","lights",k,seed,n,steps,graph,guard,
                                (ids,x,pos,values,novel,{}),False)
        if k == 0:
            out.update(init=record["init_hash"],order=record["batch_hash"])
        assert out["init"]==record["init_hash"] and out["order"]==record["batch_hash"]
        if not small:
            assert record["train"]["exact"] == 1
        if seed==659:
            main = main_pair[k]
            for f in ("init_hash","batch_hash","train_hash","label_hash","curve","test","train"):
                assert main[f]==record[f],f
            assert o.digest(novel)==main["novel_hash"]
            err = errors(graph.net,ids[2],k,pos,values,guard)
            assert np.array_equal(err[novel].sum(0),np.rint((1-np.array(main["test"]["novel"]["bybit"]))*novel.sum()))
            old.append(err)
        extra[0].append(errors(graph.net,fresh,k,pos,values,guard))
        if seed==659:
            batches = run.schedule(n,seed,2*steps)
            assert o.digest(batches[:steps])==record["batch_hash"]
            tr = [t.as_tensor(z,device=guard.dev,dtype=t.float32)
                  for z in (x[0],o.labels(x[0],"lights",pos,values,k))]
            for i,idx in enumerate(t.as_tensor(batches[steps:],device=guard.dev)):
                graph.step(*tr,idx)
                if i%64==63:
                    run.sync(guard)
            extra[1].append(errors(graph.net,fresh,k,pos,values,guard))
    if seed==659:
        out.update(raw=compare(old),novel=compare([z[novel] for z in old]),
                   original_ids=[ids[2][novel & z.any(1)].tolist() for z in old],
                   **{f"fresh{2*steps}": compare(extra[1])})
    out[f"fresh{steps}"] = compare(extra[0])
    out.update(steps=steps,health=guard.info(),seconds=time.perf_counter()-start)
    return out
