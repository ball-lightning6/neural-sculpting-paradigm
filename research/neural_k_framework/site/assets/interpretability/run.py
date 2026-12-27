"""双参照网络：从原始输入生成 prior、rules、digits 和 votes 四张表。"""
import argparse
from collections import Counter
import csv
import gzip
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path
import random
import struct
import time

import numpy as np
import torch as t
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from logpair import Digits, Ring

SEEDS = (17, 61, 103)


class Audit(TorchDispatchMode):
    """记录实际 ATen 调用；遇到常见的矩阵、内积和卷积算子时停止。"""
    def __init__(self):
        super().__init__()
        self.ops = Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = func._schema.name.split("::")[-1]
        self.ops[name] += 1
        if any(s in name for s in ("matmul", "mm", "linear", "conv", "einsum", "dot",
                                    "attention", "addmv")) or name in ("mv", "mv_", "outer", "ger"):
            raise RuntimeError("不允许的算子: " + name)
        return func(*args, **(kwargs or {}))


def save(path, columns, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(columns.split())
        writer.writerows(rows)


def pace(device, out, start):
    if (out / "STOP").exists():
        raise InterruptedError("收到停止标记")
    if device.type == "cuda":
        t.cuda.synchronize(device)
        # 保留原实验的等时冷却。
        time.sleep(time.perf_counter() - start)


@t.no_grad()
def sample_prior(out, device, count=65536):
    net = Ring(5).to(device).eval()
    x = t.tensor(list(product((-.5,.5), repeat=5)), device=device)
    rng = t.Generator(device=device).manual_seed(280417)

    def run(params):
        z = t.func.functional_call(net, params, (x,))[:, 2]
        # 固定两端为 0，三位局部输入从 000 到 111。
        h = t.func.functional_call(net.banks[0], {"refs": params["banks.0.refs"]}, (x[:16:2],))
        return z, h[:,2,0]

    batched = t.vmap(run)
    tables = []
    start = time.perf_counter()
    for i in range(0, count, 128):
        params = {k:t.empty((min(count-i,128), *v.shape), device=device).uniform_(-.5,.5,generator=rng)
                  for k,v in net.named_parameters()}
        z, h = batched(params)
        if i == 0:
            direct = run({k:v[0] for k,v in params.items()})
            t.testing.assert_close(z[0], direct[0])
            t.testing.assert_close(h[0], direct[1])
        for item in (h,z):
            if not t.isfinite(item).all():
                raise ValueError("初始化输出非有限")
        codes = [np.packbits(val.cpu().numpy() >= 0, axis=1, bitorder="little") for val in (h,z)]
        tables.extend((f"{a:02x}",f"{b:08x}") for a,b in zip(codes[0].ravel(), codes[1].view("<u4").ravel()))
        if i%1024 == 896 or i+128 >= count:
            pace(device,out,start)
            start = time.perf_counter()
    save(out/"prior.csv", "unit_hex ring_hex", tables)
    balanced = [int(b,16) for _,b in tables if int(b,16).bit_count()==16]
    copies = [sum(z in (c, c^0xffffffff) for z in balanced)
              for c in (0xffff0000,0xff00ff00,0xf0f0f0f0,0xcccccccc,0xaaaaaaaa)]
    print("初始化、平衡、各位复制或反相：", len(tables),len(balanced),copies)


def target(x, rule):
    y = alt = x
    for _ in range(2):
        index = (np.roll(y,1,1)<<2) | (y<<1) | np.roll(y,-1,1)
        y = (rule >> index) & 1
        l,r = np.roll(alt,1,1),np.roll(alt,-1,1)
        alt = (l^(alt|r)) if rule==30 else np.where(l,alt^r,alt|r)
    np.testing.assert_array_equal(y,alt)
    return y


def rules(out, device, short=False):
    ids = np.array(random.Random(19071).sample(range(1<<30),128+4096))
    x = (ids[:,None] >> np.arange(29,-1,-1)) & 1
    patterns = np.array(list(product((0,1),repeat=5)))
    seen = np.concatenate([np.roll(x[:128],i,axis=1)[:,:5] for i in range(30)])
    np.testing.assert_array_equal(np.unique(seen,axis=0),patterns)
    rows = []
    for rule in (30,110):
        labels = target(x,rule)
        a = t.tensor(x,device=device,dtype=t.float32)-.5
        b = t.tensor(labels,device=device,dtype=t.float32)
        for seed in SEEDS[:1] if short else SEEDS:
            t.default_generator.manual_seed(seed)
            net = Ring(30).to(device)
            opt = t.optim.AdamW(net.parameters(), lr=.012, weight_decay=0., foreach=False, fused=False)
            rng = t.Generator(device=device).manual_seed(144)
            steps = 2 if short else 400
            for i in range(steps):
                if i%10 == 0:
                    start = time.perf_counter()
                ix = t.randint(128,(32,),generator=rng,device=device)
                opt.zero_grad(set_to_none=True)
                F.binary_cross_entropy_with_logits(net(a[ix]),b[ix]).backward()
                opt.step()
                if i%10 == 9 or i+1 == steps:
                    pace(device,out,start)
            with t.no_grad():
                start = time.perf_counter()
                five = net.on_size(5)
                decisions = five(t.tensor(patterns,device=device,dtype=t.float32)-.5)[:,2] >= 0
                bits = decisions.cpu().numpy()
                mask = sum(int(bit)<<j for j,bit in enumerate(bits))
                boards = 8 if short else 4096
                correct = 0
                for i in range(128,128+boards,128):
                    sl = slice(i, min(i+128,128+boards))
                    correct += int(((net(a[sl])>=0)==b[sl].bool()).all(1).sum())
                pace(device,out,start)
            print(rule,seed,"整串", correct, "/", boards,"局部",int((bits==target(patterns,rule)[:,2]).sum()))
            rows.append((rule,seed,correct,boards,f"{mask:08x}"))
    save(out/"rules.csv","rule seed exact boards center_hex",rows)


def read_mnist(folder):
    arrays, hashes = [], {}
    for split, n in (("train",60000),("t10k",10000)):
        for kind, header, shape in (("images-idx3-ubyte",(2051,n,28,28),(n,28,28)),
                                    ("labels-idx1-ubyte",(2049,n),(n,))):
            path = folder/f"{split}-{kind}"
            data = path.read_bytes() if path.is_file() else gzip.decompress(path.with_suffix(".gz").read_bytes())
            if struct.unpack_from(">"+"I"*len(header),data)!=header:
                raise ValueError(f"错误 IDX 文件头: {path}")
            hashes[path.name] = sha256(data).hexdigest()
            arrays.append(np.frombuffer(data,np.uint8,offset=4*len(header)).copy().reshape(shape))
    x,y,a,b = arrays
    # 原协议以测试优先，再验证、再训练。原数据无跨集合完全重复的图像。
    images = [sha256(v.tobytes()).digest() for v in x]
    used = {sha256(v.tobytes()).digest() for v in a}
    val = [i for i in range(50000,60000) if images[i] not in used]
    used.update(images[i] for i in val)
    train = [i for i in range(50000) if images[i] not in used]
    if len(train)!=50000 or len(val)!=10000:
        raise ValueError("划分与历史 MNIST 不符，请检查原始 IDX")
    return [(x[train],y[train]),(x[val],y[val]),(a,b)], hashes


def pixels(x):
    return x.float()/255.-.5


@t.no_grad()
def predict(net, pair, device, out):
    x,y = pair
    logits = []
    for i,xb in enumerate(x.split(80)):
        if i%8 == 0:
            start = time.perf_counter()
        logits.append(net(pixels(xb)))
        if i%8 == 7 or (i+1)*80>=len(x):
            pace(device,out,start)
    z = t.cat(logits)
    if not t.isfinite(z).all():
        raise ValueError("非有限分数")
    return float(F.cross_entropy(z,y)),z.argmax(1).cpu().numpy()


def fit(mode, seed, data, device, out, short=False):
    x, y = data[0]
    if mode=="shuffle":
        y = y[t.as_tensor(np.random.default_rng(318).permutation(len(y)),device=device)]
    t.default_generator.manual_seed(seed)
    net = Digits(seed).to(device)
    if mode=="frozen":
        for bank in net.banks[:-1]:
            bank.requires_grad_(False)
    opt = t.optim.AdamW([p for p in net.parameters() if p.requires_grad],
                        lr=.005,weight_decay=0.,foreach=False,fused=False)
    rng = np.random.default_rng(seed+41)
    epochs = 1 if short else 6
    steps = epochs*math.ceil(len(y)/80)
    step = 0
    best = math.inf
    for epoch in range(epochs+1):
        if epoch:
            net.train()
            ids = t.as_tensor(rng.permutation(len(y)),device=device)
            for j,ix in enumerate(ids.split(80)):
                if j%8 == 0:
                    start = time.perf_counter()
                step += 1
                opt.param_groups[0]["lr"] = .005*min(step/80.,1)*(.1+.9*(1+math.cos(math.pi*step/steps))/2)
                opt.zero_grad(set_to_none=True)
                F.cross_entropy(net(pixels(x[ix])),y[ix]).backward()
                opt.step()
                if j%8==7 or (j+1)*80>=len(y):
                    pace(device,out,start)
        net.eval()
        ce,_ = predict(net,data[1],device,out)
        if ce < best:
            best,selected = ce,epoch
            saved = {k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        print(mode,seed,epoch,"验证 CE",ce,flush=True)
    net.load_state_dict(saved)
    test_ce,pred = predict(net,data[2],device,out)
    truth = data[2][1].cpu().numpy()
    print("测试",mode,seed,selected,float(np.mean(pred==truth)),test_ce)
    return net,selected,np.bincount(10*truth+pred,minlength=100).reshape(10,10)


def vote_table(net, images, labels):
    """与原始拆票实验一样，另用 NumPy 双精度前向，不更新参数。"""
    layers = [(b.sites.cpu().numpy(),b.refs.detach().cpu().numpy().astype(float),b.doubles)
              for b in net.banks]
    batches = []
    for i in range(0,len(images),32):
        x = images[i:i+32].reshape(-1,784).astype(float)/255.-.5
        for sites,refs,doubles in layers:
            inputs = x[:,sites]
            a,b = [np.log1p(np.abs(inputs-refs[:,j]).sum(-1)) for j in (0,1)]
            x = (b-a).reshape(len(x),-1)
            for _ in range(doubles):
                x += x
        batches.append(x.reshape(-1,10,16))
    votes = np.concatenate(batches)
    rng = np.random.default_rng(420)
    for draw in range(128):
        ids = np.stack([rng.permutation(16) for _ in range(10)])
        totals = votes[:,np.arange(10)[:,None],ids].cumsum(-1)
        yield [draw]+[int((totals[:,:,k-1].argmax(1)==labels).sum()) for k in (1,2,4,8,12,15,16)]


def digits(out,device,folder,short=False):
    if short:
        rng = np.random.default_rng(17)
        pairs = [(rng.integers(0,256,(16,28,28),dtype=np.uint8), np.arange(16)%10) for _ in range(3)]
        hashes = {}
    else:
        pairs,hashes = read_mnist(folder)
    data = [(t.from_numpy(x).to(device),t.as_tensor(y,device=device,dtype=t.long)) for x,y in pairs]
    counts = []
    for mode,seed in ([("full",s) for s in SEEDS]+[("frozen",17),("shuffle",17)]):
        net,epoch,table = fit(mode,seed,data,device,out,short)
        counts.extend([[mode,seed,epoch,i,*row] for i,row in enumerate(table)])
        if mode=="full" and seed==17:
            save(out/"votes.csv","subset k1 k2 k4 k8 k12 k15 k16",vote_table(net,*pairs[2]))
    save(out/"digits.csv","mode seed epoch label "+" ".join(f"p{i}" for i in range(10)),counts)
    return hashes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task",choices=("smoke","prior","rules","digits","all"))
    ap.add_argument("--out", type=Path, required=True, help="结果写入新的目录")
    ap.add_argument("--device", required=True, help="cpu 或 cuda:编号；不自动选卡")
    ap.add_argument("--idx", type=Path, help="包含四份原始 MNIST IDX 的目录，支持 .gz")
    args = ap.parse_args()
    if args.task in ("digits","all") and args.idx is None:
        ap.error("请指定 --idx")
    device = t.device(args.device)
    if device.type=="cuda":
        if device.index is None or device.index >= t.cuda.device_count():
            ap.error("请指定可用 CUDA 设备编号")
        t.cuda.set_device(device)
    elif device.type!="cpu":
        ap.error("只支持 CPU 或 CUDA")
    t.set_num_threads(2)
    args.out.mkdir(parents=True,exist_ok=False)
    audit = Audit()
    start = time.perf_counter()
    smoke = args.task=="smoke"
    hashes = {}
    with audit:
        if args.task in ("smoke","prior","all"):
            sample_prior(args.out,device,8 if smoke else 65536)
        if args.task in ("smoke","rules","all"):
            rules(args.out,device,smoke)
        if args.task in ("smoke","digits","all"):
            hashes = digits(args.out,device,args.idx,smoke)
    info = dict(task=args.task, device=str(device), dtype="float32", torch=str(t.__version__),
                numpy=np.__version__, ops=audit.ops, idx=hashes, seconds=time.perf_counter()-start)
    (args.out/"run.json").write_text(json.dumps(info,indent=2),encoding="utf-8")
    print("完成。小样使用随机像素，不能作正式结果。" if smoke else "完成。")


if __name__=="__main__":
    main()
