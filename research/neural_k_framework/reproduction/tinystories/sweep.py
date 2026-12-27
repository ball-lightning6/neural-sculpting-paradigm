"""本地展示温度复查：只改解码温度，冻结已选的粒子、步数、提示和随机带。"""
import hashlib
import json
import random
import time
import engine
from paths import ROOT, DATA
from runtime import require_run

import numpy as np
import torch as t

from paths import TEMP
from fit import DEV, lm, SEEDS, OUT, Pace, guarded, load, to_prior, write
from evaluate import DECODE, read_model

TEMPS = ("0.4","0.5","0.6","0.7","0.8")
METHODS = ("smc","sgd",*map(str,SEEDS))
N = 128


@t.no_grad()
def decode(net, bpe, prompts, pace):
    # 合并前向，不合并随机抽取。每个温度按原来的 6 x 40 形状独立重置同一随机带。
    prefix = [bpe.encode(x) for x in prompts]
    sizes = [len(x) for x in prefix]
    w,b = max(sizes),len(prefix)
    assert w+N<=257
    labels = [(temp,seed) for temp in TEMPS for seed in DECODE]
    rngs = [t.Generator(device=DEV).manual_seed(s) for _,s in labels]
    ids = t.zeros((b,w+N),dtype=t.long,device=DEV)
    for i,p in enumerate(prefix):
        ids[i,:len(p)] = t.tensor(p,device=DEV)
    ids = ids.repeat(len(labels),1)
    pos = t.tensor(sizes*len(labels),device=DEV)
    for k in range(N):
        logits = net(ids[:,:w+k],pos-1)
        logits[:,:2] = -t.inf
        vals,idx = logits.topk(40)
        choices = t.cat([t.multinomial((v/float(key[0])).softmax(1),1,generator=g)
                         for v,key,g in zip(vals.split(b),labels,rngs,strict=True)])
        ids.scatter_(1,pos[:,None],idx.gather(1,choices))
        pos += 1
        pace.poll()
    res = {k:{} for k in TEMPS}
    for (temp,seed),chunk in zip(labels,ids.reshape(len(labels),b,-1).tolist(),strict=True):
        texts = []
        for row,n in zip(chunk,sizes,strict=True):
            piece = row[n:n+N]
            if 2 in piece:
                piece = piece[:piece.index(2)]
            texts.append(bpe.decode(piece))
        res[temp][str(seed)] = texts
    return res


def blind(texts,prompts):
    # 三个分卷，每卷 6 个提示各见三个模型一次。组内同模型同前缀同种子，温度逐组打乱。
    rng = random.Random(1260354)
    book = {}
    for block in range(3):
        groups = [(m,p,str(DECODE[(block+i+p)%3])) for i,m in enumerate(METHODS[:3]) for p in range(len(prompts))]
        rng.shuffle(groups)
        lines = []
        for j,(m,p,s) in enumerate(groups,1):
            lab = "XYZ"[block]+str(j).zfill(2)
            order = list(TEMPS)
            rng.shuffle(order)
            book[lab] = dict(name=m,prompt=p,seed=s,order=order)
            lines.append(f"\n{lab} | {prompts[p]}")
            for key,temp in zip("ABCDE",order):
                fragment = " ".join(texts[m][temp][s][p].split()[:60])
                lines.append(key+": "+(fragment or "[EOS]"))
        (TEMP/("blind_"+"XYZ"[block]+".txt")).write_text("\n".join(lines),encoding="utf8")
    write(TEMP/"key.json",book)


def main():
    start = time.perf_counter()
    plan = json.loads((OUT/"plan.json").read_bytes())
    meta = json.loads((DATA/"manifest.json").read_bytes())
    prompts = [p["text"] for p in meta["prompts"]]
    raw = (DATA/"tokenizer.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==plan["data"]["tokenizer.json"]
    bpe = engine._BPE(raw,meta["prompts"])
    with guarded() as guard:
        TEMP.mkdir(exist_ok=True)
        model = lm.GPT().to(DEV).eval()
        prior = to_prior(model)
        for r in reversed(plan["rows"]):
            k = r["code"]
            dest = TEMP/f"sweep_{k}.json"
            if dest.exists():
                continue
            panel = json.loads((OUT/f"panel_{k}.json").read_bytes())
            assert r==panel["row"]
            records = dict(panel["metrics"],sgd=json.loads((OUT/f"sgd_panel_{k}.json").read_bytes())["metrics"])
            texts = {}
            for method in METHODS:
                if method=="smc":
                    with np.load(ROOT / r["src"],allow_pickle=False) as w:
                        assert w["index"]==r["index"] and w["stage"]==r["stage"] and w["ce"][r["index"]]==r["ce"]
                        load(model,prior,w["q"][r["index"]].copy())
                else:
                    read_model(r,SEEDS[0] if method=="sgd" else int(method),records[method],model,prior)
                pace = Pace(guard)
                result = decode(model,bpe,prompts,pace)
                pace.poll(True)
                if result["0.8"]!=records[method]["samples"]:
                    print("复现检查：回到原来的六提示批量",k,method,flush=True)
                    for temp in TEMPS:
                        for seed in DECODE:
                            generated = engine.generate(model,bpe,prompts,seed,limit=N,temperature=float(temp),top_k=40)
                            result[temp][str(seed)] = [o["text"] for o in generated]
                            pace.poll(True)
                assert result["0.8"]==records[method]["samples"]
                texts[method] = result
            write(dest,texts)
            if k==335:
                blind(texts,prompts)
            print(k,"450 条，原始 0.8 全部一致",round(time.perf_counter()-start,1),"秒",flush=True)
        write(TEMP/"timing.json",dict(secs=time.perf_counter()-start,thermal=guard.info(),
            gpu=t.cuda.get_device_name(DEV),torch=str(t.__version__),temps=TEMPS,decode=DECODE,
            top_k=40,limit=N,dtype="FP32",prompts=prompts))


if __name__ == "__main__":
    require_run()
    main()
