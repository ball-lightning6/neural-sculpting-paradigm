"""汇总固定选点下的描述性对照；配对重抽整篇故事，不把粒子当重复。"""
import csv
import json
import numpy as np
from scipy.stats import rankdata, spearmanr

import weight_analysis as wa
from paths import OUT

N_RESAMPLES = 5000


def read(name):
    return json.loads((OUT / name).read_bytes())


def avg(values):
    return float(np.mean(list(values)))


def save_csv(name, items):
    with (OUT / name).open("x",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def paired(doc, keys, metric):
    # 每次先合并重抽到的所有目标，再除以其 token 总数。
    # 抽样只描述故事变化；此处的三次训练和唯一的 SMC 池固定。
    lengths = doc["lengths"].astype(np.float64)
    assert len(lengths)==512 and lengths.sum()==122549
    for k in ["smc"]+keys:
        ce,acc = doc[k].sum(0)/lengths.sum()
        assert abs(ce-metric[k]["test"]["ce"]) < 1e-7 and abs(acc-metric[k]["test"]["top1"])<1e-7
    adam = np.mean([doc[k] for k in keys],axis=0)
    delta = doc["smc"]-adam
    rng = np.random.default_rng(126035)
    counts = rng.multinomial(len(lengths),np.full(len(lengths),1/len(lengths)),size=N_RESAMPLES)
    boot = (counts @ delta) / (counts @ lengths)[:,None]
    low, high = np.quantile(boot,[.025,.975],axis=0)
    return dict(ce_ci_lo=low[0],ce_ci_hi=high[0],top1_ci_lo=low[1],top1_ci_hi=high[1],
                n_lower_ce=int((delta[:,0]<0).sum()),n_stories=len(delta))


def record(model):
    test = model["test"]
    spans = test["spans"]
    return dict(train=model["train"], val=model["val"]["ce"], test=test["ce"],
                gap=test["ce"]-model["train"],top1=test["top1"],gain=model["context"]["gain"],
                entropy=test["entropy"],
                **{f"span{n}":r["hit"]/r["total"] for n,r in spans.items()})


def summary():
    plan = read("plan.json")
    keys = list(map(str,plan["seeds"]))
    rows, individual, pairs, pool = [], [], [], []
    for r in plan["rows"]:
        k = r["code"]
        panel = read(f"panel_{k}.json")
        assert panel["row"]==r
        models = panel["metrics"]
        smc = record(models["smc"])
        adams = {j:record(models[j]) for j in keys}
        nmatch = sum(int(models[j]["matched"]) for j in keys)
        for j in ["smc"]+keys:
            rec = models[j]
            individual.append(dict(mark=r["mark"],model=j,index=r["index"] if j=="smc" else "",
                                   step=r["stage"] if j=="smc" else rec["step"],
                                   matched=rec.get("matched",""),delta=rec.get("delta",""),**record(rec)))
        d = dict(mark=r["mark"],matched=nmatch,stage=r["stage"],index=r["index"],roots=r["roots"],
                 preview_agree=panel.get("preview_agree"),max_err=max(abs(v["train"]-smc["train"]) for v in adams.values()))
        for field,v in smc.items():
            a = [a[field] for a in adams.values()]
            d["smc_"+field] = v
            d["adam_"+field] = avg(a)
            d["min_"+field],d["max_"+field] = min(a),max(a)
            d["diff_"+field] = v-avg(a)
        s = panel["pool"]
        assert len(s)==16 and abs(sum(p["weight"] for p in s)-1)<1e-7
        pool.extend(dict(mark=r["mark"], **p) for p in s)
        for f in ("train","test","top1"):
            d["pool_"+f] = sum(p["weight"]*p[f] for p in s)
            d["pool_min_"+f] = min(p[f] for p in s)
            d["pool_max_"+f] = max(p[f] for p in s)
        assert abs(d["pool_train"]-r["avg"])<1.e-6
        for pair in panel["distances"]:
            pairs.append(dict(mark=r["mark"], **pair))
        for f in ("js","agreement"):
            for cross in (True,False):
                values = [p[f] for p in panel["distances"] if (p["a"]=="smc")==cross]
                assert len(values)==3
                d[("cross_" if cross else "within_")+f] = avg(values)
        with np.load(OUT / f"stories_{k}.npz",allow_pickle=False) as doc:
            d.update(paired(doc,keys,models))
        rows.append(d)
        print(f"{r['mark']:.2f} {nmatch}/3 ΔCE {d['diff_test']:+.5f}, ΔTop1 {100*d['diff_top1']:+.3f} pp, "
              f"跨/内 JS {d['cross_js']:.4f}/{d['within_js']:.4f}, 同猜 {d['cross_agreement']:.2%}/{d['within_agreement']:.2%}")
    save_csv("individual.csv",individual)
    save_csv("distances.csv",pairs)
    save_csv("particles.csv",pool)
    save_csv("summary.csv",rows)
    return rows


def weight_rows(selected):
    wa.torch.set_num_threads(1)
    engine,counts = wa.engine_and_counts()
    frequency = wa.Frequency(counts)
    raw, points = [], {}
    for v in selected:
        code = v["code"]
        with np.load(OUT/v["file"],allow_pickle=False) as d:
            q = d["q"]
            assert d["step"]==v["step"] and d["train_ce"]==v["train"] and d["seed"]==20261224
            wa.validate_q(q,v["file"])
        # 复用 AdamW 的初始化尺度口径：SGD 也由同一种子、同一 GPT 构造函数初始化。
        w = wa.measure(engine,frequency,{"method":"AdamW"},q)
        for name, data in w.layers.items():
            raw.append(dict(code=code,method="SGD",seed=20261224,step=v["step"],
                            matched=v["matched"],layer=name,**data))
        points[code] = w.layers["emb.weight"]
    fields = list(dict.fromkeys(key for r in raw for key in r))
    with (OUT/"sgd_layers.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=fields)
        writer.writeheader()
        writer.writerows(raw)
    return points


def token_agreement(selected):
    # 按 token ID 配对。把训练频率秩的一维线性投影扣掉，区分词频趋势与额外一致性。
    norms = {}
    counts = np.zeros(1408)
    with (OUT/"weight_tokens.csv").open(encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            k = (int(r["code"]),r["seed"] or "smc")
            i = int(r["token"])
            counts[i] = float(r["targets"])
            norms.setdefault(k,np.zeros(1408))[i] = float(r["norm"])
    use = (counts>0) & (np.arange(len(counts))>=3)
    rank = wa.unit_ranks(counts[use])
    values = []
    for rec in selected:
        code = rec["code"]
        with np.load(OUT/rec["file"],allow_pickle=False) as d:
            # 词嵌入为第一组，均值零、标准差 .02；转回模型中的 FP32 权重再求行长。
            w = (d["q"][:1408*128].reshape(1408,128)*float(np.float32(.02))).astype(np.float32)
            norms[code,"sgd"] = np.linalg.norm(w.astype(np.float64),axis=1)
        x = wa.unit_ranks(norms[code,"smc"][use])
        for key in ("sgd","20261224","20261225","20261226"):
            y = wa.unit_ranks(norms[code,key][use])
            u,v = x-rank*(rank@x),y-rank*(rank@y)
            values.append(dict(code=code,against=key,tokens=int(use.sum()),rho=x@y,
                               partial_rho=(u@v)/(np.linalg.norm(u)*np.linalg.norm(v))))
    save_csv("token_agreement.csv",values)


def sgd_summary():
    fit = read("sgd_fit.json")
    emb = weight_rows(fit["selected"])
    token_agreement(fit["selected"])
    smc_emb = {int(r["code"]):r for r in csv.DictReader((OUT/"weight_layers.csv").read_text(encoding="utf-8-sig").splitlines())
               if r["method"]=="SMC" and r["layer"]=="emb.weight"}
    report = []
    for v in fit["selected"]:
        code = v["code"]
        p, q = read(f"panel_{code}.json"), read(f"sgd_panel_{code}.json")
        assert q["row"]==p["row"]
        u = q["metrics"]
        left = p["metrics"]["smc"]
        a,b = record(left),record(u)
        check = min((abs(ce-a["train"]),int(step)) for step,ce in fit["candidates"].items())
        assert check[1]==u["step"] and (check[0]<=.02)==v["matched"]
        with np.load(OUT/f"stories_{code}.npz",allow_pickle=False) as s, np.load(OUT/f"sgd_stories_{code}.npz",allow_pickle=False) as g:
            assert np.array_equal(s["lengths"],g["lengths"])
            ci = paired(dict(lengths=s["lengths"],smc=s["smc"],sgd=g["sgd"]),["sgd"],dict(smc=left,sgd=u))
        d = {r["b"]:r for r in q["distances"]}
        cross = avg(r["js"] for r in p["distances"] if r["a"]=="smc")
        x,y = smc_emb[code],emb[code]
        item = dict(mark=code/100,step=u["step"],matched=v["matched"],delta=v["delta"],
                    js=d["smc"]["js"],js_smc_adam=cross,js_sgd_adam=d["20261224"]["js"],
                    agree=d["smc"]["agreement"],**ci)
        for name,val in (("smc",a),("sgd",b)):
            item.update({name+"_"+k:z for k,z in val.items()})
        for field in ("freq_rho","top8","erank"):
            item["smc_"+field],item["sgd_"+field] = float(x[field]),float(y[field])
        report.append(item)
    save_csv("sgd_summary.csv",report)

def read_csv(file):
    with (OUT/file).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def token_bands():
    counts = np.zeros(1408)
    norms = {}
    for r in read_csv("weight_tokens.csv"):
        i = int(r["token"])
        counts[i] = int(r["targets"])
        key = (int(r["code"]),r["seed"] or "smc")
        if key not in norms:
            norms[key] = np.full(1408,np.nan)
        norms[key][i] = float(r["norm"])
    ok = (np.arange(len(counts))>=3) & (counts>0)
    assert ok.sum()==1205
    freq = counts[ok]
    # 频次并列使用平均秩，边界不拆同频词。每组内独立排序，缩放到 (0,1) 后汇总。
    groups = np.floor((rankdata(freq)-.5)*30/len(freq)).astype(int)
    def within(x):
        u = np.zeros(len(freq))
        for g in np.unique(groups):
            subset = groups==g
            u[subset] = (rankdata(x[subset])-.5)/subset.sum()
        return u
    rows = read_csv("token_agreement.csv")
    for r in rows:
        code,key = int(r["code"]),r["against"]
        if key=="sgd":
            with np.load(OUT/f"sgd_20261224_{code}.npz",allow_pickle=False) as d:
                w = (d["q"][:1408*128].reshape(1408,128)*float(np.float32(.02))).astype(np.float32)
                norms[code,key] = np.linalg.norm(w.astype(np.float64),axis=1)
        x,y = norms[code,"smc"][ok],norms[code,key][ok]
        assert abs(spearmanr(x,y).statistic-float(r["rho"]))<1.e-9
        r["within_freq"] = float(np.corrcoef(within(x),within(y))[0,1])
        if code==335:
            print(key,r)
    with (OUT/"token_bands.csv").open("x",encoding="utf-8-sig",newline="") as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    summary()
    sgd_summary()
    token_bands()
