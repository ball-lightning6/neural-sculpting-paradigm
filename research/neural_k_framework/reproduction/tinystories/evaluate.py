"""选点冻结后，在同一环境下复测两种方法。先看终点，然后补齐全轨迹。"""
import json
import time
import engine
from paths import ROOT, DATA
from runtime import require_run

import numpy as np
import torch as t

from fit import OUT, DEV, lm, SEEDS, Pace, guarded, inputs, load, to_prior, write
from metrics import probe_inputs, context, test_panel

DECODE = (11,22,33)


def text_samples(model, bpe, prompts, pace):
    samples = {}
    for seed in DECODE:
        batch = engine.generate(model, bpe, prompts, seed, limit=128, temperature=.8, top_k=40)
        samples[seed] = [r["text"] for r in batch]
        pace.poll(True)
    return samples


def read_model(row, seed, rec, model, prior):
    assert rec["code"] == row["code"]
    with np.load(OUT / rec["file"],allow_pickle=False) as w:
        assert seed == w["seed"] and int(w["step"])==rec["step"] and w["train_ce"]==rec["train"]
        assert w["mark"]==row["mark"]
        load(model,prior,w["q"])


def evaluate_one(row, selected, data, probes, offsets, bpe, prompts, guard):
    start = time.perf_counter()
    code = row["code"]
    models = {k:lm.GPT().to(DEV).eval() for k in ["smc"]+list(map(str,SEEDS))}
    smc = models["smc"]
    prior = to_prior(smc)
    with np.load(ROOT / row["src"],allow_pickle=False) as snap:
        q, ces, weights = snap["q"], snap["ce"], np.exp(snap["logw"])
    path = (ROOT / row["src"]).with_suffix(".json")
    preview = json.loads(path.read_bytes()) if path.exists() else None
    if preview:
        assert [v["prefix"] for v in preview["samples"]]==prompts and preview["index"]==row["index"]
    load(smc, prior, q[row["index"]])
    for seed in SEEDS:
        read_model(row, seed, selected[seed], models[str(seed)], prior)
    pace = Pace(guard)
    # 从快照中的白化权重重算一次完整训练 CE，检查参数次序及缩放。
    train = lm.evaluate(smc, data["train"], pace)
    assert abs(train["ce"]-row["ce"])<1e-5, (train,row)
    scores, distances, docs = test_panel(models, data["test"], offsets, pace)
    item = dict(row=row, metrics={}, distances=distances, preview_train=train)
    for name, model in models.items():
        valid = lm.evaluate(model, data["val"], pace)
        ctx = context(model, probes, pace)
        sample = text_samples(model,bpe,prompts,pace)
        if name=="smc":
            if preview:
                assert abs(valid["ce"]-preview["val"]["ce"])<1.e-5
                item["preview_agree"] = sum(x==y["text"] for x,y in zip(sample[11],preview["samples"]))
            ident = dict(train=row["ce"])
        else:
            ident = selected[int(name)]
        item["metrics"][name] = dict(**ident, val=valid, test=scores[name], context=ctx, samples=sample)
    print(code,"测试 CE", [round(v["ce"],5) for v in scores.values()],
          "Top1", [round(v["top1"],5) for v in scores.values()],flush=True)
    # 只作同一个池的敏感性分析，不能把同根的 16 粒当成独立重复。
    pool = []
    for i in range(len(q)):
        if i == row["index"]:
            v = scores["smc"]
        else:
            load(smc,prior,q[i])
            v = lm.evaluate(smc,data["test"],pace)
        pool.append(dict(index=i,weight=float(weights[i]),train=float(ces[i]),test=v["ce"],top1=v["top1"]))
    item["pool"] = pool
    item["timing"] = dict(seconds=time.perf_counter()-start,thermal=guard.info())
    with (OUT / f"stories_{code}.npz").open("xb") as f:
        np.savez(f,lengths=np.diff(offsets), **docs)
    write(OUT / f"panel_{code}.json",item)
    print(code, "已写入",round(time.perf_counter()-start,2),"秒",flush=True)


def assemble(rows, prompts):
    pairs = []
    for row in rows:
        item = json.loads((OUT / f"panel_{row['code']}.json").read_bytes())
        assert item["row"] == row
        def simplify(m):
            return dict(train=m["train"],val=m["val"]["ce"],test=m["test"]["ce"],
                        top1=m["test"]["top1"],samples=m["samples"])
        metrics = item["metrics"]
        adam = {str(s):dict(**simplify(metrics[str(s)]),step=metrics[str(s)]["step"]) for s in SEEDS}
        pairs.append(dict(mark=row["mark"],index=row["index"],stage=row["stage"],
                          smc=simplify(metrics["smc"]),adam=adam))
    write(OUT / "completions.json",dict(prompts=prompts,pairs=pairs))


def main():
    plan = json.loads((OUT / "plan.json").read_bytes())
    choices = {}
    for seed in SEEDS:
        fit = json.loads((OUT / f"fit_{seed}.json").read_bytes())
        assert fit["seed"] == seed
        choices[seed] = {r["code"]:r for r in fit["selected"]}
    with guarded() as guard:
        rows, hashes = inputs()
        assert plan["data"]==hashes and rows==plan["rows"]
        meta = json.loads((DATA / "manifest.json").read_bytes())
        prompts = [p["text"] for p in meta["prompts"]]
        bpe = engine._BPE((DATA / "tokenizer.json").read_bytes(),meta["prompts"])
        with np.load(DATA / "stories.npz",allow_pickle=False) as data:
            datasets = {key:lm.chunks(data,key,DEV) for key in ("train","val","test")}
            probes, offsets = probe_inputs(data,DEV), data["test_offsets"]
        print("计分目标", {k:d[2] for k,d in datasets.items()},"测试故事",len(offsets)-1,flush=True)
        for r in reversed(rows):
            k = r["code"]
            if (OUT / f"panel_{k}.json").exists():
                continue
            selected = {seed:choices[seed][k] for seed in SEEDS}
            evaluate_one(r,selected,datasets,probes,offsets,bpe,prompts,guard)
        assemble(rows,prompts)
        print("评估完成",guard.info())


if __name__ == "__main__":
    require_run()
    main()
