"""按原有协议补充普通 SGD，复用同一批测试前文、提示、解码种子。"""
import json
import time
import engine
from paths import ROOT, DATA
from runtime import require_run

import numpy as np
import torch as t

from evaluate import read_model, text_samples
from fit import lm, DEV, OUT, SEEDS, guarded, Pace, write, load, to_prior
from metrics import context, probe_inputs, test_panel


def main():
    started = time.perf_counter()
    sgd = json.loads((OUT/"sgd_fit.json").read_bytes())
    selected = {r["code"]:r for r in sgd["selected"]}
    with guarded() as g:
        with np.load(DATA/"stories.npz",allow_pickle=False) as raw:
            ds = {k:lm.chunks(raw,k,DEV) for k in ("train","val","test")}
            probes, offsets = probe_inputs(raw,DEV), raw["test_offsets"]
        meta = json.loads((DATA/"manifest.json").read_bytes())
        prompts = [p["text"] for p in meta["prompts"]]
        bpe = engine._BPE((DATA/"tokenizer.json").read_bytes(),meta["prompts"])
        models = {k:lm.GPT().to(DEV).eval() for k in ["sgd","smc"]+list(map(str,SEEDS))}
        net = models["sgd"]
        prior = to_prior(net)
        for code in sorted(selected):
            dest = OUT / f"sgd_panel_{code}.json"
            if dest.exists():
                continue
            cand = selected[code]
            panel = json.loads((OUT / f"panel_{code}.json").read_bytes())
            row = panel["row"]
            read_model(row,sgd["seed"],cand,net,prior)
            with np.load(ROOT / row["src"],allow_pickle=False) as w:
                load(models["smc"],prior,w["q"][row["index"]].copy())
            for seed in SEEDS:
                read_model(row,seed,panel["metrics"][str(seed)],models[str(seed)],prior)
            pace = Pace(g)
            train = lm.evaluate(net,ds["train"],pace)
            assert abs(cand["train"]-train["ce"])<1e-6
            scores, distances, docs = test_panel(models,ds["test"],offsets,pace)
            for key in panel["metrics"]:
                assert abs(scores[key]["ce"]-panel["metrics"][key]["test"]["ce"])<1e-6
            result = dict(**cand, val=lm.evaluate(net,ds["val"],pace), test=scores["sgd"],
                          context=context(net,probes,pace),samples=text_samples(net,bpe,prompts,pace))
            with (OUT / f"sgd_stories_{code}.npz").open("xb") as f:
                np.savez(f, lengths=np.diff(offsets),sgd=docs["sgd"])
            write(dest,dict(row=row,metrics=result,
                            distances=[d for d in distances if d["a"]=="sgd"]))
            print(code, cand["step"], round(cand["train"],6), "测试",scores["sgd"]["ce"],
                  scores["sgd"]["top1"], "错配",result["context"]["gain"],flush=True)
        write(OUT/"sgd_eval.json",dict(seconds=time.perf_counter()-started,thermal=g.info()))


if __name__ == "__main__":
    require_run()
    main()
