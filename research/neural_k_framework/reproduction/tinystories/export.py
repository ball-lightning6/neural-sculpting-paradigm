"""只写新工作目录，保留原配对表字段、逐篇总量、词元秩和可选盲评汇总。"""
import argparse
import csv
import json
import math
from decimal import Decimal
from statistics import mean

import numpy as np
from paths import TEMP, OUT, TABLES

ADAM = ("20261224", "20261225", "20261226")
MODELS = ("smc", "sgd", *ADAM)
TEMPS = ("0.4", "0.5", "0.6", "0.7", "0.8")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(name, rows):
    with (TABLES / name).open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

TRAIN_SEEDS = ("20261224", "20261225", "20261226")
DECODE_SEEDS = ("11", "22", "33")
TOLERANCE = Decimal("0.02")


def check_model(model, label, count):
    for key in ("train", "val", "test", "top1"):
        value = model.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{label} 的 {key} 不是有效的非负数")
    if model["top1"] > 1:
        raise ValueError(f"{label} 的 top1 应为独立测试正确率比例")
    for seed in DECODE_SEEDS:
        texts = model["samples"].get(seed)
        if not isinstance(texts, list) or len(texts) != count or not all(isinstance(t, str) for t in texts):
            raise ValueError(f"{label} 解码种子 {seed} 应有 {count} 条对应提示的原文")


def render(data):
    prompts = data["prompts"]
    if not isinstance(prompts, list) or not prompts or not all(isinstance(p, str) for p in prompts):
        raise ValueError("prompts 应为非空字符串列表")

    pairs = []
    choices = (("sgd",) if "sgd" in data["pairs"][0] else ()) + TRAIN_SEEDS
    for pair in sorted(data["pairs"], key=lambda p: p["mark"]):
        mark = pair["mark"]
        if not math.isfinite(mark) or (pairs and mark == pairs[-1]["mark"]):
            raise ValueError(f"档位无效或重复：{mark}")
        smc = pair["smc"]
        check_model(smc, f"{mark} 档 SMC", len(prompts))
        controls = {}
        for seed in choices:
            model = pair["sgd"] if seed=="sgd" else pair["adam"][seed]
            label = "SGD" if seed=="sgd" else f"AdamW {seed}"
            check_model(model, f"{mark} 档 {label}", len(prompts))
            if type(model.get("step")) is not int or model["step"] < 0:
                raise ValueError(f"{mark} 档 {label} 的训练步数无效")
            # 比较两侧实测值，不拿档位代替粒子 CE；避免浮点减法把恰好 0.02 判为超差。
            gap = abs(Decimal(str(model["train"])) - Decimal(str(smc["train"])))
            controls[seed] = dict(model, gap=float(gap), over=gap > TOLERANCE)
        pairs.append(dict(mark=mark, stage=pair["stage"], index=pair["index"], smc=smc, controls=controls))
    if not pairs:
        raise ValueError("没有可对照的档位")

    page = dict(prompts=prompts, pairs=pairs, trainSeeds=choices, decodeSeeds=DECODE_SEEDS,
                tolerance=float(TOLERANCE))
    return page


def read(path):
    return json.loads(path.read_bytes())

def review():
    keys = read(TEMP/"key.json")
    ballots = dict(line.split() for line in (TEMP/"ballots.txt").read_text().splitlines())
    samples = read(TEMP/"sweep_335.json")
    assert len(keys)==54 and keys.keys()==ballots.keys()
    assert len({(v["name"],v["seed"],v["prompt"]) for v in keys.values()})==54
    results = []
    for label, rec in keys.items():
        assert sorted(ballots[label])==list("ABCDE") and set(rec["order"])==set(TEMPS)
        for letter,temp in zip("ABCDE",rec["order"]):
            txt = samples[rec["name"]][temp][rec["seed"]][rec["prompt"]]
            words = txt.split()[:60]
            tris = list(zip(words,words[1:],words[2:]))
            results.append(dict(group=label,display=letter,method=rec["name"],
                seed=rec["seed"],prompt=rec["prompt"]+1,temperature=temp,
                rank=1+ballots[label].index(letter),trigrams=len(tris),
                repeated=len(tris)-len(set(tris)),text=txt))
    return results


def samples():
    data=read(OUT/"completions.json")
    for pair in data["pairs"]:
        code = round(100*pair["mark"])
        m = read(OUT/f"sgd_panel_{code}.json")["metrics"]
        pair["sgd"]=dict(step=m["step"],train=m["train"],val=m["val"]["ce"],
                         test=m["test"]["ce"],top1=m["test"]["top1"],samples=m["samples"])
    content = render(data)
    content["decodeSeeds"] = list(DECODE_SEEDS)
    assert len(content["pairs"])==13 and content["decodeSeeds"]==["11","22","33"]
    count = 0
    for pair in content["pairs"]:
        sweep = read(TEMP/f"sweep_{round(pair['mark']*100)}.json")
        for name,model in dict(smc=pair["smc"],**pair["controls"]).items():
            assert model["samples"]==sweep[name]["0.8"] and set(sweep[name])==set(TEMPS)
            for temp in TEMPS:
                check_model(dict(model,samples=sweep[name][temp]),name,6)
                count += 18
            model["samples"] = sweep[name]
    assert count == 5850
    with (TABLES / "samples.json").open("x", encoding="utf8") as f:
        json.dump(content, f, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return content


def performance(data):
    summary = {float(r["mark"]): r for r in read_csv(OUT / "summary.csv")}
    sgd = {float(r["mark"]): r for r in read_csv(OUT / "sgd_summary.csv")}
    individual = {(float(r["mark"]), r["model"]): r for r in read_csv(OUT / "individual.csv")}
    rows, matched = [], {}
    for pair in reversed(data["pairs"]):
        mark = pair["mark"]
        code = round(mark * 100)
        s, g = summary[mark], sgd[mark]
        panel = json.loads((OUT / f"panel_{code}.json").read_bytes())
        control = json.loads((OUT / f"sgd_panel_{code}.json").read_bytes())
        assert panel["row"] == control["row"]
        assert (int(s["stage"]), int(s["index"])) == (pair["stage"], pair["index"])
        metrics = dict(panel["metrics"], sgd=control["metrics"])
        distances = {r["b"]: r for r in panel["distances"] if r["a"] == "smc"}
        distances["sgd"], = [r for r in control["distances"] if r["b"] == "smc"]
        for name in MODELS:
            src = g if name == "sgd" else individual[mark, name]
            prefix = "sgd_" if name == "sgd" else ""
            m = metrics[name]
            ctx = m["context"]
            assert ctx["stories"] == 512
            scores = {k: src[prefix + k] for k in ("train", "val", "test", "top1", "gain")}
            assert float(scores["gain"]) == ctx["gain"]
            if name == "smc":
                assert all(v == s["smc_" + k] == g["smc_" + k] for k, v in scores.items())
            else:
                matched[code, name] = src["matched"]
            dist = distances.get(name, {})
            rows.append(dict(mark=f"{mark:.2f}", model=name, step=src["step"], index=src.get("index", ""),
                             roots=s["roots"] if name == "smc" else "",
                             pool_train=s["pool_train"] if name == "smc" else "",
                             matched=src["matched"], **scores, correct=ctx["correct"], swapped=ctx["swapped"],
                             agree_smc=dist.get("agreement", ""), js_smc=dist.get("js", "")))
        assert sum(matched[code, k] == "True" for k in ADAM) == int(s["matched"])
        for k in scores:
            avg = mean(float(individual[mark, a][k]) for a in ADAM)
            assert abs(avg - float(s["adam_" + k])) < 1e-12
    write_csv("performance.csv", rows)
    bands = read_csv(OUT / "token_bands.csv")
    for r in bands:
        r["matched"] = matched[int(r["code"]), r["against"]]
    write_csv("token_bands.csv", bands)


def story_totals():
    with np.load(OUT / "stories_335.npz") as a, np.load(OUT / "sgd_stories_335.npz") as b:
        assert np.array_equal(a["lengths"], b["lengths"])
        totals = {k: (b if k == "sgd" else a)[k] for k in MODELS}
        rows = []
        for i, n in enumerate(a["lengths"]):
            row = dict(story=i + 1, targets=n)
            for k, v in totals.items():
                row["nll_" + k], row["hits_" + k] = v[i, 0], int(v[i, 1])
            rows.append(row)
    write_csv("stories_335.csv", rows)


def ranks(x):
    _, indices, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts - 1) / 2)[indices]


def token_ranks():
    freq, norms = {}, {}
    for r in read_csv(OUT / "weight_tokens.csv"):
        token, targets = int(r["token"]), int(r["targets"])
        assert freq.setdefault(token, targets) == targets
        key = int(r["code"]), r["seed"] or "smc"
        norms.setdefault(key, {})[token] = float(r["norm"])
    ids = sorted(i for i, n in freq.items() if i >= 3 and n > 0)
    assert len(ids) == 1205
    rows = []
    for code in sorted({c for c, _ in norms}, reverse=True):
        # 沿用原表的尺度和精度：还原 FP32 共享嵌入，再用 FP64 求行长。
        with np.load(OUT / f"sgd_20261224_{code}.npz", allow_pickle=False) as d:
            emb = d["q"][:1408 * 128].reshape(1408, 128)
            w = (emb * float(np.float32(.02))).astype(np.float32)
            lengths = np.linalg.norm(w[ids].astype(np.float64), axis=1)
        by_model = {k: ranks(lengths if k == "sgd" else [norms[code, k][i] for i in ids])
                    for k in MODELS}
        for j, i in enumerate(ids):
            rows.append(dict(code=code, token=i, targets=freq[i],
                             **{k: f"{v[j]:g}" for k, v in by_model.items()}))
    write_csv("token_ranks.csv", rows)


def temperature(data):
    keys = json.loads((TEMP / "key.json").read_bytes())
    ballots = dict(line.split() for line in (TEMP / "ballots.txt").read_text().splitlines())
    p = data["pairs"][0]
    models = dict(smc=p["smc"], **p["controls"])
    judged = review()
    ratings = {}
    for r in judged:
        label, t, letter = r["group"], r["temperature"], r["display"]
        k = keys[label]
        assert (r["method"], r["seed"], int(r["prompt"]) - 1) == (k["name"], k["seed"], k["prompt"])
        assert k["order"]["ABCDE".index(letter)] == t
        assert ballots[label].index(letter) + 1 == int(r["rank"])
        assert models[k["name"]]["samples"][t][k["seed"]][k["prompt"]] == r["text"]
        ratings.setdefault(label, dict(group=label, model=k["name"], seed=k["seed"],
                                       prompt=k["prompt"] + 1))[t] = r["rank"]
    fields = ("group", "model", "seed", "prompt", *TEMPS)
    write_csv("ratings.csv", [{k: r[k] for k in fields} for r in ratings.values()])
    rows = []
    for t in TEMPS:
        group = [r for r in judged if r["temperature"] == t]
        ranks_t = [int(r["rank"]) for r in group]
        total = sum(int(r["trigrams"]) for r in group)
        repeated = sum(int(r["repeated"]) for r in group)
        rows.append(dict(temperature=t, groups=len(group), mean_rank=mean(ranks_t), first=ranks_t.count(1),
                         repeated=repeated, trigrams=total, repeat_rate=repeated / total))
    write_csv("temperature.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", action="store_true", help="仅整理五温度续写")
    parser.add_argument("--ratings", action="store_true", help="仅根据外部 ballots.txt 汇总盲评")
    args = parser.parse_args()
    TABLES.mkdir(exist_ok=True)
    if args.samples:
        samples()
    if args.ratings:
        temperature(read(TABLES / "samples.json"))
    if not args.samples and not args.ratings:
        data = read(OUT / "completions.json")
        data["pairs"].reverse()
        performance(data)
        story_totals()
        token_ranks()
