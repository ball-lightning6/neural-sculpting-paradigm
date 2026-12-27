"""固定 V9/V10 预抽签粒子，按完整训练集 CE 配对真实 AdamW 更新。"""
import hashlib
import json
import math
import time

import numpy as np
import torch as t
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

import model as lm
from paths import DATA, HASHES, ROOT, OUT
from runtime import DEV, Pace, guarded, require_run

SEEDS = (20261224, 20261225, 20261226)
TOL = .02
STRIDE = 64


def write(path, obj):
    with path.open("x", encoding="utf8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, allow_nan=False)


def inputs():
    """只读本次分档；检查分支血缘和抽签记录，无需打包 ZIP。"""
    for name, h in HASHES.items():
        assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == h, name
    rows = []
    for run in ("run_fresh01", "run_v10_300"):
        folder = ROOT / run
        cfg = json.loads((folder / "config.json").read_bytes())
        book = json.loads((folder / "milestones.json").read_bytes())
        status = json.loads((folder / "status.json").read_bytes())
        assert status["status"] == "paused" and status["phase"] == "select"
        assert cfg["data"] == HASHES and cfg["n"] == 16
        assert status["run_id"] == book["run_id"] and status["marks"] == book["marks"]
        if run == "run_fresh01":
            original = status
            assert cfg["target"] == 3.35 and len(book["marks"]) == 10
        else:
            origin = json.loads((folder / "origin.json").read_bytes())["source"]
            assert cfg["target"] == 3.0 and origin["from_checkpoint"]
            assert origin["source_id"] == original["run_id"] and origin["stage"] == original["stage"]
            print("V10 正式方案：", status["method"])
        for m in book["marks"]:
            code = round(100 * m["mark"])
            assert m["file"] == f"ce_{code:03d}.npz"
            fn = f"{run}/snapshots/" + m["file"]
            with np.load(ROOT / fn, allow_pickle=False) as d:
                assert d["run_id"].item() == book["run_id"] and d["stage"].item() == m["stage"]
                assert d["index"].item() == m["index"] and d["ce"][m["index"]] == m["ce"]
                assert d["phase"].item() == "select" and d["mark"].item() == m["mark"]
                assert d["avg"].item() == m["avg"] <= m["mark"]
                weights = np.exp(d["logw"])
                assert abs(weights.sum()-1) < 1.e-6 and abs(weights @ d["ce"]-m["avg"]) < 1.e-6
                rows.append(dict(**m, code=code, src=fn, roots=len(np.unique(d["root"])),
                                 train_min=float(d["ce"].min()), train_max=float(d["ce"].max())))
    assert [r["code"] for r in rows] == [700,650,600,550,500,460,420,400,380,360,345,340,335]
    return rows, cfg["data"]


def to_prior(model):
    # 与 V9 的 Engine.load 同一白化变换，保留其 FP32 尺度常量。
    mu, scale = [], []
    for name, w in model.named_parameters():
        mu.append(t.full_like(w.flatten(), float(w.ndim == 1 and name.endswith("weight"))))
        scale.append(t.full_like(w.flatten(), .01 if name.endswith("proj.weight") else .02))
    return t.cat(mu), t.cat(scale)


def load(model, prior, q):
    mu, scale = prior
    assert q.dtype == np.float64 and q.shape == (1_001_728,)
    flat = (mu + t.from_numpy(q).to(DEV) * scale).float()
    vector_to_parameters(flat, model.parameters())


def train(seed, rows, data, guard):
    start = time.perf_counter()
    t.default_generator.manual_seed(seed)
    model = lm.GPT().to(DEV).train()
    probe = lm.GPT().to(DEV).eval()
    mu, scale = to_prior(probe)
    assert len(mu) == 1_001_728
    rng = np.random.default_rng(seed)
    opt = t.optim.AdamW(model.parameters(), lr=.003, betas=(.9,.95), weight_decay=.05, fused=True)
    x, y, n = data
    steps = math.ceil(len(x) / lm.BS)
    assert steps == 554 and n == 1_000_000
    best, history, window = {}, {}, {}
    pace = Pace(guard)

    @t.no_grad()
    def score(step):
        if step not in history:
            vector_to_parameters(window[step].to(DEV), probe.parameters())
            ce = lm.evaluate(probe, data, pace)["ce"]
            assert math.isfinite(ce)
            history[step] = ce
            for r in rows:
                k, err = r["code"], abs(r["ce"] - ce)
                if k not in best or (err,step) < best[k][:2]:
                    best[k] = (err, step, window[step])
        return history[step]

    def keep(step):
        window[step] = parameters_to_vector(model.parameters()).detach().cpu()

    # 与 04_Match 一样，先测 64 步区间两端，再在夹住目标的区间二分。
    # 只保证取已评估过的真实步里最近者，不假定训练曲线单调。
    def fit():
        left = 0
        keep(0)
        score(0)
        for ep in range(1, 4):
            order = t.tensor(rng.permutation(len(x)), device=DEV)
            for j, ids in enumerate(order.split(lm.BS)):
                step = (ep-1)*steps+j+1
                if ep == 1:
                    lr = .003 * min(1.,(j+1)/45) * (.2+.8*(1+math.cos(math.pi*j/steps))/2)
                else:
                    k = (ep-2)*steps+j
                    lr = .0017*min(1.,.35+(k+1)/65)*(.08+.92*(1+math.cos(math.pi*k/(9*steps)))/2)
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(set_to_none=True)
                logits = model(x.index_select(0,ids))
                loss = F.cross_entropy(logits.flatten(0,1), y.index_select(0,ids).flatten(), ignore_index=0)
                loss.backward()
                t.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                keep(step)
                pace.poll()
                if step-left < STRIDE and j+1 < steps:
                    continue
                right_ce = score(step)
                print(seed, "步", step, "完整训练 CE", round(right_ce,6), "已复核", len(history), flush=True)
                for r in rows:
                    target = r["ce"]
                    lo, hi = left, step
                    if (score(lo)-target)*(right_ce-target) >= 0:
                        continue
                    while hi-lo > 1:
                        mid = (lo+hi)//2
                        if (score(lo)-target)*(score(mid)-target) <= 0:
                            hi = mid
                        else:
                            lo = mid
                if right_ce <= min(r["ce"] for r in rows):
                    return
                window.clear()
                left = step
    fit()
    selected = []
    for r in rows:
        k = r["code"]
        err, step, w = best[k]
        q = (w.double()-mu.cpu()) / scale.cpu()
        assert t.equal((mu.cpu()+q*scale.cpu()).float(),w)
        name = f"adam_{seed}_{k:03d}.npz"
        with (OUT / name).open("xb") as f:
            np.savez(f, q=q.numpy(), step=step, train_ce=history[step], mark=r["mark"],seed=seed)
        selected.append(dict(code=k, step=step, train=history[step], delta=history[step]-r["ce"],
                             matched=err<=TOL, file=name))
    print(seed, "选点", [(v["code"],v["step"],round(v["delta"],5)) for v in selected], flush=True)
    result = dict(seed=seed, candidates=history, selected=selected, seconds=time.perf_counter()-start,
                  thermal=guard.info())
    write(OUT / f"fit_{seed}.json", result)
    return result


def main():
    with guarded() as g:
        rows, hashes = inputs()
        with np.load(DATA / "stories.npz",allow_pickle=False) as archive:
            data = lm.chunks(archive, "train", DEV)
        cfg = dict(rows=rows, data=hashes, seeds=SEEDS, tolerance=TOL, stride=STRIDE,
                   gpu=t.cuda.get_device_name(DEV), torch=str(t.__version__), numpy=np.__version__,
                   precision="FP32 / FP64 reductions and whitened q", device=DEV)
        plan = OUT / "plan.json"
        if not plan.exists():
            write(plan,cfg)
        assert json.loads(plan.read_bytes()) == json.loads(json.dumps(cfg))
        for seed in SEEDS:
            dest = OUT / f"fit_{seed}.json"
            if not dest.exists():
                train(seed, rows, data, g)
            assert all((OUT / item["file"]).exists() for item in json.loads(dest.read_bytes())["selected"])
        print("选步冻结，未按验证、测试或文本选点",g.info(),flush=True)


if __name__ == "__main__":
    require_run()
    main()
