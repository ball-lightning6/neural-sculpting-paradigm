"""CPU 上从冻结粒子、AdamW 真步复算层谱和词表长度，另可 --smc-only。"""
import argparse
import csv
import hashlib
import io
import json
import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from engine import make_api
from paths import ROOT, OUT

STORIES_SHA = "040cd29776d3050dd20258c270226d1f99f4d853e9c9b45be5ad2e9c7be1e682"
CODES = (700, 650, 600, 550, 500, 460, 420, 400, 380, 360, 345, 340, 335)
SEEDS = (20261224, 20261225, 20261226)
DIM, PARTICLES, VOCAB, TOL = 1_001_728, 16, 1408, .02
NOISE_SEED, GAUSSIANS, PERMUTATIONS = 12602026, 128, 1024
PROJ, FFN = "proj.weight", "ffn.3.weight"
EMB = "emb.weight"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def engine_and_counts():
    api = make_api(128, 4, 2, ROOT)
    engine = api["Engine"]("cpu")
    require(engine.d == DIM and engine.n == 1_000_000 and engine.scale.dtype == torch.float32,
            "Engine 架构、训练目标数或尺度精度不符")
    with np.load(io.BytesIO(api["asset"]("stories.npz")), allow_pickle=False) as data:
        counts = np.bincount(data["train"], minlength=VOCAB)
    require(counts.shape == (VOCAB,) and counts.sum() == engine.n, "词频统计有误")
    return engine, counts


def validate_q(q, source):
    require(q.dtype == np.float64 and q.shape == (DIM,) and np.isfinite(q).all(),
            f"{source} 的 q 必须是有限 float64 白化向量，长度 {DIM}")


def selected_q(snap, index):
    # q.npy 是按行连续的 V1 数组；仅将原抽签行装入模型，不对其余粒子计算特征。
    with snap.zip.open("q.npy") as f:
        require(np.lib.format.read_magic(f) == (1, 0), "q.npy 格式改变")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(f)
        require(shape == (PARTICLES, DIM) and not fortran and dtype == np.float64,
                "SMC 粒子数、参数维度、顺序或精度不符")
        size = DIM * dtype.itemsize
        f.seek(index * size, io.SEEK_CUR)
        return np.frombuffer(f.read(size), dtype=dtype).copy()


def read_smc(code):
    run = "run_fresh01" if code >= 360 else "run_v10_300"
    source = f"{run}/snapshots/ce_{code:03d}.npz"
    raw = (ROOT / source).read_bytes()
    book = json.loads((ROOT / run / "milestones.json").read_bytes())
    mark, = [r for r in book["marks"] if round(100*r["mark"]) == code]
    with np.load(io.BytesIO(raw), allow_pickle=False) as d:
        i, ce, logw, root = d["index"].item(), d["ce"], d["logw"], d["root"]
        require(d["run_id"].item() == book["run_id"] and i == mark["index"]
                and d["stage"].item() == mark["stage"] and ce[i] == mark["ce"]
                and type(i) is int and 0 <= i < PARTICLES
                and d["mark"].item() == code/100
                and ce.shape == logw.shape == root.shape == (PARTICLES,)
                and np.isfinite(ce).all() and np.isfinite(logw).all(), f"快照元数据异常：{source}")
        w = np.exp(logw)
        require(abs(w.sum() - 1) < 1e-6 and abs(w @ ce - d["avg"].item()) < 1e-6,
                f"粒子权重或完整训练 CE 校验失败：{source}")
        w /= w.sum()
        q = selected_q(d, i)
        validate_q(q, source)
        meta = dict(code=code, mark=code/100, method="SMC", seed=None, step=None,
                    train_ce=float(ce[i]), smc_ce=float(ce[i]), delta_ce=None, matched=None,
                    file=source, sha256=sha(raw), run_id=d["run_id"].item(), stage=d["stage"].item(),
                    index=i, root=root[i], roots=len(np.unique(root)), logw=logw[i], probability=w[i],
                    ess=1/(w @ w), pool_ce=w @ ce, pool_ce_sd=np.sqrt(w @ (ce - w @ ce)**2))
        return meta, q


def adam_path(seed, code):
    return OUT / f"adam_{seed}_{code:03d}.npz"


def read_adam(raw, seed, code, target):
    name = adam_path(seed, code).name
    with np.load(io.BytesIO(raw), allow_pickle=False) as d:
        require(all(d[k].ndim == 0 for k in ("seed", "step", "mark", "train_ce")),
                f"{name} 的元数据应为 0 维标量")
        step, ce = d["step"].item(), float(d["train_ce"])
        require(d["seed"].item() == seed and d["mark"].item() == code/100
                and type(step) is int and step >= 0 and math.isfinite(ce), f"配对元数据异常：{name}")
        q = d["q"]
        validate_q(q, name)
        delta = ce - target
        return dict(code=code, mark=code/100, method="AdamW", seed=seed, step=step,
                    train_ce=ce, smc_ce=target, delta_ce=delta, matched=abs(delta) <= TOL,
                    file=name, sha256=sha(raw)), q


def unit_ranks(x):
    """平均秩处理并列；中心化后单位化，内积即 Spearman 相关。"""
    _, inverse, n = np.unique(x, return_inverse=True, return_counts=True)
    ranks = (n.cumsum() - .5*n)[inverse] - len(x)/2
    length = np.linalg.norm(ranks)
    return ranks / length if length else np.full(len(x), np.nan)


class Frequency:
    def __init__(self, counts):
        self.counts = counts
        self.valid = (np.arange(VOCAB) >= 3) & (counts > 0)
        freq = counts[self.valid]
        low, high = np.quantile(freq, [.25, .75])
        self.low, self.high = freq <= low, freq >= high
        self.ranks = unit_ranks(freq)
        rng = np.random.default_rng(NOISE_SEED)
        self.shuffled = np.stack([rng.permutation(self.ranks) for _ in range(PERMUTATIONS)])

    def measure(self, norms):
        y = norms[self.valid]
        ranks = unit_ranks(y)
        null = self.shuffled @ ranks
        lo, hi = np.quantile(null, [.025, .975])
        return dict(freq_rho=self.ranks @ ranks, low_norm=y[self.low].mean(),
                    high_norm=y[self.high].mean(), high_low=y[self.high].mean()/y[self.low].mean(),
                    perm_lo=lo, perm_hi=hi)


def spectrum(matrix):
    # 小边 Gram 的特征值是奇异值平方；只截断数值舍入产生的负值。
    a = matrix if matrix.shape[0] <= matrix.shape[1] else matrix.T
    energy = np.linalg.eigvalsh(a @ a.T).clip(min=0)[::-1]
    require(energy[0] > 0 and np.isfinite(energy).all(), "零矩阵或非有限谱")
    p = energy[energy > 0] / energy.sum()
    return dict(top1=p[0], top8=p[:8].sum(), erank=np.exp(-(p @ np.log(p))))


def rms(w):
    return np.sqrt(np.mean(w*w))


def gaussian_noise(shapes):
    rows = []
    for shape in sorted(shapes):
        rng = np.random.default_rng([NOISE_SEED, *shape])
        draws = []
        for _ in range(GAUSSIANS):
            a = rng.standard_normal(shape)
            draws.append(dict(relative=rms(a), **spectrum(a)))
        for metric in draws[0]:
            x = np.array([d[metric] for d in draws])
            lo, hi = np.quantile(x, [.025, .975])
            rows.append(dict(small=shape[0], large=shape[1], metric=metric, draws=len(x),
                             mean=x.mean(), sd=x.std(ddof=1), lo=lo, hi=hi))
    return rows


@dataclass
class Sample:
    meta: dict
    layers: dict
    norms: np.ndarray


def layer_stats(w, mu, sigma):
    row = dict(rows=w.shape[0], cols=w.shape[1] if w.ndim == 2 else None,
               mu=mu, sigma0=sigma, mean=w.mean(), rms=rms(w), centered_rms=rms(w - mu))
    if sigma:
        row["relative"] = row["centered_rms"] / sigma
    if w.ndim == 2:
        row.update(spectrum(w))
    return row


def measure(engine, frequency, meta, q):
    # Engine.load 按 FP32 常量、FP64 q 运算后落回 FP32；后续只对实际权重做 FP64 统计。
    engine.load(torch.from_numpy(q))
    layers = {}
    for (name, param), mean, scale in zip(engine.net.named_parameters(),
                                         engine.mu.split(engine.sizes), engine.scale.split(engine.sizes),
                                         strict=True):
        w = param.detach().double().numpy()
        require(np.isfinite(w).all(), f"{name} 实际权重非有限")
        sigma = float(scale[0])
        if meta["method"] == "AdamW":
            sigma = .02 / math.sqrt(8) if name.endswith((PROJ, FFN)) else .02
            if w.ndim == 1:
                sigma = 0.  # AdamW 的 LayerNorm 从精确的 1 / 0 出发。
        layers[name] = layer_stats(w, float(mean[0]), sigma)
        if name.endswith("qkv.1.weight"):
            for part, a in zip(("Q", "K", "V"), np.split(w, 3)):
                layers[f"{name}:{part}"] = layer_stats(a, 0., sigma)
        if name == EMB:
            norms = np.linalg.norm(w, axis=1)
            layers[name].update(frequency.measure(norms))
    # 只平均各块的标量，绝不把矩阵拼起来再计算谱。
    for suffix in (PROJ, FFN):
        block = [layers[f"layers.{i}.{suffix}"] for i in range(4)]
        layers["avg." + suffix] = {k: np.mean([b[k] for b in block])
                                    for k in ("rms", "relative", "top1", "top8", "erank")}
    return Sample(meta, layers, norms)


def trend(samples, values):
    ce = [-s.meta["train_ce"] for s in samples]
    if len(set(ce)) < 5 or len(set(values)) < 2:
        return None
    return float(unit_ranks(ce) @ unit_ranks(values))


def direction(rho):
    if rho is None:
        return "不足"
    return "升" if rho >= .5 else "降" if rho <= -.5 else "弱"


def compare(smc, adam):
    # 每个种子使用自己的合格档交集；不将同一 SMC 观测计为三个独立样本。
    rows = []
    for seed, trajectory in adam.items():
        codes = [k for k in CODES if trajectory[k].meta["matched"]]
        if not codes:
            continue
        left, right = ([seq[k] for k in codes] for seq in (smc, trajectory))
        for name, stats in left[0].layers.items():
            for metric in ("rms", "centered_rms", "relative", "top1", "top8", "erank",
                           "freq_rho", "high_low"):
                if metric not in stats or metric not in right[0].layers[name]:
                    continue
                s, a = (np.array([item.layers[name][metric] for item in seq]) for seq in (left, right))
                rs, ra = trend(left, s), trend(right, a)
                rows.append(dict(seed=seed, layer=name, metric=metric, n=len(codes),
                                 median_s=np.median(s), median_a=np.median(a),
                                 median_delta=np.median(a-s), a_larger=int((a > s).sum()),
                                 a_smaller=int((a < s).sum()), rho_s=rs, rho_a=ra,
                                 direction_s=direction(rs), direction_a=direction(ra)))
    return rows


def write_csv(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=dict.fromkeys(k for row in rows for k in row))
        writer.writeheader()
        writer.writerows(rows)


def write_tables(prefix, samples, frequency, noise, comparisons):
    def path(label):
        return OUT / f"{prefix}_{label}.csv"

    write_csv(path("points"), [s.meta for s in samples])
    write_csv(path("noise"), noise)
    layers = []
    with path("tokens").open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["code", "method", "seed", "matched", "token", "targets", "used", "norm"])
        for sample in samples:
            m = sample.meta
            fields = {k: m[k] for k in ("code", "method", "seed", "step", "train_ce", "delta_ce", "matched")}
            layers.extend(dict(**fields, layer=name, **stats) for name, stats in sample.layers.items())
            writer.writerows((m["code"], m["method"], m["seed"], m["matched"], i,
                              frequency.counts[i], frequency.valid[i], norm)
                             for i, norm in enumerate(sample.norms))
    write_csv(path("layers"), layers)
    if prefix == "weight":
        write_csv(path("trends"), comparisons)


def main():
    started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smc-only", action="store_true", help="只读 13 个 SMC 快照")
    args = parser.parse_args()
    if not args.smc_only:
        missing = [p.name for seed in SEEDS for k in CODES if not (p := adam_path(seed, k)).is_file()]
        if missing:
            parser.error(f"正式对照尚缺 {len(missing)} 份 AdamW 最近点（如 {missing[0]}），"
                         "未写结果；静态预览请用 --smc-only")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    engine, counts = engine_and_counts()
    frequency = Frequency(counts)
    smc = {k: measure(engine, frequency, *read_smc(k)) for k in CODES}
    print(f"已读 {len(smc)} 档 SMC，按存档 index 取值。", flush=True)
    adam = {}
    if not args.smc_only:
        for seed in SEEDS:
            seq = {}
            for k in CODES:
                raw = adam_path(seed, k).read_bytes()
                seq[k] = measure(engine, frequency, *read_adam(raw, seed, k, smc[k].meta["train_ce"]))
            adam[seed] = seq
            print(f"{seed}：{sum(s.meta['matched'] for s in seq.values())}/{len(seq)} 档合格", flush=True)
    samples = list(smc.values()) + [s for seq in adam.values() for s in seq.values()]
    shapes = {tuple(sorted((r["rows"], r["cols"]))) for r in samples[0].layers.values() if r.get("cols")}
    noise = gaussian_noise(shapes)
    comparisons = compare(smc, adam)
    prefix = "weight_smc" if args.smc_only else "weight"
    OUT.mkdir(exist_ok=True)
    write_tables(prefix, samples, frequency, noise, comparisons)
    runtime = time.perf_counter() - started
    print(f"CPU，{runtime:.2f} 秒。数值表：{OUT / prefix}_*.csv")


if __name__ == "__main__":
    main()
