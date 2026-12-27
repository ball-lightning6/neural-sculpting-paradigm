"""宏观规则比较：同一份可见输入，掩码只作用在标签生成器内。"""
from pathlib import Path
import hashlib
import json
import numpy as np

BASE = Path(__file__).resolve().parent
PLAN = json.loads((BASE / "plan.json").read_bytes())
SEEDS = (231, 437, 659)
CAL = 941
TASKS = ("r30", "r110", "add", "rain", "lights")
PINS = (0, 1, 5, 10)
EXTRA = {"r110": ("r110x2", "r110x3"), "rain": ("rain_ca", "ca_rain")}
VALID = 4096
TEST = 65536
BATCH = 512


def variants(task):
    return [(task, k) for k in PINS] + [(v, 0) for v in EXTRA.get(task, ())]


def dimensions(task):
    return (25, 25) if task == "lights" else (30, 16 if task == "add" else 30)


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def generate(task, seed, maximum, *, small=False):
    d, _ = dimensions(task)
    rng = np.random.default_rng(10000 + seed)
    # 正式留出起点固定在第百万条之后，与实际训练前缀长度无关。
    start, valid_n, test_n = (256, 32, 128) if small else (1_000_000, VALID, TEST)
    end = start + valid_n + test_n
    pool = rng.integers(0, 2**d, int(end*1.08), dtype=np.uint32)
    ix = np.sort(np.unique(pool, return_index=True)[1])
    assert 0 < maximum <= start and len(ix) >= end
    train = pool[ix[:maximum]]
    valid = pool[ix[start:start+valid_n]]
    test = pool[ix[start+valid_n:end]]
    assert np.unique(np.r_[train, valid, test]).size == maximum + valid_n + test_n
    pins = np.random.default_rng(50000 + seed)
    return (train, valid, test), pins.permutation(d)[:10], pins.integers(0, 2, 10, dtype=np.uint8)


def bits(ids, width):
    return ((ids[:, None] >> np.arange(width-1, -1, -1, dtype=np.uint32)) & 1).astype(np.uint8)


def ca(x, rule=110):
    z = (np.roll(x, 1, 1) << 2) | (x << 1) | np.roll(x, -1, 1)
    return (np.uint8(rule) >> z) & 1


def rain(x):
    h = x.reshape(-1, 10, 3) @ np.array([4, 2, 1], np.uint8)
    level = np.minimum(np.maximum.accumulate(h, axis=1),
                       np.maximum.accumulate(h[:, ::-1], axis=1)[:, ::-1])
    return bits((level-h).ravel(), 3).reshape(-1, 30)


def labels(x, variant, pos, values, k):
    a = x
    if k:
        a = x.copy()
        a[:, pos[:k]] = values[:k]
    if variant == "lights":
        u = a.reshape(-1, 5, 5)
        v = np.zeros_like(u)
        v[:, 1:] ^= u[:, :-1]
        v[:, :-1] ^= u[:, 1:]
        v[:, :, 1:] ^= u[:, :, :-1]
        v[:, :, :-1] ^= u[:, :, 1:]
        return v.reshape(-1, 25)
    if variant == "add":
        weights = (1 << np.arange(14, -1, -1, dtype=np.uint32))
        return bits((a[:, :15] + a[:, 15:]) @ weights, 16)
    if variant == "r30":
        return ca(a, 30)
    if variant in ("r110", "r110x2", "r110x3"):
        for _ in range({"r110": 1, "r110x2": 2, "r110x3": 3}[variant]):
            a = ca(a)
        return a
    if variant == "rain":
        return rain(a)
    if variant == "rain_ca":
        return ca(rain(a))
    if variant == "ca_rain":
        return rain(ca(a))
    raise ValueError(variant)


def projected(ids, d, pos, k):
    mask = sum(1 << (d-1-int(j)) for j in pos[:k])
    return ids & np.uint32((1 << d)-1-mask)


def data_for(task, seed, maximum, *, small=False):
    ids, pos, values = generate(task, seed, maximum, small=small)
    d = dimensions(task)[0]
    x = [bits(z, d) for z in ids]
    # 所有版本、所有数据量共享同一严格子集：即使抹掉 10 位也不曾见过。
    train, _, test = [projected(z, d, pos, 10) for z in ids]
    novel = ~np.isin(test, train)
    assert novel.sum() > (0 if small else 3000)
    info = dict(seed=seed, maximum=maximum, order=pos.tolist(), constants=values.tolist(),
                val_hash=digest(ids[1]), test_hash=digest(ids[2]), novel_hash=digest(novel),
                n_novel=int(novel.sum()))
    return ids, x, pos, values, novel, info
