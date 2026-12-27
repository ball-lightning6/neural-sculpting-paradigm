"""核对双参照实验和固定 XOR 读出。Python 3.10 以上，只需标准库。"""
import csv
from collections import Counter, defaultdict
from math import comb, log2
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def records(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def columns(bits):
    # 最低位存全零输入的输出。逐列构造复制函数及其反相。
    limit = (1 << (1 << bits)) - 1
    for bit in reversed(range(bits)):
        mask = sum(1 << i for i in range(1 << bits) if i & (1 << bit))
        yield mask, limit ^ mask


def prior():
    unit, ring = Counter(), Counter()
    for row in records("prior.csv"):
        u, z = int(row["unit_hex"], 16), int(row["ring_hex"], 16)
        assert 0 <= u < 256 and 0 <= z < 2**32
        unit[u] += 1
        ring[z] += 1
    assert unit.total() == ring.total() == 65536
    simple = sum(unit[a]+unit[b] for a,b in columns(3))
    balanced = Counter({z:n for z,n in ring.items() if z.bit_count() == 16})
    copies = [(balanced[a], balanced[b]) for a,b in columns(5)]
    # 每个维度只从该位为 0 的一端计一次，共 5 * 16 条无向边。
    diff = sum(n * sum(((z ^ (z >> (1 << j))) & low).bit_count()
                       for j,(_,low) in enumerate(reversed(list(columns(5)))))
               for z,n in balanced.items())
    rate = diff / (80 * balanced.total())
    assert (simple, balanced.total()) == (41628, 6629)
    assert copies == [(14,12),(84,75),(223,233),(89,96),(9,11)]
    assert round(100*rate, 2) == 32.35
    return simple, balanced.total(), copies, rate


def digits():
    groups = defaultdict(dict)
    for row in records("digits.csv"):
        key = row["mode"], int(row["seed"])
        label = int(row["label"])
        assert label not in groups[key]
        values = [int(row[f"p{i}"]) for i in range(10)]
        assert min(values) >= 0
        groups[key][label] = values
    accuracy = {}
    for key, rows in groups.items():
        assert set(rows) == set(range(10)) and sum(map(sum,rows.values())) == 10000
        accuracy[key] = sum(rows[i][i] for i in range(10))
    assert accuracy == {("full",17):9747, ("full",61):9791, ("full",103):9772,
                        ("frozen",17):9251, ("shuffle",17):1181}
    subsets = list(records("votes.csv"))
    assert [int(r["subset"]) for r in subsets] == list(range(128))
    assert all(int(r["k16"]) == accuracy["full",17] for r in subsets)
    votes = {k:mean(int(r[f"k{k}"]) for r in subsets)/10000 for k in (1,2,4,8,12,15,16)}
    assert [round(v*100,2) for v in votes.values()] == [41.10,57.15,75.39,91.32,95.92,97.16,97.47]
    print("MNIST / 10000", accuracy, "mean", mean(accuracy["full",s] for s in (17,61,103))/10000)
    print("votes", {k:f"{v:.2%}" for k,v in votes.items()})


def automata():
    rows = list(records("rules.csv"))
    assert len(rows) == 6 and {(int(r["rule"]),int(r["seed"])) for r in rows} == {
        (rule, seed) for rule in (30,110) for seed in (17,61,103)}
    for row in rows:
        rule = int(row["rule"])
        expected = 0
        for x in range(32):
            mid = sum(((rule >> ((x >> i) & 7)) & 1) << i for i in range(3))
            expected |= ((rule >> mid) & 1) << x
        assert int(row["center_hex"],16) == expected
        assert int(row["exact"]) == int(row["boards"]) == 4096
    print("Rule 30 / 110: 32/32, 4096/4096")


def verify():
    # 每张 16 行真值表存为一个整数，最低位对应输入 0000。
    a, b = (sum(((x >> bit) & 1) << x for x in range(16)) for bit in (3, 2))
    mask = (1 << 16) - 1
    c = a ^ b
    groups = [a0 & b0 for a0 in (a, mask ^ a) for b0 in (b, mask ^ b)]
    semantics = {x: i for i, y in enumerate((a, b, c)) for x in (y, mask ^ y)}
    counts = Counter()
    for u in range(1 << 16):
        v, w = u ^ a, u ^ c
        assert (u ^ v, v ^ w, w ^ u) == (a, b, c)
        if {semantics.get(x) for x in (u,v,w)} == {0,1,2}:
            counts["direct"] += 1
        # 检查每张表在每个 (A,B) 条件下的 1 的比例是否等于其无条件比例。
        if all(4 * (g & x).bit_count() == x.bit_count() for x in (u,v,w) for g in groups):
            counts["independent"] += 1
        counts["total"] += 1
    assert counts == {"direct":2, "independent":1296, "total":65536}
    print(dict(counts), "conditional bits:", log2(counts["total"]/counts["direct"]))


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("请勿禁用断言。")
    simple, n, copies, rate = prior()
    print("unit", simple, f"{simple/65536:.2%}", "theory", f"{19/30:.2%}")
    print("copies", copies, "balanced", n, f"{sum(map(sum,copies))/n:.2%}", "uniform", 10/comb(32,16))
    print("flip", f"{rate:.2%}", "shuffled", f"{16/31:.2%}")
    digits()
    automata()
    verify()
    print("OK")
