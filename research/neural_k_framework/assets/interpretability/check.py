"""穷举四位输入的固定 XOR 读出例子，只依赖 Python 标准库。"""
from collections import Counter
from math import log2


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
    verify()
