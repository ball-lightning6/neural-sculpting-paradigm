"""12 月 13 日的两项补充：从原轨迹提取首次穿越、从原粒子重算读出增益。"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def crossings(trajectory):
    groups = defaultdict(list)
    with trajectory.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = tuple(int(row[k]) for k in ("width", "train_count", "model_seed"))
            if key[0] in (128,2048) and 512 <= key[1] <= 1152:
                groups[key].append(tuple(float(row[k]) for k in
                                         ("step","train_raw_bce","train_exact_accuracy","probe_exact_accuracy")))
    if not groups:
        raise ValueError("轨迹未包含所需宽度和样本量")
    yield ["width","train_count","seed","epsilon",
           *[f"{v}_{side}" for side in ("before","after") for v in ("step","bce","train_exact","probe_exact")],
           "max_recorded_probe"]
    for key, series in sorted(groups.items()):
        series.sort()
        for eps in (.001,.0003,.0001,1e-5,1e-6,1e-7):
            pair = next(((u,v) for u,v in zip(series,series[1:]) if u[1] > eps >= v[1]), None)
            if pair is None or pair[0][2] != 1 or pair[1][2] != 1:
                raise ValueError(f"{key} 未在训练全对时穿过 {eps}")
            yield [*key,eps,*pair[0],*pair[1],max(item[-1] for item in series)]


def gain(root):
    yield ["version","rule","epsilon","parent_epsilon","pool","particles","passed","parent_cost_bits"]
    for version in ["results_v1","results_v2_enhanced"]:
        for name,target in [("copy",0xff),("parity2",0xff0),("parity4",0x6996)]:
            if name=="copy" and version!="results_v1":
                continue
            for eps,parent in [(.004,.016),(.001,.0063)]:
                path = root/version/f"{name}__sphere72"/f"node_{parent}.npz"
                with np.load(path, allow_pickle=False) as z:
                    sign = 2*((target >> np.arange(16))%2)-1
                    margin = z["logits"]*sign
                    if not np.allclose(np.logaddexp(0,-margin).mean(-1), z["loss"]) or margin.min()<=0:
                        raise ValueError(f"{path} 的损失或符号与标签不匹配")
                    # 固定父节点与读出方向，只把幅度从 72 调至 96。
                    passed = np.logaddexp(0,-margin*4/3).mean(-1) <= eps
                    for i, pool in enumerate(passed):
                        yield [version,name,eps,parent,i,len(pool),int(pool.sum()),z["K_bits"][i]]


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("task",choices=("rule30","gain"))
    ap.add_argument("src",type=Path,help="trajectory_models.csv 或径向采样结果的父目录")
    ap.add_argument("out",type=Path,help="新 CSV 文件名")
    args = ap.parse_args()
    rows = list((crossings if args.task=="rule30" else gain)(args.src))
    with args.out.open("x", encoding="utf-8", newline="") as f:
        csv.writer(f,lineterminator="\n").writerows(rows)
    print(args.out, len(rows)-1, "行")
