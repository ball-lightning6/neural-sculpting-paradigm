"""E18：偏秩相关、全表线性阈值 LP 与等权阈值穷举。"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.stats import pearsonr, rankdata, spearmanr


def partial(path):
    df = pd.read_csv(path / "modal_complexity.csv")
    df = df[df.source_kind == "random_balanced_partial_table"]
    controls = np.column_stack([np.ones(len(df)), rankdata(df.train_count), rankdata(df.truth_ones)])

    def residual(values):
        ranks = rankdata(values)
        return ranks - controls @ np.linalg.lstsq(controls, ranks, rcond=None)[0]

    collision = residual(df.function_collision)
    for key in ("essential_variable_count", "anf_term_count", "anf_literal_count",
                "optimal_decision_tree_leaves", "robdd_nodes_min_tested",
                "total_influence", "symbolic_screen_tier"):
        print(key, "Spearman", spearmanr(df.function_collision, df[key]).statistic,
              "partial", pearsonr(collision, residual(df[key])).statistic)


def signed_family(x):
    # 以真值表而非权重去重；同一函数保留最少非零权重数。
    family = {}
    for weights in itertools.product((-1, 0, 1), repeat=8):
        w = np.asarray(weights, dtype=np.int16)
        if not np.any(w):
            continue
        scores = x @ w
        for t in [*np.unique(scores), int(scores.max()) + 1]:
            key = np.packbits(scores >= t, bitorder="little").tobytes()
            size = int(np.count_nonzero(w))
            family[key] = min(size, family.get(key, size))
    for value in (0, 1):
        family.setdefault(np.packbits(np.full(256, value, np.uint8), bitorder="little").tobytes(), 0)
    return family


def threshold(path):
    df = pd.read_csv(path / "confirmed_complexity.csv")
    x = ((np.arange(256)[:, None] >> np.arange(7, -1, -1)) & 1).astype(np.int16)
    design = np.column_stack([x, np.ones(256)])
    family = signed_family(x)
    print("等权函数族", len(family))
    tests = []
    for row in df.itertuples():
        code = bytes.fromhex(row.modal_fingerprint)
        bits = np.unpackbits(np.frombuffer(code, np.uint8), bitorder="little")
        y = 2 * bits.astype(float) - 1
        result = linprog(np.zeros(9), A_ub=-y[:, None]*design, b_ub=-np.ones(256),
                         bounds=[(None, None)]*9, method="highs")
        if result.status not in (0, 2):
            raise RuntimeError(result.message)
        tests.append((row.strict_high_consensus, result.success, code in family))
    checks = pd.DataFrame(tests, columns=["strict", "linear", "signed"])
    print("全部候选", len(checks), checks[["linear", "signed"]].sum().to_dict())
    strict = checks[checks.strict]
    print("严格候选", len(strict), strict[["linear", "signed"]].sum().to_dict())

    keys = list(family)
    predictions = np.unpackbits(np.frombuffer(b"".join(keys), np.uint8).reshape(len(keys), 32),
                                 axis=1, bitorder="little")
    datasets = pd.read_csv(path / "datasets.csv")
    screen = pd.read_csv(path / "screen_final_summary.csv").set_index("dataset_index")
    counts, unique = [], []
    for row in datasets.itertuples():
        ix = np.array(json.loads(row.train_indices), dtype=int)
        lab = np.array(json.loads(row.train_labels), dtype=np.uint8)
        ids = np.flatnonzero(np.all(predictions[:, ix] == lab[None, :], axis=1))
        counts.append(len(ids))
        if len(ids) == 1:
            target = keys[ids[0]]
            r = screen.loc[row.dataset_index]
            unique.append((family[target], r.modal_probability, r.function_collision,
                           target == bytes.fromhex(r.modal_fingerprint)))
    for metric in ("modal_probability", "function_collision", "unseen_bit_agreement"):
        print("相容数与", metric, spearmanr(counts, screen.loc[datasets.dataset_index, metric]))
    if unique:
        tab = pd.DataFrame(unique, columns=["k", "modal", "collision", "match"])
        print("唯一相容", len(tab), tab.match.mean())
        print(tab.groupby("k").agg(["size", "mean", "median"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pilot", type=Path, help="小规模实验结果目录")
    ap.add_argument("large", type=Path, help="大规模实验结果目录")
    args = ap.parse_args()
    partial(args.pilot)
    threshold(args.large)
