"""E21：从 fresh 结果恢复符号指标，检查二次 PTF、L1 最小解和随机对照。"""
import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.stats import kendalltau, spearmanr

EXP = Path(__file__).resolve().parents[2] / "experiments/experiment_21_agreement_complexity_frontier"
sys.path.insert(0, str(EXP))
import experiment_consensus_complexity_frontier as frontier


def save(path, rows):
    with path.open("x", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, tuple, dict))
                        else v for k, v in r.items()})


def design():
    x = ((np.arange(256)[:, None] >> np.arange(7, -1, -1)) & 1).astype(float)
    terms = [()] + [t for k in (1, 2) for t in itertools.combinations(range(8), k)]
    return np.column_stack([np.prod(x[:, t], axis=1) if t else np.ones(256) for t in terms])


def solve(x, bits, sparse):
    n, m = x.shape
    a = -(2 * bits.astype(float) - 1)[:, None] * x
    if not sparse:
        res = linprog(np.zeros(m), A_ub=a, b_ub=-np.ones(n),
                      bounds=[(None, None)]*m, method="highs")
        if res.status not in (0, 2):
            raise RuntimeError(res.message)
        return res.success
    # 以辅助变量约束每个系数的绝对值，保留历史 LP 的行列顺序。
    aub = np.zeros((n+2*m, 2*m))
    aub[:n, :m] = a
    for j in range(m):
        aub[n+2*j, j], aub[n+2*j, m+j] = 1, -1
        aub[n+2*j+1, j], aub[n+2*j+1, m+j] = -1, -1
    res = linprog(np.r_[np.zeros(m), np.ones(m)], A_ub=aub,
                  b_ub=np.r_[-np.ones(n), np.zeros(2*m)],
                  bounds=[(None,None)]*m+[(0,None)]*m, method="highs")
    if not res.success:
        raise RuntimeError(res.message)
    w = res.x[:m]
    w[np.abs(w) < 1e-8] = 0
    return int(np.count_nonzero(w)), float(np.abs(w).sum())


def main(src, out):
    out.mkdir(parents=True, exist_ok=False)
    frontier.Config.INPUT_BITS = 8
    frontier.Config.FRONTIER_BDD_RANDOM_ORDERS = 16
    orders = frontier.frontier_bdd_orders()
    with np.load(src / "fresh_audit_consensus_functions.npz", allow_pickle=False) as z:
        bits = {int(i): b.astype(np.uint8) for i, b in zip(z["fork_ids"], z["consensus_bits"], strict=True)}
    with (src / "fresh_audit_summary.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    x = design()
    selected = []
    for row in rows:
        b = bits[int(row["fork_id"])]
        row.update(frontier.frontier_symbolic_metrics(b, orders))
        narrow = row["fresh_narrow_posterior"].lower() == "true"
        row["counterexample_candidate_local_complete"] = narrow and not row["frontier_symbolically_readable"]
        if narrow:
            support, l1 = solve(x, b, True)
            selected.append(dict(row, degree2_ptf_support=support, degree2_ptf_l1=l1))
    save(out / "fresh_audit_summary_local_complete.csv", rows)
    save(out / "fresh_narrow_degree2_ptf_audit.csv", selected)
    cut = np.array([int(r["cutoff_train_count"]) for r in selected])
    counts = np.array([r["degree2_ptf_support"] for r in selected])
    print("窄终点", len(selected), "候选", sum(bool(r["counterexample_candidate_local_complete"]) for r in selected))
    for level in np.unique(cut):
        print(level, "支持项中位数", np.median(counts[cut == level]))
    print(spearmanr(cut, counts), kendalltau(cut, counts))
    rng = np.random.default_rng(2026082318)
    passed = 0
    for _ in range(64):
        b = np.zeros(256, dtype=np.uint8)
        b[rng.choice(256, 128, replace=False)] = 1
        passed += solve(x, b, False)
    print("随机平衡表可行", passed, "/64")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path, help="新目录，不覆盖输入")
    args = parser.parse_args()
    main(args.src, args.out)
