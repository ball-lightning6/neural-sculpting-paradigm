"""E30：按 replica 配对；三对按固定顺序共用一个随机数流。"""
import argparse
import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import stats


def observations(path, name):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as z:
            files = [p for p in z.namelist() if Path(p).name == name]
            if len(files) != 1:
                raise ValueError(f"{path}: 应当恰有一份 {name}")
            path = io.BytesIO(z.read(files[0]))
    elif path.is_dir():
        path = path / name
    with np.load(path, allow_pickle=False) as z:
        mass = z["target_exact"].mean(1)
        if mass.shape != (16,):
            raise ValueError("本次实验每个条件须有按相同顺序排列的 16 个 replica")
        print("AND", mass.mean(), "BCE", z["raw_bce"].mean(), "R", z["half_norm"].mean(),
              "函数数", len(np.unique(z["packed_full_predictions"].reshape(-1, 32), axis=0)))
    return mass


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("zero", type=Path, help="无衰减，BCE 0.00268")
    ap.add_argument("middle", type=Path, help="lambda=5e-5，J=0.0160")
    ap.add_argument("high", type=Path, help="lambda=1e-4，J=0.0211")
    args = ap.parse_args()
    mass = {
        "0": observations(args.zero, "no_wd_static_observables.npz"),
        "5e-5": observations(args.middle, "l2_static_observables.npz"),
        "1e-4": observations(args.high, "l2_static_observables.npz"),
    }
    rng = np.random.default_rng(20260901)
    for lo, hi in [("0","5e-5"), ("5e-5","1e-4"), ("0","1e-4")]:
        diff = mass[hi] - mass[lo]
        boot = diff[rng.integers(0,16,(200000,16))].mean(1)
        print(lo, "->", hi, "百分点", 100*diff.mean(), "正向", int((diff > 0).sum()),
              "95% CI", 100*np.quantile(boot,[.025,.975]),
              "paired t p", stats.ttest_rel(mass[hi],mass[lo]).pvalue,
              "Wilcoxon p", stats.wilcoxon(diff).pvalue)


if __name__ == "__main__":
    main()
