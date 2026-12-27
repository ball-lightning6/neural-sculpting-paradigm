"""E23：按语义格汇总阈值 0.02 下的未见样本后验。"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def cells(src):
    df = pd.read_csv(src)
    train = df.is_training_sample.astype(str).str.lower()
    if not train.isin(["true", "false", "0", "1"]).all():
        raise ValueError("无法识别 is_training_sample")
    df = df[np.isclose(df.threshold, .02) & train.isin(["false", "0"])].copy()
    if df.empty or not df.target_name.isin(["mux3","parity2"]).all():
        raise ValueError("没有匹配的 parity2/mux3 记录，检查输入和阈值")
    mux = df.target_name.eq("mux3")
    conflict = df.relevant_cell.isin([1, 2, 5, 6])
    df["cell_kind"] = np.where(mux & conflict, "selector_conflict", np.where(mux, "ordinary", "parity_cell"))
    col = "posterior_probability_target"
    return df.groupby(["sampling_protocol", "target_name", "cell_kind", "relevant_cell"], as_index=False).agg(
        posterior_target_mean=(col,"mean"), posterior_target_min=(col,"min"),
        posterior_target_max=(col,"max"), row_count=(col,"size"))


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("predictions", type=Path, help="主采样程序生成的 posterior_predictions.csv")
    ap.add_argument("out", type=Path, help="新 CSV 文件名")
    args = ap.parse_args()
    result = cells(args.predictions)
    result.to_csv(args.out, mode="x", index=False, lineterminator="\n")
    print(args.out, len(result), "行")
