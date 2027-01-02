"""按白名单从本次 CPU 复算目录导出统计表与按群体平均的响应，不拷贝模型。"""
import argparse
from pathlib import Path
import shutil

import numpy as np

from returned_secondary import load
from returned_controls import filter_maps, maps
from local_holdout import norm

ROOT = Path(__file__).resolve().parent
TABLES = {
    "report": [
        "pool_audit.csv",
        "budget.csv",
        "prediction.csv",
        "mean_pairs.csv",
        "contrasts.csv",
        "ab_check.csv",
        "extra_retrieval.csv",
        "pixel_control.csv",
    ],
    "report/channels": [
        "summary.csv",
        "channel_similarity.csv",
        "channel_contrasts.csv",
        "channel_validity.csv",
        "features.npz",
    ],
    "report/norms": ["rms.csv", "balance.csv", "balance_intervals.csv"],
    "init_report": ["training.csv", "comparisons.csv", "intervals.csv", "reuse_checks.csv"],
}


def export(dest):
    report = ROOT / 'report'
    if not (ROOT / 'init_report' / 'audit.json').exists():
        raise FileNotFoundError('请先完成 evaluate.py init 的全部核验。')
    means, ink, pics, labels, ids = load(report)
    # 首 4 个 8 是固定的示例。检索和相似度使用所有 200 个查询。
    data = dict(
        ids=ids,
        labels=labels,
        examples=pics[labels == 8][:4],
        prototype=norm(filter_maps(maps(pics, labels), ink, 'residual')),
    )
    for group, metrics in means.items():
        for name in ('gram', 'residual3', 'occlusion'):
            if name == 'residual3' and group == 'P':
                continue
            v = norm(metrics[name])
            # 对称 Gram 只留上三角，复算时还原对称矩阵。
            data[group + '_' + name] = (
                v if name == 'occlusion' else v.reshape(200, 200)[np.triu_indices(200)]
            )
    dest.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(dest / 'responses.npz', **data)
    for subdir, files in TABLES.items():
        for name in files:
            shutil.copyfile(ROOT / subdir / name, dest / name)
    print('仅导出本轮统计与作图数据：', dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest', type=Path, help='尚不存在的输出目录')
    export(parser.parse_args().dest)
