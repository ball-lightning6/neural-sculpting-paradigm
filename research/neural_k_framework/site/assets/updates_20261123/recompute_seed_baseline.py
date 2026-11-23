"""只读E36归档，精确复算128个SGD种子的等分基线；不训练网络。"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np


def predictions(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as item:
        shape = tuple(item["prediction__shape"].tolist())
        if str(item["prediction__dtype"]) != "|u1":
            raise ValueError(f"Unexpected prediction dtype: {name}")
        result = np.unpackbits(item["prediction__packbits"], bitorder="little",
                               count=math.prod(shape)).reshape(shape)
        if result.shape[1] != 2048:
            raise ValueError(f"Unexpected test size: {name}")
        return result


def recompute(path: Path) -> dict:
    n, half = 128, 64
    count_grid = np.arange(n + 1)
    half_grid = np.arange(half + 1)
    probability = np.zeros((n + 1, half + 1))
    for k in count_grid:
        for t in range(max(0, half - (n - k)), min(half, k) + 1):
            probability[k, t] = math.comb(int(k), t) * math.comb(int(n - k), half - t) / math.comb(n, half)
    np.testing.assert_allclose(probability.sum(axis=1), 1)
    self_difference = (probability * np.abs(2 * half_grid[None, :] - count_grid[:, None]) / half).sum(axis=1)
    rows = []
    with zipfile.ZipFile(path) as archive:
        for partition in range(3):
            for seed in range(3):
                condition = f"cnn_w4__partition{partition}_seed{seed}_n32"
                root = f"cv/original_static/{condition}/"
                sgd = predictions(archive, root + "sgd_bce_0p003.review.npz")
                if sgd.shape != (128, 2048):
                    raise ValueError(condition)
                k = sgd.sum(axis=0).astype(int)
                pools = np.stack([predictions(archive, root + f"replica_{r}/bce_0p003.review.npz").mean(axis=0)
                                  for r in range(4)])
                q = pools.mean(axis=0)
                rows.append({
                    "condition": condition,
                    "sgd64_vs_sgd64_pp": float(100 * self_difference[k].mean()),
                    "smc_vs_sgd64_pp": float(100 * (probability[k] * np.abs(half_grid[None, :] / half - q[:, None])).sum(axis=1).mean()),
                    "smc_vs_sgd128_pp": float(100 * np.abs(sgd.mean(axis=0) - q).mean()),
                })
    keys = [key for key in rows[0] if key != "condition"]
    means = {key: float(np.mean([row[key] for row in rows])) for key in keys}
    np.testing.assert_allclose([means[key] for key in keys], [4.22, 5.37, 4.93], atol=0.006, rtol=0)
    assert all(row["smc_vs_sgd64_pp"] > row["sgd64_vs_sgd64_pp"] for row in rows)
    return {"archive": path.name, "archive_sha256": hashlib.file_digest(path.open("rb"), "sha256").hexdigest(),
            "conditions": rows, "means": means, "units": "percentage points",
            "method": "exact hypergeometric expectation over all equal splits of existing SGD seeds"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, default=Path.cwd())
    args = parser.parse_args()
    result = recompute(args.archive)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "seed_baseline.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    with (args.output / "seed_baseline.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=result["conditions"][0].keys())
        writer.writeheader()
        writer.writerows(result["conditions"])
    print(json.dumps(result["means"], indent=2))


if __name__ == "__main__":
    main()
