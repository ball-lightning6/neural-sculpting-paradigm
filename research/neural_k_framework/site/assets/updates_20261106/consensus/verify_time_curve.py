"""检查历史agreement汇总与双语表格，不训练或重算逐模型预测。"""

import csv
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parent
COLUMNS = (
    "train_bit_accuracy",
    "probe_bit_accuracy",
    "probe_exact_accuracy",
    "direct_pairwise_agreement",
)
STEPS = (0, 40, 100, 150, 200, 400, 3000)


def main():
    curve = HERE / "grokking_agreement_time_axis_curve.csv"
    metadata = HERE / "grokking_agreement_time_axis_metadata.json"
    with curve.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    meta = json.loads(metadata.read_text(encoding="utf-8"))
    steps = [int(row["step"]) for row in rows]
    assert steps == sorted(set(steps)) == meta["eval_steps"]
    assert steps[-1] == meta["max_steps"] == 3000
    assert meta["train_count"] == 3000 and meta["probe_count"] == 5000
    assert meta["model_seeds"] == list(range(8))
    for row in rows:
        for column in COLUMNS:
            value = float(row[column])
            assert math.isfinite(value) and 0 <= value <= 1
    by_step = {int(row["step"]): row for row in rows}
    for language in ("zh", "en"):
        doc = (HERE / f"README_{language}.md").read_text(encoding="utf-8")
        table = doc.split("<!-- T09 -->", 1)[1].split("<!-- P38 -->", 1)[0]
        actual = [
            [cell.strip() for cell in line.strip().strip("|").split("|")]
            for line in table.splitlines()
            if line.startswith("|") and line.split("|")[1].strip().isdigit()
        ]
        expected = [
            [str(step)] + [f"{100 * float(by_step[step][key]):.4f}" for key in COLUMNS]
            for step in STEPS
        ]
        assert actual == expected, language
    assert float(by_step[40]["direct_pairwise_agreement"]) > float(by_step[100]["direct_pairwise_agreement"])
    assert float(by_step[3000]["direct_pairwise_agreement"]) > float(by_step[40]["direct_pairwise_agreement"])
    print(json.dumps({
        "status": "passed",
        "rows": len(rows),
        "table_steps": list(STEPS),
        "historical_depth_name_mismatch_preserved": (
            meta["task_name"] == "rule30_layer1" and "layer2" in meta["dataset_path"]
        ),
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (curve, metadata)},
        "new_training": False,
        "new_smc": False,
        "per_model_predictions_recomputed": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
