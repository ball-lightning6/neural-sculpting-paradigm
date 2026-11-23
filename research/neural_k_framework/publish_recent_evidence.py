"""整理11月23日网页的白名单附件和图；不训练、不采样、不复制权重。"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
OUT = ROOT / "supplementary/updates_20261123"
REPORTS = [
    "architecture_bias_bits_demo_20261111/RESULTS_ZH.md",
    "architecture_bias_bits_demo_20261111/ADDITION_LAYOUT_RESULTS_ZH.md",
    "rule110_intermediate_hint_20261112/RESULTS_ZH.md",
    "norm_response_reanalysis_20261115/REPORT_ZH.md",
    "norm_pair_smc_20261115/RESULTS_ZH.md",
    "norm_pair_smc_20261115/MIXTURE_CHECK_ZH.md",
    "mod97_same_quotient_20261119/README_ZH.md",
    "mod97_same_quotient_20261119/analysis_20261119/RESULTS_ZH.md",
    "mnist10_tiny_smc_20261114/RESULTS_2000_ZH.md",
    "mnist10_tiny_smc_20261114/LOSS_SHELLS_ZH.md",
    "mnist_counterlabel_volume_20261116/fit_check/COMPARISON_ZH.md",
    "rule30_pseudolabel_20261120/analysis/RESULTS_ZH.md",
    "rule30_pseudolabel_filter_20261120/analysis/RESULTS_ZH.md",
    "rule30_pseudolabel_filter_20261120/PROTOCOL_ZH.md",
]
SOURCES = {
    "architecture_bias_bits_demo_20261111": ["experiment.py", "worker.py", "verify.py", "addition_layouts.py", "analyze.py", "analyze_addition_layouts.py"],
    "rule110_intermediate_hint_20261112": ["experiment.py", "analyze.py"],
    "norm_response_reanalysis_20261115": ["analyze.py", "refine.py"],
    "norm_pair_smc_20261115": ["paced_entry.py", "analyze.py", "diagnose_mixture.py"],
    "mod97_same_quotient_20261119": ["experiment.py", "data.py", "model.py", "legacy_power.py", "historical_baseline.json", "requirements.txt", "test_experiment.py", "verify_package.py"],
    "mnist10_tiny_smc_20261114": ["pilot.py", "expanded.py", "long_run.py", "extend_001.py", "summarize_2000.py", "compare_loss_shells.py"],
    "rule30_pseudolabel_20261120": ["experiment.py", "run_refined.py", "analyze.py", "diagnose_confidence.py", "diagnose_label_detection.py"],
    "rule30_pseudolabel_filter_20261120": ["experiment.py", "analyze.py"],
}
FIGURES = {
    "scaffolding.png": "rule110_intermediate_hint_20261112/runs/steps6_hint3_lr0005/learning_curves.png",
    "same_quotient.png": "mod97_same_quotient_20261119/analysis_20261119/comparison.png",
}


def fingerprint(path: Path) -> dict:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": path.relative_to(REPO).as_posix(), "bytes": path.stat().st_size, "sha256": digest}


def save(fig, name: str) -> None:
    fig.savefig(OUT / "figures" / name, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def make_figures(data: dict, seeds: dict) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.labelcolor": "#243436", "text.color": "#243436"})
    colors = ["#3566a5", "#008b8b", "#bd4542", "#797979"]
    fig, ax = plt.subplots(figsize=(8, 4.2), layout="constrained")
    rows = data["architecture"]["rows"]
    x = np.arange(2)
    for i, name in enumerate(["mlp", "cnn"]):
        values = [row[f"{name}_exact_percent"] for row in rows]
        ax.bar(x + (i - .5) * .32, values, .32, color=colors[i], label=name.upper(),
               yerr=[row[f"{name}_sd"] for row in rows], capsize=4)
    ax.set(xticks=x, xticklabels=["Original order", "Fixed shuffle"], ylim=(0, 110),
           ylabel="Test exact accuracy (%)", title="Rule30: same information, different layout (n=384)")
    ax.legend(loc="lower left")
    save(fig, "architecture.png")

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    values = [seeds["means"][key] for key in ["sgd64_vs_sgd64_pp", "smc_vs_sgd64_pp", "smc_vs_sgd128_pp"]]
    ax.barh(["SGD 64 vs SGD 64", "SMC vs SGD 64", "SMC vs SGD 128"], values, color=colors[:3])
    for i, value in enumerate(values):
        ax.text(value + .08, i, f"{value:.2f}", va="center")
    ax.set(xlim=(0, 6.5), xlabel="Mean per-image frequency difference (percentage points)",
           title="A within-SGD reference for E36")
    ax.invert_yaxis()
    save(fig, "seed_baseline.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    rows = data["norm_response"]["spheres"]
    radii = [row["radius"] for row in rows]
    axes[0].plot(radii, [row["A_mass_advantage_bits"] for row in rows], "o-", color=colors[0])
    axes[0].set(xlabel="Fixed radius", ylabel="log2(V_A / V_B), bits", title="A's relative mass advantage")
    for i, name in enumerate(["A", "B"]):
        axes[1].plot(radii, [row[f"c_{name}"] for row in rows], "o-", color=colors[i], label=name)
    axes[1].set(xlabel="Fixed radius", ylabel="Window coefficient", title="BCE 0.01 to 0.001")
    axes[1].legend()
    save(fig, "norm_response.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained", gridspec_kw={"width_ratios": [1.45, 1]})
    rows = data["mnist"]["clean_accuracy_percent"]
    for i, (key, label) in enumerate([("pool0", "SMC pool 0"), ("pool1", "SMC pool 1"), ("sgd", "SGD"), ("adam", "Adam")]):
        axes[0].plot(range(4), [row[key] for row in rows], "o-", color=colors[i], label=label)
    axes[0].set(xticks=range(4), xticklabels=["0.30", "0.10", "0.03", "0.01"], ylim=(87, 95),
                xlabel="Training CE upper bound", ylabel="Mean test accuracy (%)", title="Clean MNIST, n=2,000")
    axes[0].legend(fontsize=9, loc="lower right")
    scores = data["mnist"]["noise_diagnostics"]
    axes[1].bar(["1,000 true\n+ 50 wrong", "950 true\n+ 50 wrong"], [r["auc_rounded"] for r in scores], color=colors[:2])
    axes[1].set(ylim=(0, 1.08), ylabel="Wrong-label detection AUROC", title="Saved stronger-budget runs")
    for i, row in enumerate(scores):
        axes[1].text(i, row["auc_rounded"] + .025, f'{row["auc_rounded"]:.3f}', ha="center")
    save(fig, "mnist.png")

    fig, ax = plt.subplots(figsize=(9, 4.7), layout="constrained")
    group = data["pseudolabel"]
    for i, (name, values) in enumerate(group["exact_percent"].items()):
        ax.plot(range(7), values, "o-", color=colors[i], label=name)
    ax.set(xticks=range(7), xticklabels=group["stages"], ylim=(55, 96), ylabel="Blind-test 30-bit exact accuracy (%)",
           title="Rule30: 784 original true labels, 16 paired parent models")
    ax.legend(fontsize=10, loc="upper left")
    save(fig, "pseudolabel.png")


def check_noise_archive(downloads: Path, data: dict) -> dict:
    path = downloads / "run5090_smc1000_ladder_results.zip"
    checked = []
    with zipfile.ZipFile(path) as archive:
        root = "run5090_smc1000_ladder/"
        runs = json.loads(archive.read(root + "summary.json"))["completed_runs"]
        for expected in data["mnist"]["noise_diagnostics"]:
            selected = [r for r in runs if r["case"] == expected["case"] and r["effort"] == 1]
            if len(selected) != 1:
                raise ValueError("Expected one completed stronger-budget run per noisy case")
            run = selected[0]
            name = root + "pools/" + run["run_id"] + "/per_sample.csv"
            raw = archive.read(name)
            rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
            positive = np.array([float(r["ce"]) for r in rows if r["is_wrong"] == "True"])
            negative = np.array([float(r["ce"]) for r in rows if r["is_wrong"] != "True"])
            auc = float(((positive[:, None] > negative).sum() + .5 * (positive[:, None] == negative).sum()) / (len(positive) * len(negative)))
            ratio = float(positive.mean() / negative.mean())
            top = sorted(rows, key=lambda r: float(r["ce"]), reverse=True)[:50]
            hits = sum(r["is_wrong"] == "True" for r in top)
            assert len(positive) == 50 and round(auc, 3) == expected["auc_rounded"]
            assert round(ratio, 1) == expected["ce_ratio_rounded"] and hits == expected["wrong_in_top50"]
            checked.append({"case": run["case"], "run_id": run["run_id"], "auc": auc, "ce_ratio": ratio,
                            "wrong_in_top50": hits, "csv_sha256": hashlib.sha256(raw).hexdigest()})
    return {"archive": path.name, "checks": checked, "volume_fields_intentionally_omitted": True}


def main() -> None:
    data = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    seeds = json.loads((OUT / "seed_baseline.json").read_text(encoding="utf-8"))
    (OUT / "figures").mkdir(exist_ok=True)
    inputs = [REPO / "research" / path for path in REPORTS]
    copied = []
    for name, relative in FIGURES.items():
        source = REPO / "research" / relative
        shutil.copy2(source, OUT / "figures" / name)
        copied.append(fingerprint(source))
    make_figures(data, seeds)
    snapshots = []
    with zipfile.ZipFile(OUT / "sources.zip", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for directory, names in SOURCES.items():
            for name in names:
                path = REPO / "research" / directory / name
                record = fingerprint(path)
                if record["bytes"] > 2 * 1024 * 1024:
                    raise ValueError(f"Unexpectedly large source: {path}")
                info = zipfile.ZipInfo(record["path"], (2026, 11, 23, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                archive.writestr(info, path.read_bytes())
                snapshots.append(record)
        for language in ("zh", "en"):
            path = OUT / f"SOURCES_{language}.md"
            info = zipfile.ZipInfo(path.name, (2026, 11, 23, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    provenance = {"date": "2026-11-23", "baseline": "c7626b8", "report_sources": [fingerprint(path) for path in inputs],
                  "unchanged_figure_sources": copied, "source_snapshots": snapshots,
                  "seed_baseline": {key: seeds[key] for key in ["archive", "archive_sha256", "means", "method"]},
                  "noise_recomputation": check_noise_archive(Path("E:/Downloads"), data),
                  "scope": "Website curation and CPU-only recomputation; no training or SMC. Unstable MNIST K estimates excluded."}
    (OUT / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(list((OUT / 'figures').glob('*.png')))} figures and {len(snapshots)} source snapshots")


if __name__ == "__main__":
    main()
