"""11月23日选定增补的源稿、轻量附件和公开编号。"""

from __future__ import annotations

import hashlib
import re
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UPDATE_ROOT = ROOT / "supplementary" / "updates_20261123"

EXTENSIONS = {
    "e16": ("scaffolding", "rule110-intermediate"),
    "e31": ("same_quotient", "same-quotient"),
    "e33": ("architecture", "architecture-encoding"),
    "e36": ("seed_baseline", "sgd-self-comparison"),
    "e37": ("norm_response", "norm-response"),
}

NEW_EXPERIMENTS = (
    ("E39", "MNIST十分类、错标与逐样本loss", "MNIST classification, label noise, and per-example loss",
     "experiments/e39.html", "硬阈值SMC与训练对照、错标诊断、体积边界，以及联合压缩的条件成本联系。",
     "Hard-threshold SMC versus training, noise diagnostics, volume limits, and conditional coding in joint compression."),
    ("E40", "伪标签自训练与loss筛噪", "Self-training and loss-based pseudo-label filtering",
     "experiments/e40.html", "保留原始真标签，比较直接续训、自训练、高loss屏蔽和等量随机屏蔽。",
     "Preserving original labels while comparing continued training, self-training, loss filtering, and random masking."),
)
NEW_TOPICS = {"e39": "mnist", "e40": "pseudolabel"}
TOPICS = tuple(value[0] for value in EXTENSIONS.values()) + tuple(NEW_TOPICS.values())


def required_files() -> list[Path]:
    documents = [UPDATE_ROOT / f"INDEX_{language}.md" for language in ("zh", "en")]
    documents += [UPDATE_ROOT / topic / f"README_{language}.md"
                  for topic in TOPICS for language in ("zh", "en")]
    documents += [UPDATE_ROOT / f"SOURCES_{language}.md" for language in ("zh", "en")]
    figures = ("architecture", "scaffolding", "same_quotient", "norm_response",
               "seed_baseline", "mnist", "pseudolabel")
    documents += [UPDATE_ROOT / "figures" / f"{name}.png" for name in figures]
    return documents + [UPDATE_ROOT / name for name in (
        "results.json", "provenance.json", "sources.zip", "seed_baseline.csv",
        "seed_baseline.json", "recompute_seed_baseline.py")]


def document(topic: str, language: str, prefix: str, nav_prefix: str) -> str:
    path = UPDATE_ROOT / topic / f"README_{language}.md" if topic else UPDATE_ROOT / f"INDEX_{language}.md"
    source = path.read_text(encoding="utf-8")
    return (source.replace("{{assets}}", f"{prefix}assets/updates_20261123/")
            .replace("{{root}}", nav_prefix))


def related_notice(slug: str, language: str, prefix: str) -> str:
    related = {
        "e08": ("e16.html#rule110-intermediate", "Rule110中间监督：直接学习也能成功时", "Rule110 intermediate supervision when direct learning also succeeds"),
        "e09": ("e40.html", "伪标签、loss筛噪与随机屏蔽对照", "Pseudo-labels, loss filtering, and random masking"),
        "e15": ("e31.html#same-quotient", "同商混合：无幅度正则的额外约束", "Same-quotient constraints without amplitude regularization"),
        "e27": ("e31.html#same-quotient", "同商混合输入与更早泛化", "Same-quotient mixed inputs and earlier generalization"),
        "e25": ("e39.html", "另见MNIST十分类硬阈值SMC；不与HMC目标混同", "See also ten-class MNIST hard-threshold SMC, with a distinct target from HMC"),
        "e26": ("e39.html", "另见MNIST十分类与错标诊断", "See also ten-class MNIST and noise diagnostics"),
        "e28": ("e39.html", "另见MNIST错标诊断与体积估计边界", "See also MNIST noise diagnostics and volume-estimation limits"),
    }
    if slug not in related:
        return ""
    href, zh, en = related[slug]
    label = zh if language == "zh" else en
    return f'<p class="ledger-path related-update"><a href="{prefix}experiments/{href}">{label}</a></p>'


def prepend_extension(source: str, slug: str, language: str, prefix: str, nav_prefix: str) -> str:
    if slug not in EXTENSIONS:
        return source
    topic, _anchor = EXTENSIONS[slug]
    extension = document(topic, language, prefix, nav_prefix)
    extension = re.sub(r"(?m)^(#{1,5}) ", r"\1# ", extension)
    match = re.match(r"\A\s*# [^\n]+\n", source)
    heading = match[0] if match else ""
    old = source[match.end():] if match else source
    label = "此前实验与原始说明" if language == "zh" else "Earlier experiments and original account"
    overview = "本次增补总览" if language == "zh" else "Overview of this update"
    return (heading + f"\n[{overview}]({nav_prefix}research-updates-latest.html)\n\n" + extension
            + f"\n\n---\n\n## {label} {{#earlier-record}}\n\n" + old)


def latest_notice(language: str, prefix: str) -> str:
    label = "11月23日：新增实验与复核" if language == "zh" else "November 23: new experiments and checks"
    text = ("架构与编码、解耦提示、同商约束、MNIST及伪标签。" if language == "zh" else
            "Architecture and encoding, intermediate supervision, same-quotient constraints, MNIST, and pseudo-labels.")
    return (f'<nav class="ledger-path latest-update" aria-label="{label}">'
            f'<a href="{prefix}research-updates-latest.html"><strong>{label}</strong></a><span>{text}</span></nav>')


def copy_assets(site_root: Path) -> None:
    """只复制明确整理的附件；不读取原始权重或整个实验工作目录。"""
    destination = site_root / "assets" / "updates_20261123"
    allowed = {".md", ".json", ".csv", ".py", ".png", ".zip", ".txt"}
    published = []
    for source in sorted(UPDATE_ROOT.rglob("*")):
        if not source.is_file() or "__pycache__" in source.parts or source.suffix not in allowed:
            continue
        if source.stat().st_size > 20 * 1024 * 1024:
            raise RuntimeError(f"增补附件超过20MiB：{source}")
        target = destination / source.relative_to(UPDATE_ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        published.append(target)
    package = destination / "evidence.zip"
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in published:
            if path.name == "evidence.zip":
                continue
            info = zipfile.ZipInfo(path.relative_to(destination).as_posix(), (2026, 11, 23, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, path.read_bytes())


def manifest() -> dict:
    return {
        "baseline": "c7626b8",
        "through": "2026-11-23",
        "entry": {"zh-CN": "research-updates-latest.html", "en": "en/research-updates-latest.html"},
        "new_experiment_ids": [entry[0] for entry in NEW_EXPERIMENTS],
        "extended_experiments": {slug.upper(): {"topic": topic, "anchor": anchor}
                                 for slug, (topic, anchor) in EXTENSIONS.items()},
        "evidence": "assets/updates_20261123/evidence.zip",
        "related_work": {
            "anchor": "experiments/e39.html#conditional-code-cost",
            "references": ["Language Trees and Zipping (2002)", "Shannon Information and Kolmogorov Complexity (2004)"],
            "status": "Related-work interpretation, not a new experiment",
        },
        "method_discussions": {
            "architecture_distance": "experiments/e33.html#architecture-distance",
            "status": "KL, JS, TV, and Wasserstein outlined; no new distance measurement",
        },
        "excluded": ["Unstable deep-tail MNIST volume estimates", "Unresolved deletion-effect claims"],
        "source_sha256": {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                          for path in required_files()},
    }
