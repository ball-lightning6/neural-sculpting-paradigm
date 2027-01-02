from __future__ import annotations

import html
import json
import os
import re
import shutil
import unicodedata
import zipfile
from dataclasses import dataclass
from pathlib import Path

from markdown import Markdown
from markdown.extensions.toc import TocExtension

from experiments_en import EXPERIMENTS_EN
import site_updates_20261123 as recent_updates


ROOT = Path(__file__).resolve().parent
EXPERIMENT_ROOT = ROOT / "experiments"
SITE_ROOT = ROOT / "site"
WEB_ASSETS = ROOT / "web_assets"
FIGURE_ROOT = ROOT / "assets" / "figures"
NOVEMBER_ROOT = ROOT / "supplementary" / "updates_20261106"
READER_TOPICS = {"geometry", "consensus", "scaffolding", "training_controls"}
VOLUME_TABLES = (
    "freeze.csv", "directions.csv", "window.csv", "caps.csv", "depth.csv",
    "geometry.csv", "forecast.csv",
    "interventions.csv", "balance.csv", "reciprocal.csv", "reuse.csv", "mnist.csv", "digit_pairs.csv",
    "groups.csv", "response.csv", "resources.csv", "margins.csv", "reserves.csv",
    "sharing.csv", "sharing_nodes.csv", "budgets.csv", "transport.csv",
    "stress.csv", "normalization.csv", "five.csv", "cnn.csv", "cnn_steps.csv", "cnn_integral.csv",
    "order.csv", "completions.csv", "duels.csv", "pairing.csv",
    "radii.csv", "width.csv", "equivalent.csv",
    "coordination.csv", "adoption.csv", "edge_powers.csv", "coverage.csv", "mixing.csv",
    "gate_rules.csv", "gate_windows.csv", "gate_votes.csv",
    "norm_spheres.csv", "norm_calibration.csv", "norm_holdout.csv", "norm_transfer.csv",
    "norm_layers.csv", "norm_optimizers.csv", "norm_init.csv",
)
FEATURE_TABLES = (
    "tasks.csv", "heads.csv", "routes.csv", "drift.csv", "ablation.csv",
    "swap.csv", "exact.csv", "twins.csv", "twins_flip.csv",
    "geometry.csv", "counts.csv", "permutation.csv", "offsets.csv",
    "usefulness.csv", "branches.csv", "effects.csv", "breakdown.csv", "votes.csv", "pressure.csv",
    "complements.csv", "ring.csv", "ring_subsets.csv", "reconnections.csv", "unit_swap.csv",
)
STUDY_SUPPORT = ("check.py", "figures.py", "guide_zh.md", "guide_en.md")
CHECK_AND_NOTES = ("check.py", "guide_zh.md", "guide_en.md")
# 与结果复核包分开。只取运行所需的顶层源文件，不递归打包 work/ 或实验产物。
RUN_SOURCES = {
    "mnist_cnn_features": (
        "README.md", "dataset.py", "prepare.py", "model.py", "sampler.py", "deliver.py",
        "run.py", "verify_zip.py", "test_law.py", "train_model.py", "train_refs.py",
        "train_init.py", "train_reuse.py", "analyze.py", "local_holdout.py",
        "returned_pairs.py", "returned_tests.py", "returned_secondary.py", "returned_controls.py",
        "returned_channels.py", "verify_channels.py", "channel_pairs.py", "channel_similarity.py",
        "channel_pair_check.py", "returned_norms.py", "norm_balance.py", "check_norms.py",
        "score_init.py", "score_reuse.py", "summarize_init.py", "check_init.py", "evaluate.py",
        "export.py", "smoke.py",
        "sweep_inputs.py", "sweep_features.py", "sweep_stats.py", "sweep_compare.py",
        "sweep_projection.py",
    ),
    "tinystories": ("README.md", "prepare.py", "paths.py", "sample.py", "engine.py",
                    "runtime.py", "model.py", "fit.py", "sgd.py", "metrics.py", "evaluate.py",
                    "sgd_eval.py", "sweep.py", "weight_analysis.py", "summarize.py", "export.py", "smoke.py"),
    "rule_restrictions": ("README.md", "plan.json", "reproduce.py", "order_run.py",
                          "order_tasks.py", "order_tables.py", "lights_exception.py",
                          "guard.py", "nvapi_readonly.py"),
}
DECEMBER_TOPICS = {
    "tinystories": ("TinyStories 续写对照", "TinyStories continuations"),
    "rule_restrictions": ("任务复杂度与样本量", "Task complexity and sample size"),
    "interpretability": ("可解释性与表达长度", "Interpretability and description length"),
}
INDEPENDENT_TOPICS = {
    "mnist_cnn_features": ("MNIST CNN 特征与干预", "MNIST CNN features and interventions"),
    **DECEMBER_TOPICS,
}
STUDY_DATES = {"static_volume": "2026-12-24", "static_features": "2026-12-21",
               "mnist_cnn_features": "2027-01-02",
               **dict.fromkeys(DECEMBER_TOPICS, "2026-12-27")}
# 一个专题对应中英两页。压缩包只收入数据、字段说明与重算脚本，不含实验工作目录。
STUDIES = {
    "mnist_cnn_features": (
        ("pool_audit.csv", "budget.csv", "prediction.csv", "mean_pairs.csv", "contrasts.csv",
         "ab_check.csv", "extra_retrieval.csv", "pixel_control.csv", "summary.csv",
         "channel_similarity.csv", "channel_contrasts.csv", "channel_validity.csv", "features.npz",
         "rms.csv", "balance.csv", "balance_intervals.csv", "training.csv", "comparisons.csv",
         "intervals.csv", "reuse_checks.csv", "responses.npz", "check_sweep.py", "sweep_figures.py",
         "sweep_trace.csv", "sweep_means.csv", "sweep_pools.csv", "sweep_matched.csv",
         "sweep_changes.csv", "sweep_geometry.csv", "sweep_population.csv", "sweep_retrieval.csv",
         "sweep_motion.csv", "sweep_core_pairs.csv", "sweep_channel_pairs.csv", "sweep_probes.csv",
         "sweep_endpoint_tests.csv", "sweep_initialization.csv", "sweep_projection.csv",
         "sweep_projection_full_endpoint.csv", "sweep_vectors.npz") + STUDY_SUPPORT,
        ("handwriting", "pairs", "channels", "occlusion", "initialization", "path_accuracy",
         "path_features", "path_handwriting", "path_channels", "path_initialization"),
    ),
    "static_volume": (VOLUME_TABLES + STUDY_SUPPORT, ("window", "sharing", "cnn", "graphs", "coordination", "norms", "gates", "duel", "mnist")),
    "static_features": (FEATURE_TABLES + STUDY_SUPPORT, ("switch", "cooperation", "transfer", "geometry", "path")),
    "tinystories": (("performance.csv", "stories_335.csv", "token_bands.csv", "token_ranks.csv",
                     "temperature.csv", "ratings.csv", "samples.json", "plot.py") + CHECK_AND_NOTES,
                    ("performance", "tokens")),
    "rule_restrictions": (("runs.csv", "lights.csv") + CHECK_AND_NOTES, ("restriction", "lights")),
    "interpretability": (("digits.csv", "votes.csv", "rules.csv", "prior.csv", "logpair.py",
                          "run.py", "plot.py") + CHECK_AND_NOTES, ("windows",)),
}
STUDY_DESCRIPTIONS = {
    "mnist_cnn_features": (
        "固定训练损失上界，用 24 个静态采样池预测 SGD 和 Adam 对新笔迹的表征与遮挡响应，再检验通道干预和初始化的影响。",
        "Can 24 static sampling pools predict how SGD and Adam represent unseen handwriting and respond to occlusion? Tests include channel interventions and initialization controls.",
    ),
    "tinystories": (
        "100 万参数，100 万训练目标。把采样、SGD 和 AdamW 放在相近的训练损失下，比较它们怎样续写同一个故事。",
        "One million parameters and one million training targets. Compare how sampling, SGD and AdamW continue the same story at similar training loss.",
    ),
    "rule_restrictions": (
        "五类合成任务，216 次训练。改变规则而保持输入不变，看多少数据能让网络学会回答新题。",
        "Five task families, 216 runs. Change the rule and keep the inputs fixed: how much data does a network need to answer new questions?",
    ),
    "interpretability": (
        "能逐步复现一个系统，和能用几条熟悉的概念解释它，差在哪里？从计算复用、逻辑门谈到数学直觉。",
        "What separates reproducing a system step by step from explaining it in familiar concepts? From shared computations and logic gates to mathematical intuition.",
    ),
    "static_volume": (
        "同一函数的实现如何分担更高的精度要求？从四位规则、一维 CNN 和规则对决看指数窗口与架构偏好。",
        "How do internal solutions share the cost of higher precision? Four-bit rules, a 1D CNN and rule duels test the limits of exponential contraction.",
    ),
    "static_features": (
        "不追踪训练，能否预报网络会保留哪些特征，改变一些输出连接后又会怎样回答？用五位任务和 MNIST 检验。",
        "Can a static distribution predict which features a network retains and what happens when we flip selected output weights? Tests on a five-bit task and MNIST.",
    ),
}
READER_ASSETS = {
    **{stem: files + tuple(f"{plot}_{lang}.png" for plot in plots for lang in ("zh", "en"))
       for stem, (files, plots) in STUDIES.items()},
    "rule30_width": ("train_width_scan.py", "matched_crossings.csv", "check_width.py"),
    "rule30_lag": ("check_lag.py", "checkpoints.csv", "e11_gradients.csv", "e11_trajectory.csv",
                   "rule30_lag.png", "paired_1024.zip", "paired_1024.png"),
    "mod3_reproduction": ("original_sources.zip", "README_zh.md", "README_en.md"),
}

# 新专题沿用既有实验编号；源稿和轻量证据均有完整双语入口。
NOVEMBER_PAGES = (
    ("research_updates_20261106", "research-updates.html", "本轮研究进展", "Research updates",
     "10月27日之后的主干澄清、实验结果、负结果与尚未验证的方向。",
     "Clarifications, experimental findings, negative results, and open directions since October 27."),
    ("interpretation_update_20261106", "interpretation-update.html", "测度、幅度、复杂度与预测", "Measure, amplitude, complexity, and prediction",
     "区分表示存在、实现质量、收缩率、优化可达性与预测集中。",
     "Separating representability, implementation mass, contraction rates, reachability, and predictive concentration."),
    ("supplementary/updates_20261106/geometry/README", "update-geometry.html", "收缩、径向混合与局部几何", "Contraction, radial mixtures, and local geometry",
     "逐步要求网络答得更有把握，能达标的参数还剩多少？换一种抽参数的方法，答案会不会变？",
     "As we require more decisive answers, how often do weights still qualify? Does the answer change when we sample weights differently?"),
    ("supplementary/updates_20261106/scaffolding/README", "update-scaffolding.html", "解耦提示、样本效率与可达性", "Scaffolding, sample efficiency, and reachability",
     "训练时多教几步怎么算余数，测试时拿走提示。网络能不能用更少的练习题学会？",
     "Give intermediate remainders during training, then remove the hints at test time. Can the network learn from fewer practice questions?"),
    ("supplementary/updates_20261106/consensus/README", "update-consensus.html", "小训练集共识与训练分布边界", "Small-dataset consensus and training-distribution limits",
     "给不同的网络同样四道题，它们会怎样回答没见过的题？同一个网络在不同时刻还会改口吗？",
     "Train different networks on the same four examples. Do they agree on unseen inputs? Will one network change its own answers over time?"),
    ("supplementary/updates_20261106/training_controls/README", "update-training-controls.html", "目标幅度与范数训练干预", "Target-amplitude and norm training controls",
     "一道题要求网络复制最后一位，另一道题要求预测一行格子。前者改变目标分值，后者改变对权重大小的惩罚。",
     "One task copies the last input bit; another predicts a row of cells. We change the target score in the first and penalize weight sizes in the second."),
    ("supplementary/updates_20261106/related_work/README", "update-related-work.html", "相关工作与比较边界", "Related work and comparison boundaries",
     "loss-aware体积、软插值采样、预测校准与算法信息论方法。",
     "Loss-aware volume, soft interpolator sampling, predictive calibration, and algorithmic-information methods."),
)

NOVEMBER_EXPERIMENT_LINKS = {
    "e08": ("update-scaffolding.html",),
    "e16": ("update-scaffolding.html",),
    "e18": ("update-consensus.html", "interpretation-update.html"),
    "e21": ("update-consensus.html", "interpretation-update.html"),
    "e29": ("update-consensus.html",),
    "e30": ("update-training-controls.html",),
    "e31": ("update-training-controls.html", "interpretation-update.html"),
    "e32": ("update-consensus.html",),
    "e33": ("update-geometry.html",),
    "e36": ("update-consensus.html", "update-related-work.html"),
    "e37": ("update-geometry.html",),
}


def november_experiment_notice(slug: str, language: str, prefix: str) -> str:
    related = recent_updates.related_notice(slug, language, prefix)
    if slug == "e37":
        label = ("从球面体积预测 SGD 首次达标时的范数" if language == "zh"
                 else "From spherical volume to weight norms at the first SGD crossing")
        related += f'<p class="ledger-path study-links"><a href="{prefix}static-volume.html#sgd-norm">{label}</a></p>'
    if slug == "e11":
        label = ("看两条 loss 曲线：哪些种子最终在整个验证集上全对？" if language == "zh"
                 else "Compare the loss curves: which runs eventually get every validation example right?")
        return f'<p class="ledger-path"><a href="{prefix}width-double-descent.html#post-fit-generalization-lag">{label}</a></p>'
    if slug == "e34":
        label = ("4+4 位复核：把同一层换到另一臂，哪条规则会胜出？" if language == "zh"
                 else "Four bits per branch: does moving one layer change which rule wins?")
        return related + f'<p class="ledger-path study-links"><a href="{prefix}static-volume.html#duel-depth">{label}</a></p>'
    if slug == "e38":
        label = ("宽度与任务增益：可达到的上限和先验的集中" if language == "zh"
                 else "Width and task gain: attainable range versus concentration")
        more = f'<a href="{prefix}width-double-descent.html#width-concentration">{label}</a>'
        label = ("配套训练证据：增宽后，Rule30 需要多少样本？" if language == "zh"
                 else "Training comparison: how many Rule30 examples does a wider network need?")
        return f'<p class="ledger-path study-links"><a href="{prefix}width-double-descent.html#rule30-width-transition">{label}</a>{more}</p>'
    targets = NOVEMBER_EXPERIMENT_LINKS.get(slug, ())
    if not targets:
        return related
    titles = {row[1]: row[2 if language == "zh" else 3] for row in NOVEMBER_PAGES}
    label = "2026年11月增补" if language == "zh" else "November 2026 supplement"
    links = "".join(f'<a href="{prefix}{target}">{html.escape(titles[target])}</a>' for target in targets)
    return related + f'<nav class="ledger-path" id="update-20261106" aria-label="{label}"><span>{label}</span>{links}</nav>'


# 提交后新增的公开实验使用连续E编号，不把内部探索目录名当作实验编号。
POST_UPLOAD_EXPERIMENTS = (
    (
        "E31",
        "Loss 与幅度对齐",
        "Loss and output amplitude",
        "experiments/e31.html",
        "原版grokking、目标幅度、XOR/XOR-OR换序，以及无幅度正则的同商混合输入。",
        "Original grokking, amplitude controls, XOR/XOR-OR reversals, and same-quotient inputs without amplitude regularization.",
    ),
    (
        "E32",
        "随机记忆与跨层标定",
        "Random memory and cross-depth calibration",
        "experiments/e32.html",
        "一至三层的样本量扫描、系统曲率、幅度对齐与记忆定义的边界。",
        "Sample-size scans across one to three hidden layers, curvature, amplitude alignment, and limits of memory calibration.",
    ),
    (
        "E33",
        "跨架构联合输出体积",
        "Cross-architecture output volume",
        "experiments/e33.html",
        "跨架构体积与外部复杂度校准；Rule30输入shuffle和加法布局带来的样本需求换序。",
        "Cross-architecture volume and complexity calibration, plus sample-efficiency reversals under Rule30 shuffling and addition layouts.",
    ),
    (
        "E34",
        "条件规则决斗",
        "Conditional rule duel",
        "experiments/e34.html",
        "冻结的 4-bit Neural K 顺序预测 15 对规则在 5 个阈值上的 75 项判决。",
        "A frozen 4-bit Neural K ordering predicts 75 verdicts across 15 rule pairs and 5 thresholds.",
    ),
    (
        "E35",
        "Mod97 冻结函数决斗",
        "Frozen functions around grokking",
        "experiments/e35.html",
        "grokking 前后真实完整函数在新网络中的竞争偏好。",
        "A real pre-grokking function loses to the completed rule.",
    ),
    (
        "E36",
        "Peleg/G&C 与跨方法训练对照",
        "Peleg/G&C and cross-method training comparisons",
        "experiments/e36.html",
        "58条件、G&C与SGD/Adam/STP对照、宽CNN边界；新增SGD自身分歧基线。",
        "58 conditions, G&C and SGD/Adam/STP comparisons, wider-CNN limits, and a within-SGD disagreement baseline.",
    ),
    (
        "E37",
        "测度鲁棒性与 Gaussian 对应",
        "Measure robustness and Gaussian alignment",
        "experiments/e37.html",
        "多测度排序、固定半径收缩与范数响应；区分总体相关、局部反例和测度依赖。",
        "Rule ordering, fixed-radius contraction, and norm response, distinguishing broad correlations, local exceptions, and measure dependence.",
    ),
    (
        "E38",
        "宽深扫描与相对目标质量",
        "Width, depth, and relative target mass",
        "experiments/e38.html",
        "五配置、19目标的完整SMC扫描，检验共同BCE阈值下的相对质量随宽度变化。",
        "A complete five-configuration, 19-target SMC scan of relative mass at a common BCE threshold.",
    ),
) + recent_updates.NEW_EXPERIMENTS


# 10月补证并入原编号；这里只指定源稿，不把工作目录或研究主题变成新实验编号。
OCTOBER_EXTENSIONS = {
    "e31": ("experiment_31_loss_amplitude_grokking", "XOR_OR_ALIGNMENT_20261027.md", "e31_update_20261027.md"),
    "e32": ("experiment_32_random_memory", "MEMORY_EXTENSION_20261027.md", "e32_update_20261027.md"),
    "e33": ("experiment_33_cross_architecture", "COMPLEXITY_CALIBRATION_20261027.md", "e33_update_20261027.md"),
    "e36": ("experiment_36_peleg_g_and_c_validation", "VALIDATION_EXTENSION_20261027.md", "e36_update_20261027.md"),
    "e37": ("experiment_37_measure_robustness", "FIXED_RADIUS_20261027.md", "e37_update_20261027.md"),
}


def october_extension_paths(slug: str) -> tuple[Path, Path]:
    directory, chinese, english = OCTOBER_EXTENSIONS[slug]
    return EXPERIMENT_ROOT / directory / chinese, ROOT / "translations_en" / "post_upload" / english


def append_october_extension(source: str, outfile: str, language: str) -> str:
    slug = Path(outfile).stem.removeprefix("post-upload-")
    if slug == "peleg":
        slug = "e36"
    if slug not in OCTOBER_EXTENSIONS:
        return source
    is_chinese = language == "zh"
    path = october_extension_paths(slug)[0 if is_chinese else 1]
    heading = "2026年10月扩展与复核" if is_chinese else "October 2026 extension and verification"
    notice = (
        "**2026年10月更新：** 本页保留原报告；[跳转至新增实验、复核和边界](#update-20261027)。"
        if is_chinese else
        "**October 2026 update:** The original report is retained; [jump to the added experiments, checks, and limitations](#update-20261027)."
    )
    source = re.sub(r"\A(\s*#\s+[^\r\n]+\r?\n)", lambda m: m[1] + "\n" + notice + "\n", source, count=1)
    extension = strip_first_h1(read_text(path))
    if re.search(r'(?:id=["\']update-20261027["\']|\{#update-20261027\})', extension):
        return source + "\n\n" + extension
    return source + f"\n\n## {heading} {{#update-20261027}}\n\n" + extension


def october_navigation(language: str = "zh", prefix: str = "") -> str:
    labels = (
        ("本轮四类补证", "训练对应 · E36", "幅度与复杂度 · E31", "外部校准 · E33", "测度 · E37", "记忆 · E32")
        if language == "zh" else
        ("Four areas updated", "Training correspondence · E36", "Amplitude and complexity · E31", "External calibration · E33", "Measures · E37", "Memory · E32")
    )
    routes = ("e36", "e31", "e33", "e37", "e32")
    links = "".join(
        f'<a href="{prefix}experiments/{slug}.html#update-20261027">{label}</a>'
        for slug, label in zip(routes, labels[1:])
    )
    return f'<nav class="ledger-path" aria-label="{labels[0]}"><span>{labels[0]}</span>{links}</nav>'


@dataclass(frozen=True)
class Experiment:
    number: int
    code: str
    directory: Path
    slug: str
    title: str
    purpose: str
    scripts: tuple[Path, ...]


def slugify(value: str, separator: str) -> str:
    value = unicodedata.normalize("NFKC", value).strip().lower()
    value = re.sub(r"[^\w\u3400-\u9fff-]+", separator, value)
    value = re.sub(rf"{re.escape(separator)}+", separator, value)
    return value.strip(separator) or "section"


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def first_heading(markdown_text: str, fallback: str) -> str:
    match = re.search(r"(?m)^#\s+(.+?)\s*$", markdown_text)
    return match.group(1).strip() if match else fallback


def strip_first_h1(markdown_text: str) -> str:
    return re.sub(r"\A\s*#\s+.+?\r?\n+", "", markdown_text, count=1)


def section_paragraph(markdown_text: str, heading: str) -> str:
    pattern = rf"(?ms)^##\s+{re.escape(heading)}\s*$\s*(.+?)(?=^##\s+|\Z)"
    match = re.search(pattern, markdown_text)
    if not match:
        body = strip_first_h1(markdown_text)
        paragraphs = [part.strip() for part in re.split(r"\n\s*\n", body) if part.strip()]
        return plain_text(paragraphs[0]) if paragraphs else "实验说明与复现材料。"
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", match.group(1)) if part.strip()]
    return plain_text(paragraphs[0]) if paragraphs else "实验说明与复现材料。"


def plain_text(markdown_text: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", markdown_text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[`*_>#]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def experiment_number(path: Path) -> int:
    match = re.match(r"experiment_(\d+)_", path.name)
    if not match:
        raise ValueError(f"无法解析实验编号：{path.name}")
    return int(match.group(1))


def load_experiments() -> list[Experiment]:
    experiments: list[Experiment] = []
    for directory in sorted(EXPERIMENT_ROOT.glob("experiment_*"), key=experiment_number):
        number = experiment_number(directory)
        readme = read_text(directory / "README.md")
        title = first_heading(readme, f"E{number:02d}")
        purpose = section_paragraph(readme, "目的")
        experiments.append(
            Experiment(
                number=number,
                code=f"E{number:02d}",
                directory=directory,
                slug=f"e{number:02d}.html",
                title=title,
                purpose=purpose,
                scripts=tuple(sorted(directory.glob("*.py"))),
            )
        )
    return experiments


def rewrite_main_links(markdown_text: str, experiments: list[Experiment]) -> str:
    text = markdown_text
    text = text.replace("(experiments/README.md)", "(experiments/index.html)")
    text = text.replace("(evidence_ledger_zh.md)", "(evidence-ledger.html)")
    for experiment in experiments:
        source = f"experiments/{experiment.directory.name}/README.md"
        target = f"experiments/{experiment.slug}"
        text = text.replace(f"({source})", f"({target})")
    return text


def rewrite_ledger_links(markdown_text: str, experiments: list[Experiment]) -> str:
    text = markdown_text.replace("(short_paper_zh.md)", "(index.html)")
    text = text.replace("(experiments/README.md)", "(experiments/index.html)")
    for experiment in experiments:
        source = f"experiments/{experiment.directory.name}/README.md"
        target = f"experiments/{experiment.slug}"
        text = text.replace(f"({source})", f"({target})")
    text = re.sub(
        r"\(experiments/(experiment_\d+_[^/)]+/[^)]+\.py)\)",
        r"(../experiments/\1)",
        text,
    )
    return text


def rewrite_ledger_links_en(markdown_text: str, experiments: list[Experiment]) -> str:
    """英文证据总账（site/en/ 下）的链接改写：仓库脚本链接比中文页多退一级。"""
    text = markdown_text.replace("(short_paper_zh.md)", "(index.html)")
    text = text.replace("(short_paper_en.md)", "(index.html)")
    text = text.replace("(experiments/README.md)", "(experiments/index.html)")
    for experiment in experiments:
        source = f"experiments/{experiment.directory.name}/README.md"
        target = f"experiments/{experiment.slug}"
        text = text.replace(f"({source})", f"({target})")
    text = re.sub(
        r"\(experiments/(experiment_\d+_[^/)]+/[^)]+\.py)\)",
        r"(../../experiments/\1)",
        text,
    )
    return text


def rewrite_experiment_links(markdown_text: str, experiment: Experiment) -> str:
    text = markdown_text
    text = text.replace("(../../theory_core_zh.md", "(../theory-core.html")
    text = re.sub(
        r"\((?:\.\./)+(?:experiments/)?(experiment_\d+_[^/)]+/[^)]+)\)",
        r"(../../experiments/\1)",
        text,
    )
    text = text.replace("(MOTIVATION_AND_PREREGISTRATION.md)", "(#motivation)")
    text = text.replace("(RESULTS_AND_CONCLUSION.md)", "(#results)")
    text = text.replace("(../../assets/figures/", "(../assets/figures/")
    for document in experiment.directory.glob("*.md"):
        if document.name in {
            "README.md",
            "MOTIVATION_AND_PREREGISTRATION.md",
            "RESULTS_AND_CONCLUSION.md",
        }:
            continue
        text = text.replace(
            f"({document.name})",
            f"(../../experiments/{experiment.directory.name}/{document.name})",
        )
    for script in experiment.scripts:
        text = text.replace(
            f"({script.name})",
            f"(../../experiments/{experiment.directory.name}/{script.name})",
        )
    return text


def rewrite_experiment_links_en(markdown_text: str, experiment: Experiment) -> str:
    """英文实验页（site/en/experiments/ 下）的链接改写：仓库文件链接比中文页多退一级。

    图片原始链接 (../../assets/figures/...) 从 site/en/experiments/ 出发恰好解析到
    site/assets/figures/，因此无需像中文页那样改写资源路径。
    """
    text = markdown_text
    text = text.replace("(../../theory_core_en.md", "(../theory-core.html")
    text = re.sub(
        r"\((?:\.\./)+(?:experiments/)?(experiment_\d+_[^/)]+/[^)]+)\)",
        r"(../../../experiments/\1)",
        text,
    )
    text = text.replace("(MOTIVATION_AND_PREREGISTRATION.md)", "(#motivation)")
    text = text.replace("(RESULTS_AND_CONCLUSION.md)", "(#results)")
    for document in experiment.directory.glob("*.md"):
        if document.name in {
            "README.md",
            "MOTIVATION_AND_PREREGISTRATION.md",
            "RESULTS_AND_CONCLUSION.md",
        }:
            continue
        text = text.replace(
            f"({document.name})",
            f"(../../../experiments/{experiment.directory.name}/{document.name})",
        )
    for script in experiment.scripts:
        text = text.replace(
            f"({script.name})",
            f"(../../../experiments/{experiment.directory.name}/{script.name})",
        )
    return text


def make_markdown() -> Markdown:
    return Markdown(
        extensions=[
            "extra",
            "sane_lists",
            "tables",
            "fenced_code",
            TocExtension(slugify=slugify, permalink=False, toc_depth="2-3"),
        ],
        output_format="html5",
    )


def protect_math(markdown_text: str) -> tuple[str, list[tuple[str, str, str]]]:
    tokens: list[tuple[str, str, str]] = []
    output: list[str] = []
    display_buffer: list[str] = []
    in_display = False
    display_delimiter = ""
    in_fence = False
    fence = ""
    inline_pattern = re.compile(
        r"(?<!\$)\$(?!\$)(.+?)(?<!\$)\$(?!\$)|(?P<slashes>\\{1,2})\((?P<tex>.+?)(?P=slashes)\)"
    )

    def protect_inline(line: str) -> str:
        def replace(match: re.Match[str]) -> str:
            token = f"MATHINLINETOKEN{len(tokens):05d}X"
            tokens.append((token, "inline", match.group(1) if match.group(1) is not None else match.group("tex")))
            return token

        return inline_pattern.sub(replace, line)

    for line in markdown_text.splitlines():
        stripped = line.strip()
        fence_match = re.match(r"^\s*(```|~~~)", line)

        if in_fence:
            output.append(line)
            if stripped.startswith(fence):
                in_fence = False
                fence = ""
            continue

        if fence_match and not in_display:
            in_fence = True
            fence = fence_match.group(1)
            output.append(line)
            continue

        if stripped in {"$$", r"\[", r"\]"}:
            if not in_display:
                in_display = True
                display_delimiter = stripped
                display_buffer = []
            else:
                if (display_delimiter == "$$" and stripped != "$$") or (
                    display_delimiter == r"\[" and stripped != r"\]"
                ):
                    output.append(line)
                    continue
                token = f"MATHBLOCKTOKEN{len(tokens):05d}X"
                tokens.append((token, "display", "\n".join(display_buffer)))
                output.append(token)
                in_display = False
                display_delimiter = ""
                display_buffer = []
            continue

        if in_display:
            display_buffer.append(line)
        else:
            output.append(protect_inline(line))

    if in_display:
        raise ValueError("发现未闭合的 $$ 块公式。")
    return "\n".join(output), tokens


def restore_math(body: str, tokens: list[tuple[str, str, str]]) -> str:
    restored = body
    for token, kind, formula in tokens:
        escaped = html.escape(formula, quote=False)
        if kind == "display":
            replacement = f'<div class="math-display">$$\n{escaped}\n$$</div>'
            restored = restored.replace(f"<p>{token}</p>", replacement)
            restored = restored.replace(token, replacement)
        else:
            restored = restored.replace(token, f'<span class="math-inline">${escaped}$</span>')
    return restored


def render_markdown(markdown_text: str) -> tuple[str, str]:
    protected, math_tokens = protect_math(markdown_text)
    renderer = make_markdown()
    body = renderer.convert(protected)
    body = restore_math(body, math_tokens)
    body = postprocess_html(body)
    return body, renderer.toc


def postprocess_html(body: str) -> str:
    body = re.sub(
        r'<p><img alt="([^"]*)" src="([^"]+)"\s*/?></p>\s*<p><em>((?:图\s*\d+：|Figure\s*\d+\.).*?)</em></p>',
        lambda match: (
            '<figure class="result-figure">'
            f'<a href="{match.group(2)}" target="_blank" rel="noopener">'
            f'<img src="{match.group(2)}" alt="{match.group(1)}" loading="lazy"></a>'
            f'<figcaption>{match.group(3)}</figcaption></figure>'
        ),
        body,
        flags=re.S,
    )
    body = re.sub(
        r'<p><img alt="([^"]*)" src="([^"]+)"\s*/?></p>',
        lambda match: (
            '<figure class="result-figure">'
            f'<a href="{match.group(2)}" target="_blank" rel="noopener">'
            f'<img src="{match.group(2)}" alt="{match.group(1)}" loading="lazy"></a>'
            f'<figcaption>{match.group(1)}</figcaption></figure>'
        ),
        body,
    )
    body = re.sub(
        r'<a href="(https?://[^"]+)"',
        r'<a href="\1" target="_blank" rel="noopener"',
        body,
    )
    return body


def toc_sidebar(toc: str, extra: str = "", language: str = "zh") -> str:
    label = "本页目录" if language == "zh" else "On this page"
    empty = "本页无分节目录" if language == "zh" else "No section outline"
    return f"""
    <aside class="sidebar" id="sidebar" aria-label="{label}">
      <div class="sidebar-inner">
        <div class="sidebar-label">{label}</div>
        <nav class="toc">{toc or f'<p class="muted">{empty}</p>'}</nav>
        {extra}
      </div>
    </aside>
    """


def topbar(prefix: str, active: str, language: str, switch_href: str) -> str:
    if language == "en":
        items = [
            ("paper", f"{prefix}index.html", "Research"),
            ("core", f"{prefix}theory-core.html", "Core Theory"),
            ("experiments", f"{prefix}experiments/index.html", "Experiments"),
            ("post-upload", f"{prefix}research-updates-latest.html", "Updates"),
            ("references", f"{prefix}references.html", "References"),
            ("ledger", f"{prefix}evidence-ledger.html", "Evidence"),
        ]
        site_name = "Neural K Research Archive"
        home_label = "Back to the research narrative"
        menu_label = "Contents"
        navigation_label = "Site navigation"
        language_switch = (
            f'<nav class="language-switch" aria-label="Language">'
            f'<a href="{switch_href}" lang="zh-CN">中文</a><span class="active" lang="en">EN</span></nav>'
        )
    else:
        items = [
            ("paper", f"{prefix}index.html", "研究主文"),
            ("core", f"{prefix}theory-core.html", "理论核心"),
            ("experiments", f"{prefix}experiments/index.html", "实验索引"),
            ("post-upload", f"{prefix}research-updates-latest.html", "研究进展"),
            ("references", f"{prefix}references.html", "参考文献"),
            ("ledger", f"{prefix}evidence-ledger.html", "证据总账"),
        ]
        site_name = "Neural K 研究档案"
        home_label = "返回研究主文"
        menu_label = "目录"
        navigation_label = "全站导航"
        language_switch = (
            f'<nav class="language-switch" aria-label="语言">'
            f'<span class="active" lang="zh-CN">中文</span><a href="{switch_href}" lang="en">EN</a></nav>'
        )
    links = "".join(
        f'<a class="top-link{" active" if key == active else ""}" href="{href}">{label}</a>'
        for key, href, label in items
    )
    return f"""
    <header class="topbar">
      <a class="site-mark" href="{prefix}index.html" aria-label="{home_label}">
        <span class="mark-block">NK</span>
        <span class="mark-text">{site_name}</span>
      </a>
      <nav class="top-nav" aria-label="{navigation_label}">{links}</nav>
      {language_switch}
      <button class="nav-toggle" type="button" data-nav-toggle aria-controls="sidebar" aria-expanded="false">
        <span aria-hidden="true">☰</span><span>{menu_label}</span>
      </button>
    </header>
    """


def page_template(
    *,
    title: str,
    description: str,
    eyebrow: str,
    body: str,
    sidebar: str,
    prefix: str,
    nav_prefix: str | None = None,
    active: str,
    page_kind: str,
    language: str = "zh",
    switch_href: str = "#",
    article_footer: str = "",
) -> str:
    safe_title = html.escape(title)
    safe_description = html.escape(description)
    document_language = "en" if language == "en" else "zh-CN"
    site_title = "Neural K Research Archive" if language == "en" else "Neural K 研究档案"
    nav_prefix = prefix if nav_prefix is None else nav_prefix
    return f"""<!doctype html>
<html lang="{document_language}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="{safe_description}">
  <title>{safe_title} · {site_title}</title>
  <link rel="stylesheet" href="{prefix}assets/site.css">
  <script>
    window.MathJax = {{
      tex: {{inlineMath: [['$', '$']], displayMath: [['$$', '$$']]}},
      options: {{skipHtmlTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code']}}
    }};
  </script>
  <script defer src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
  <script defer src="{prefix}assets/site.js"></script>
</head>
<body data-page-kind="{page_kind}">
  <div class="reading-progress" aria-hidden="true"><span></span></div>
  {topbar(nav_prefix, active, language, switch_href)}
  <div class="page-shell">
    {sidebar}
    <main class="main-content" id="main-content">
      <article class="article">
        <header class="article-header">
          <div class="eyebrow">{html.escape(eyebrow)}</div>
          <h1>{safe_title}</h1>
          <p class="article-description">{safe_description}</p>
        </header>
        <div class="article-body">{body}</div>
        {article_footer}
      </article>
    </main>
  </div>
</body>
</html>
"""


def experiment_nav(experiments: list[Experiment], prefix: str, current: int | None = None) -> str:
    links = []
    for experiment in experiments:
        active = " active" if experiment.number == current else ""
        links.append(
            f'<a class="experiment-nav-link{active}" href="{prefix}{experiment.slug}">'
            f'<span>{experiment.code}</span><span>{html.escape(experiment.title.split("：", 1)[-1])}</span></a>'
        )
    return '<div class="sidebar-label experiment-label">全部实验</div><nav class="experiment-nav">' + "".join(links) + "</nav>"


def post_upload_experiment_nav(prefix: str, language: str = "zh") -> str:
    label = "提交后增量实验" if language == "zh" else "Post-upload experiments"
    links = []
    for code, title_zh, title_en, href, _summary_zh, _summary_en in POST_UPLOAD_EXPERIMENTS:
        title = title_zh if language == "zh" else title_en
        links.append(
            f'<a class="experiment-nav-link" href="{prefix}{href}">'
            f'<span>{code}</span><span>{html.escape(title)}</span></a>'
        )
    return f'<div class="sidebar-label experiment-label">{label}</div><nav class="experiment-nav">' + "".join(links) + "</nav>"


def experiment_nav_en(experiments: list[Experiment], prefix: str, current: int | None = None) -> str:
    links = []
    for experiment in experiments:
        translated = EXPERIMENTS_EN[experiment.number]
        active = " active" if experiment.number == current else ""
        links.append(
            f'<a class="experiment-nav-link{active}" href="{prefix}{experiment.slug}">'
            f'<span>{experiment.code}</span><span>{html.escape(translated["title"])}</span></a>'
        )
    return '<div class="sidebar-label experiment-label">All experiments</div><nav class="experiment-nav">' + "".join(links) + "</nav>"


def topic_entry(language: str, prefix: str = "") -> str:
    title = "独立研究" if language == "zh" else "Independent studies"
    links = "".join(
        f'<a href="{prefix}{stem.replace("_", "-")}.html">{labels[language == "en"]}</a>'
        for stem, labels in INDEPENDENT_TOPICS.items()
    )
    return f'<nav class="ledger-path study-links" aria-label="{title}"><span>{title}</span>{links}</nav>'


def sample_size_entry(language: str, prefix: str) -> str:
    label = ("同一规则固定几位，数据需求会怎样变化？五类任务的实测与反例" if language == "zh"
             else "What changes when inputs are fixed? Sample requirements and counterexamples across five tasks")
    return f'<p><a href="{prefix}rule-restrictions.html">{label}</a></p>'


def volume_entry(language: str) -> str:
    if language == "zh":
        title = "12 月 21 日 · 研究收束"
        links = (("static-volume.html", "内部实现与指数收缩"),
                 ("static-features.html", "特征学习与可解释性"),
                 ("epilogue.html", "结语：从压缩到语言智能"))
    else:
        title = "December 21 · Synthesis"
        links = (("static-volume.html", "Internal solutions and contraction"),
                 ("static-features.html", "Feature learning and interpretability"),
                 ("epilogue.html", "Epilogue: from compression to language"))
    entries = "".join(f'<a href="{href}">{label}</a>' for href, label in links)
    return topic_entry(language) + f'<nav class="ledger-path study-links" aria-label="{title}"><span>{title}</span>{entries}</nav>'


def build_paper(experiments: list[Experiment]) -> None:
    source = rewrite_main_links(read_text(ROOT / "short_paper_zh.md"), experiments)
    title = first_heading(source, "研究主文")
    body, toc = render_markdown(strip_first_h1(source))
    metrics = """
    <div class="metric-strip" aria-label="文档概览">
      <div><strong>40</strong><span>组已编号证据单元</span></div>
      <div><strong>30</strong><span>组历史档案实验</span></div>
      <div><strong>10</strong><span>组提交后增量实验</span></div>
      <div><strong>4</strong><span>类10月新增补证</span></div>
      <div><strong>4</strong><span>张主文结果图</span></div>
    </div>
    """
    disclosure = """
    <aside class="research-disclosure" role="note" aria-labelledby="research-disclosure-title">
      <div class="disclosure-kicker" id="research-disclosure-title">研究状态说明</div>
      <p>从合成规则到语言模型，贯穿本研究的问题是：同一批答案可以用许多办法实现，为什么有些办法更常见，还能用于新问题？本站分别报告小网络的实测结果、对实现成本的解释和<a href="epilogue.html">关于大语言模型的假说</a>。</p>
      <p>本站主文、研究证据总账和实验说明的具体文字均由 AI 撰写。<a href="theory-core.html">理论核心的既有版本</a>中，作者对该页进行了逐段审阅和深度修改；后续增补仍待审阅。本站是研究记录，不是定稿论文。</p>
      <p><strong>数学推导与审阅说明。</strong>作者参与把握总体研究方向，尤其是连通器机制的探索方向。关于指数收缩形式、连通器机制以及算术张量几何在本研究中的应用，数学形式化与具体推导主要由 GPT-6.3 Astra 推进。作者尚未完整审阅全部推导，未来会继续理解、澄清和发展这些工作。</p>
      <div class="disclosure-links">
        <a href="evidence-ledger.html">查看研究证据总账</a>
        <a href="experiments/index.html">查看 E01–E40 实验与脚本</a>
      </div>
    </aside>
    """
    core_entry = """
    <div class="core-entry-banner">
      <div><strong>想直接看核心研究主张？</strong><span>可跳过探索叙事，直接阅读简单性原则、Neural K-profile、联合输出、预测、agreement 与 AGI 理论关系。</span></div>
      <a href="theory-core.html">打开理论核心 →</a>
    </div>
    <nav class="ledger-path" aria-label="理论主线入口">
      <span>2026-10-30 理论主线</span>
      <a href="ait-connections.html">神经网络泛化与算法信息论</a>
    </nav>
    """
    body = volume_entry("zh") + recent_updates.latest_notice("zh", "") + disclosure + core_entry + metrics + body
    page = page_template(
        title=title,
        description="用实验转折讲清训练 loss、函数体积、优化器运输与 Neural K-profile。",
        eyebrow="研究主文 · 可读叙事版",
        body=body,
        sidebar=toc_sidebar(toc, '<a class="sidebar-action" href="experiments/index.html">查看全部实验 →</a>'),
        prefix="",
        active="paper",
        page_kind="paper",
        switch_href="en/index.html",
        article_footer='<footer class="article-footer"><a href="experiments/index.html">继续查看 E01–E40 实验索引 →</a></footer>',
    )
    (SITE_ROOT / "index.html").write_text(page, encoding="utf-8")


def build_ledger(experiments: list[Experiment]) -> None:
    source = rewrite_ledger_links(read_text(ROOT / "evidence_ledger_zh.md"), experiments)
    title = first_heading(source, "证据总账")
    body, toc = render_markdown(strip_first_h1(source))
    body = re.sub(
        r'<p>(<a href="experiments/e\d+\.html">E\d+</a>)',
        r'<p class="evidence-experiment">\1',
        body,
    )
    notice = """
    <div class="notice warning"><strong>内部证据总账</strong><span>这里保留完整数字、反例和限定语。第一次阅读请从研究主文开始。</span></div>
    """
    reading_path = """
    <nav class="ledger-path" aria-label="证据总账推荐阅读路径">
      <span>推荐阅读路径</span>
      <a href="#摘要">摘要</a>
      <a href="#3-实验判决链">实验判决链</a>
      <a href="#4-实验链最终收敛出的理论图景">最终理论图景</a>
      <a href="#6-结论边界与尚未解决的问题">证据边界</a>
    </nav>
    """
    page = page_template(
        title=title,
        description="完整实验数字、边界、反例与早期理论版本。",
        eyebrow="内部材料 · 完整证据版",
        body=topic_entry("zh") + notice + reading_path + body,
        sidebar=toc_sidebar(toc, '<a class="sidebar-action" href="index.html">返回可读主文 →</a>'),
        prefix="",
        active="ledger",
        page_kind="ledger",
        switch_href="en/evidence-ledger.html",
    )
    (SITE_ROOT / "evidence-ledger.html").write_text(page, encoding="utf-8")


def build_references() -> None:
    source = read_text(ROOT / "references_zh.md")
    title = first_heading(source, "参考文献")
    body, toc = render_markdown(strip_first_h1(source))
    reference_count = len(re.findall(r"(?m)^###\s+R\d+", source))
    summary = f"""
    <div class="reference-summary">
      <strong>{reference_count}</strong>
      <span>条明确书目，按函数先验、Grokking/特征学习、算法信息/MDL、平坦性/SLT和主动学习分组。</span>
    </div>
    """
    page = page_template(
        title=title,
        description="当前网页明确提及的外部研究、正式书目信息、原文入口与本站引用关系。",
        eyebrow="外部研究 · 原始论文入口",
        body=summary + body,
        sidebar=toc_sidebar(toc, '<a class="sidebar-action" href="index.html">返回研究主文 →</a>'),
        prefix="",
        active="references",
        page_kind="references",
        switch_href="en/references.html",
    )
    (SITE_ROOT / "references.html").write_text(page, encoding="utf-8")


def build_theory_core() -> None:
    source = read_text(ROOT / "theory_core_zh.md")
    source = source.replace(
        "(release_20260920/theory/mdl_identifiability_grokking_derivation_zh.md)",
        "(post-upload-mdl.html)",
    )
    title = first_heading(source, "理论核心")
    body, toc = render_markdown(strip_first_h1(source))
    supplement_links = """
    <div class="metric-strip" aria-label="理论补充入口">
      <div><strong><a href="static-volume.html">静态体积与内部实现</a></strong><span>指数收缩、连通器与特征学习的独立检验</span></div>
      <div><strong><a href="static-features.html">特征学习与可解释性</a></strong><span>特征复用、换头和翻转连接的干预检验</span></div>
      <div><strong><a href="ait-connections.html">算法信息论主线</a></strong><span>丰富表示、简单性偏置与精度调节</span></div>
      <div><strong><a href="post-upload-language.html">严格概率语言</a></strong><span>联合输出、函数质量和信息更新</span></div>
      <div><strong><a href="post-upload-mdl.html">MDL—grokking 长推导</a></strong><span>竞争质量与样本相变</span></div>
      <div><strong><a href="experiments/e37.html">E37 测度鲁棒性</a></strong><span>高斯测度、欧氏球与训练对应</span></div>
      <div><strong><a href="post-upload-theory-update.html">理论增量全文</a></strong><span>统计语言和周末理论修正</span></div>
      <div><strong><a href="post-upload-estimator.html">Neural K 估计器</a></strong><span>CGF、鞍点与 520 节点回测</span></div>
      <div><strong><a href="width-double-descent.html">双下降与宽度证据</a></strong><span>容量轴、时间轴与E38完整SMC结果</span></div>
      <div><strong><a href="complexity-methods.html">复杂度测量方法</a></strong><span>规则有限查询与权重所实现的函数</span></div>
    </div>
    """
    body = body + supplement_links
    page = page_template(
        title=title,
        description="简单性、Neural K-profile、静态/动力学分层、联合输出、预测、信息增益、agreement与符号形成的最小理论总纲。",
        eyebrow="独立总纲 · 只写理论核心",
        body=body,
        sidebar=toc_sidebar(toc, '<a class="sidebar-action" href="index.html">返回研究主文 →</a>'),
        prefix="",
        active="core",
        page_kind="core",
        switch_href="en/theory-core.html",
    )
    (SITE_ROOT / "theory-core.html").write_text(page, encoding="utf-8")


POST_UPLOAD = ROOT / "release_20260920"
TRANSLATIONS_EN = ROOT / "translations_en"


def rewrite_post_upload_links(markdown_text: str, link_base: str, asset_prefix: str = "assets/post_upload") -> str:
    """把源文档里的相对文件链接改写成站点内可解析的仓库相对路径。"""

    def repl(match: re.Match[str]) -> str:
        raw = match.group(1)
        target, _, fragment = raw.partition("#")
        if fragment:
            fragment = "#" + fragment
        if not target or target.startswith(("http://", "https://", "mailto:", "/")):
            return match.group(0)
        figure = re.match(r"^(?:\.\./)*assets/figures/(.+)$", target)
        if figure:
            return f"]({asset_prefix.rsplit('/', 1)[0]}/figures/{figure[1]}{fragment})"
        if re.match(r"^[A-Za-z]:[\\/]", target):
            # 报告中遗留的本机绝对路径不能进入公开 HTML。若文件存在且足够
            # 轻量，复制到生成站点的共享资产目录；否则只保留链接文字。
            source_path = Path(target)
            if not source_path.exists() or source_path.is_dir():
                return "]"
            suffix = source_path.suffix.lower()
            try:
                size = source_path.stat().st_size
            except OSError:
                return "]"
            # 公开网页只复制实际展示的图像。JSON/CSV/脚本由实验目录中的
            # 可重跑代码产生，不重复打包成网页附件。
            if suffix not in {".png", ".jpg", ".jpeg", ".svg"} or size > 20 * 1024 * 1024:
                return "]"
            import hashlib

            asset_name = f"{hashlib.sha1(str(source_path).encode('utf-8')).hexdigest()[:10]}_{source_path.name}"
            asset_dir = SITE_ROOT / "assets" / "post_upload"
            asset_dir.mkdir(parents=True, exist_ok=True)
            destination = asset_dir / asset_name
            if not destination.exists():
                shutil.copy2(source_path, destination)
            return f"]({asset_prefix}/{asset_name})"
        if not re.search(r"\.(md|py|json|csv|png|txt|html)$", target, flags=re.IGNORECASE):
            return match.group(0)
        return f"]({link_base}/{target}{fragment})"

    return re.sub(r"\]\(([^)]+)\)", repl, markdown_text)


def post_upload_page(
    source: str,
    fallback: str,
    eyebrow: str,
    description: str,
    outfile: str,
    switch_href: str,
    prefix: str = "",
    link_base: str | None = None,
    language: str = "zh",
    nav_prefix: str | None = None,
) -> None:
    source = append_october_extension(source, outfile, language)
    if link_base:
        source = rewrite_post_upload_links(source, link_base, f"{prefix}assets/post_upload")
    slug = Path(outfile).stem.removeprefix("post-upload-")
    slug = "e36" if slug == "peleg" else slug
    nav_base = nav_prefix if nav_prefix is not None else prefix
    source = recent_updates.prepend_extension(source, slug, language, prefix, nav_base)
    body, toc = render_markdown(strip_first_h1(source))
    overview_label = "返回增量总览 →" if language == "zh" else "Back to the increments overview →"
    body = november_experiment_notice(slug, language, nav_base) + body
    if slug == "mdl":
        body = sample_size_entry(language, nav_base) + body
    page = page_template(
        title=first_heading(source, fallback),
        description=description,
        eyebrow=eyebrow,
        body=body,
        sidebar=toc_sidebar(
            toc,
            f'<a class="sidebar-action" href="{nav_base}post-upload.html">{overview_label}</a>',
            language=language,
        ),
        prefix=prefix,
        nav_prefix=nav_prefix,
        active="post-upload",
        page_kind="post-upload",
        language=language,
        switch_href=switch_href,
    )
    (SITE_ROOT / outfile).write_text(page, encoding="utf-8")


def build_post_upload() -> None:
    if not POST_UPLOAD.exists():
        print("release_20260920 不存在，跳过提交后增量页面。")
        return
    source = read_text(POST_UPLOAD / "POST_UPLOAD_EXPERIMENTS_ZH.md")
    notice = """
    <div class="notice warning"><strong>历史增量总览</strong><span>此处保留2026年9至10月的E31–E38材料。最新增补与E39–E40请从上方研究进展进入。</span></div>
    """
    links = """
    <div class="metric-strip" aria-label="增量入口">
      <div><strong><a href="research-updates.html">本轮研究进展</a></strong><span>概念修正、六类材料与未验证方向</span></div>
      <div><strong><a href="ait-connections.html">算法信息论主线</a></strong><span>2026-10-30：基本归纳、精度调节与信息增益</span></div>
      <div><strong><a href="post-upload-mdl.html">MDL 与 grokking</a></strong><span>最低可行复杂度与条件推导</span></div>
      <div><strong><a href="post-upload-language.html">严格概率语言</a></strong><span>联合输出、信息更新与统计物理边界</span></div>
      <div><strong><a href="post-upload-theory-update.html">理论增量全文</a></strong><span>统计语言、MDL、复杂度收窄与周末修正</span></div>
      <div><strong><a href="post-upload-estimator.html">架构估计器</a></strong><span>训练前估算 Neural K</span></div>
      <div><strong><a href="experiments/e31.html">E31 Loss 与幅度</a></strong><span>目标幅度与联合输出</span></div>
      <div><strong><a href="experiments/e32.html#update-20261027">E32 随机记忆</a></strong><span>跨层增长、曲率与标定边界</span></div>
      <div><strong><a href="experiments/e33.html">E33 跨架构</a></strong><span>联合输出体积</span></div>
      <div><strong><a href="experiments/e34.html">E34 规则决斗</a></strong><span>15 对规则 × 5 阈值，75 项判决同向</span></div>
      <div><strong><a href="experiments/e35.html">E35 grokking 决斗</a></strong><span>真实候选函数偏好</span></div>
      <div><strong><a href="experiments/e36.html#update-20261027">E36 Peleg/G&C 验证</a></strong><span>58条件、STP与宽CNN边界</span></div>
      <div><strong><a href="experiments/e37.html">E37 测度鲁棒性</a></strong><span>Gaussian、欧式球与训练对应</span></div>
      <div><strong><a href="experiments/e38.html">E38 宽深SMC扫描</a></strong><span>95个目标运行与相对质量变化</span></div>
      <div><strong><a href="width-double-descent.html">双下降解释</a></strong><span>容量轴、时间轴与证据边界</span></div>
      <div><strong><a href="complexity-methods.html">复杂度测量方法</a></strong><span>规则与训练快照的测量方案</span></div>
      <div><strong><a href="post-upload-decision.html">上传裁决</a></strong><span>本批材料取舍清单</span></div>
    </div>
    """
    body, toc = render_markdown(strip_first_h1(source))
    page = page_template(
        title=first_heading(source, "提交后增量"),
        description="2026-09-02 短论文提交之后的新增理论与实验：MDL—grokking、规则对决、幅度对齐、随机记忆、跨架构、架构估计器与 Peleg 复核。",
        eyebrow="提交后增量 · 2026-09至10",
        body=recent_updates.latest_notice("zh", "") + notice + links + body,
        sidebar=toc_sidebar(toc, '<a class="sidebar-action" href="index.html">返回研究主文 →</a>'),
        prefix="",
        active="post-upload",
        page_kind="post-upload",
        switch_href="en/post-upload.html",
    )
    (SITE_ROOT / "post-upload.html").write_text(page, encoding="utf-8")

    mdl_source = "\n\n".join(
        [
            read_text(POST_UPLOAD / "theory" / "MDL_FRONTIER_AND_GROKKING.md"),
            read_text(POST_UPLOAD / "theory" / "mdl_identifiability_grokking_derivation_zh.md"),
        ]
    )
    post_upload_page(
        mdl_source,
        "MDL 与 grokking",
        "理论增量 · MDL 与 grokking",
        "最低可行复杂度、剩余候选重排与 grokking 数据相变的条件推导。",
        "post-upload-mdl.html",
        "en/post-upload-mdl.html",
        link_base="../release_20260920/theory",
    )
    post_upload_page(
        read_text(ROOT / "supplementary" / "architecture_estimator" / "WEBSITE_ESTIMATOR_FULL_ZH.md"),
        "架构估计器",
        "实验增量 · 架构估计器",
        "从架构与参数先验直接估算 Neural K：有限宽 CGF、鞍点近似与 520 节点回测。",
        "post-upload-estimator.html",
        "en/post-upload-estimator.html",
        link_base="../supplementary/architecture_estimator",
    )
    post_upload_page(
        read_text(POST_UPLOAD / "theory" / "WEBSITE_PROBABILITY_LANGUAGE_ZH.md"),
        "严格概率语言",
        "理论增量 · 严格概率语言",
        "联合输出、函数质量、信息更新和统计物理术语的严格定义。",
        "post-upload-language.html",
        "en/post-upload-language.html",
    )
    post_upload_page(
        read_text(POST_UPLOAD / "theory" / "MEASURE_ROBUSTNESS_AND_GAUSSIAN_ALIGNMENT_ZH.md"),
        "测度鲁棒性与 Gaussian 对应",
        "理论与实验增量 · 测度鲁棒性",
        "Gaussian、固定范数球内欧式测度、输出中心/幅度对照，以及真实训练对应的解释边界。",
        "post-upload-measure.html",
        "en/post-upload-measure.html",
        link_base="../experiments/experiment_37_measure_robustness",
    )
    post_upload_page(
        read_text(POST_UPLOAD / "theory" / "WEEKEND_THEORY_UPDATE.md"),
        "理论增量全文",
        "理论增量 · 2026-09-19 至 2026-09-20",
        "统计语言严格化、MDL—grokking、复杂度分布收窄、幅度对齐和相关边界的完整周末整理。",
        "post-upload-theory-update.html",
        "en/post-upload-theory-update.html",
        link_base="../release_20260920/theory",
    )
    peleg_source = "\n\n".join(
        [
            read_text(EXPERIMENT_ROOT / "experiment_36_peleg_g_and_c_validation" / "README.md"),
            read_text(EXPERIMENT_ROOT / "experiment_36_peleg_g_and_c_validation" / "CONCLUSION.md"),
        ]
    )
    post_upload_page(
        peleg_source,
        "E36 Peleg/G&C 独立验证",
        "实验增量 · E36 Peleg/G&C 独立验证",
        "在所测 MNIST 协议中，收紧 raw BCE 后无梯度静态采样与 SGD 的平均泛化差距缩小。",
        "post-upload-peleg.html",
        "en/post-upload-peleg.html",
        link_base="../experiments/experiment_36_peleg_g_and_c_validation",
    )
    e32_source = "\n\n".join(
        [
            read_text(EXPERIMENT_ROOT / "experiment_31_loss_amplitude_grokking" / "README.md"),
            read_text(EXPERIMENT_ROOT / "experiment_31_loss_amplitude_grokking" / "POWER_MOD97_ALIGNMENT_REPORT.md"),
            read_text(EXPERIMENT_ROOT / "experiment_31_loss_amplitude_grokking" / "POWER_MOD97_MSE_ROUNDS_REPORT.md"),
            read_text(EXPERIMENT_ROOT / "experiment_31_loss_amplitude_grokking" / "MARGIN_ALIGNMENT_STATIC_VERIFICATION.md"),
            read_text(EXPERIMENT_ROOT / "experiment_31_loss_amplitude_grokking" / "COPY_4BIT_MSE_AMPLITUDE_SERIES.md"),
        ]
    )
    post_upload_page(
        e32_source,
        "E31 loss 与幅度对齐",
        "实验增量 · E31 loss 与幅度对齐",
        "raw MSE、BCE 幅度对齐和目标幅度如何改变规则恢复与 grokking。",
        "post-upload-e31.html",
        "en/post-upload-e31.html",
        link_base="../experiments/experiment_31_loss_amplitude_grokking",
    )
    e33_source = read_text(EXPERIMENT_ROOT / "experiment_32_random_memory" / "RANDOM_MEMORY_SCALING_REPORT.md")
    post_upload_page(
        e33_source,
        "E32 随机记忆",
        "实验增量 · E32 随机记忆",
        "随机标签记忆复杂度与样本数的近线性关系。",
        "post-upload-e32.html",
        "en/post-upload-e32.html",
        link_base="../experiments/experiment_32_random_memory",
    )
    e34_source = "\n\n".join(
        [
            read_text(EXPERIMENT_ROOT / "experiment_33_cross_architecture" / "README_CROSS_ARCHITECTURE_RULE_VOLUME.md"),
            read_text(EXPERIMENT_ROOT / "experiment_33_cross_architecture" / "CROSS_ARCHITECTURE_RULE_VOLUME_REPORT.md"),
            read_text(EXPERIMENT_ROOT / "experiment_33_cross_architecture" / "CROSS_ARCHITECTURE_SMC_FEASIBILITY.md"),
            read_text(EXPERIMENT_ROOT / "experiment_33_cross_architecture" / "RESULTS_3BIT_CROSS_ARCHITECTURE_COMPLEXITY_ORDER.md"),
        ]
    )
    post_upload_page(
        e34_source,
        "E33 跨架构联合输出",
        "实验增量 · E33 跨架构联合输出",
        "不同网络架构下的规则联合输出体积、收缩曲线和采样可行性。",
        "post-upload-e33.html",
        "en/post-upload-e33.html",
        link_base="../experiments/experiment_33_cross_architecture",
    )
    post_upload_page(
        read_text(EXPERIMENT_ROOT / "experiment_34_conditional_rule_duel" / "README.md"),
        "E34 条件规则决斗",
        "实验增量 · E34 条件规则决斗",
        "独立冻结的 4-bit Neural K 全序能否预测 8-bit 条件规则竞争中的函数人口偏好。",
        "post-upload-e34.html",
        "en/post-upload-e34.html",
        link_base="../experiments/experiment_34_conditional_rule_duel",
    )
    post_upload_page(
        read_text(EXPERIMENT_ROOT / "experiment_35_mod97_frozen_function_duels" / "README.md"),
        "E35 Mod97 冻结函数决斗",
        "实验增量 · E35 Mod97 冻结函数决斗",
        "grokking 前后的真实完整函数在新网络中的竞争偏好。",
        "post-upload-e35.html",
        "en/post-upload-e35.html",
        link_base="../experiments/experiment_35_mod97_frozen_function_duels",
    )
    post_upload_page(
        read_text(POST_UPLOAD / "UPLOAD_DECISION.md"),
        "上传裁决",
        "发布说明 · 上传裁决",
        "本次增量包的主包、补充包与不上传材料的取舍清单。",
        "post-upload-decision.html",
        "en/post-upload-decision.html",
        link_base="../release_20260920",
    )


def build_post_upload_en() -> None:
    if not POST_UPLOAD.exists():
        return
    overview_path = TRANSLATIONS_EN / "post_upload" / "overview.md"
    if not overview_path.exists():
        raise RuntimeError(f"缺少英文增量总览完整翻译：{overview_path}")
    source = read_text(overview_path)
    notice = """
    <div class="notice warning"><strong>Historical increment overview</strong><span>This page preserves the September–October E31–E38 material. Use the update link above for the latest additions and E39–E40.</span></div>
    """
    links = """
    <div class="metric-strip" aria-label="Increment entries">
      <div><strong><a href="research-updates.html">Research updates</a></strong><span>Clarifications, six evidence supplements, and open directions</span></div>
      <div><strong><a href="ait-connections.html">Algorithmic information theory</a></strong><span>2026-10-30: basic induction, precision adjustment, and information gain</span></div>
      <div><strong><a href="post-upload-mdl.html">MDL and grokking</a></strong><span>Minimum viable complexity and conditional derivations</span></div>
      <div><strong><a href="post-upload-language.html">Strict probability language</a></strong><span>Joint outputs, updates, and statistical-physics boundaries</span></div>
      <div><strong><a href="post-upload-theory-update.html">Full theory increment</a></strong><span>Strict language, MDL, narrowing, and weekend corrections</span></div>
      <div><strong><a href="post-upload-estimator.html">Architecture estimator</a></strong><span>Estimate Neural K before training</span></div>
      <div><strong><a href="experiments/e31.html">E31 Loss and amplitude</a></strong><span>Target amplitude and the joint output</span></div>
      <div><strong><a href="experiments/e32.html#update-20261027">E32 Random memory</a></strong><span>Cross-depth growth, curvature, and calibration limits</span></div>
      <div><strong><a href="experiments/e33.html">E33 Cross-architecture</a></strong><span>Joint-output volume</span></div>
      <div><strong><a href="experiments/e34.html">E34 Rule duels</a></strong><span>15 pairs × 5 thresholds; all 75 verdicts agree</span></div>
      <div><strong><a href="experiments/e35.html">E35 Grokking duels</a></strong><span>Real candidate-function preference</span></div>
      <div><strong><a href="experiments/e36.html#update-20261027">E36 Peleg/G&amp;C recheck</a></strong><span>58 conditions, STP, and wider-CNN limits</span></div>
      <div><strong><a href="experiments/e37.html">E37 Measure robustness</a></strong><span>Gaussian, Euclidean balls, and training correspondence</span></div>
      <div><strong><a href="experiments/e38.html">E38 Width/depth SMC scan</a></strong><span>95 target runs and changes in relative mass</span></div>
      <div><strong><a href="width-double-descent.html">Double-descent account</a></strong><span>Capacity and time axes with evidence boundaries</span></div>
      <div><strong><a href="complexity-methods.html">Complexity measurement methods</a></strong><span>Proposals for rules and training snapshots</span></div>
      <div><strong><a href="post-upload-decision.html">Upload decision</a></strong><span>What this increment includes</span></div>
    </div>
    """
    body, toc = render_markdown(strip_first_h1(source))
    page = page_template(
        title=first_heading(source, "Post-upload increments"),
        description="Theory and experiments added after the 2026-09-02 preprint: MDL-grokking, rule duels, amplitude alignment, random memory, cross-architecture volume, architecture estimator, and the Peleg/G&C recheck.",
        eyebrow="Post-upload increments · 2026-09 to 10",
        body=recent_updates.latest_notice("en", "") + notice + links + body,
        sidebar=toc_sidebar(toc, '<a class="sidebar-action" href="index.html">Back to the research narrative →</a>', language="en"),
        prefix="../",
        nav_prefix="",
        active="post-upload",
        page_kind="post-upload",
        language="en",
        switch_href="../post-upload.html",
    )
    (SITE_ROOT / "en" / "post-upload.html").write_text(page, encoding="utf-8")

    def en_base(zh_base: str) -> str:
        """英文页面位于 site/en/ 下，指向发布树的链接要比中文页多退一级。"""
        return "../" + zh_base

    mdl_source = "\n\n".join(
        [
            read_text(TRANSLATIONS_EN / "post_upload" / "mdl.md"),
            read_text(TRANSLATIONS_EN / "theory" / "mdl_identifiability_grokking_derivation.md"),
        ]
    )
    post_upload_page(
        mdl_source,
        "MDL and grokking",
        "Theory increment · MDL and grokking",
        "Minimum viable complexity, reallocation among remaining candidates, and a conditional derivation of the grokking data transition.",
        "en/post-upload-mdl.html",
        "../post-upload-mdl.html",
        prefix="../",
        link_base=en_base("../release_20260920/theory"),
        language="en",
        nav_prefix="",
    )
    post_upload_page(
        read_text(TRANSLATIONS_EN / "architecture_bias" / "website_estimator_full.md"),
        "Architecture estimator",
        "Experiment increment · Architecture estimator",
        "Estimating Neural K before training: finite-width CGF, saddlepoint approximation, and a 520-node backtest.",
        "en/post-upload-estimator.html",
        "../post-upload-estimator.html",
        prefix="../",
        link_base=en_base("../supplementary/architecture_estimator"),
        language="en",
        nav_prefix="",
    )
    post_upload_page(
        read_text(TRANSLATIONS_EN / "theory" / "probability_language.md"),
        "Strict probability language",
        "Theory increment · Strict probability language",
        "Precise definitions for joint outputs, function mass, information updates, and statistical-physics terminology.",
        "en/post-upload-language.html",
        "../post-upload-language.html",
        prefix="../",
        language="en",
        nav_prefix="",
    )
    post_upload_page(
        read_text(TRANSLATIONS_EN / "theory" / "measure_robustness_and_gaussian_alignment.md"),
        "Measure robustness and Gaussian alignment",
        "Theory and experiment increment · Measure robustness",
        "Gaussian and fixed-ball Euclidean measures, output-center/amplitude controls, and the boundary of the training correspondence.",
        "en/post-upload-measure.html",
        "../post-upload-measure.html",
        prefix="../",
        link_base=en_base("../experiments/experiment_37_measure_robustness"),
        language="en",
        nav_prefix="",
    )
    post_upload_page(
        read_text(TRANSLATIONS_EN / "theory" / "weekend_theory_update.md"),
        "Full theory increment",
        "Theory increment · 2026-09-19 to 2026-09-20",
        "The full weekend update on strict statistical language, MDL-grokking, complexity narrowing, amplitude alignment, and boundaries.",
        "en/post-upload-theory-update.html",
        "../post-upload-theory-update.html",
        prefix="../",
        link_base=en_base("../release_20260920/theory"),
        language="en",
        nav_prefix="",
    )
    post_upload_page(
        read_text(TRANSLATIONS_EN / "post_upload" / "peleg.md"),
        "E36 Peleg/G&C independent verification",
        "Experiment increment · E36 Peleg/G&C independent verification",
        "In the tested MNIST protocol, tightening raw BCE narrows the mean generalization gap between gradient-free static sampling and SGD.",
        "en/post-upload-peleg.html",
        "../post-upload-peleg.html",
        prefix="../",
        link_base=en_base("../experiments/experiment_36_peleg_g_and_c_validation"),
        language="en",
        nav_prefix="",
    )
    post_upload_page(
        read_text(TRANSLATIONS_EN / "post_upload" / "e31.md"),
        "E31 Loss and amplitude alignment",
        "Experiment increment · E31 Loss and amplitude alignment",
        "How raw MSE, BCE amplitude alignment, and target amplitude change rule recovery and grokking.",
        "en/post-upload-e31.html",
        "../post-upload-e31.html",
        prefix="../",
        link_base=en_base("../experiments/experiment_31_loss_amplitude_grokking"),
        language="en",
        nav_prefix="",
    )
    post_upload_page(
        read_text(TRANSLATIONS_EN / "post_upload" / "e32.md"),
        "E32 Random memory",
        "Experiment increment · E32 Random memory",
        "The near-linear relation between random-label memory complexity and sample count.",
        "en/post-upload-e32.html",
        "../post-upload-e32.html",
        prefix="../",
        link_base=en_base("../experiments/experiment_32_random_memory"),
        language="en",
        nav_prefix="",
    )
    post_upload_page(
        read_text(TRANSLATIONS_EN / "post_upload" / "e33.md"),
        "E33 Cross-architecture joint output",
        "Experiment increment · E33 Cross-architecture joint output",
        "Rule joint-output volume, contraction curves, and sampling feasibility across network architectures.",
        "en/post-upload-e33.html",
        "../post-upload-e33.html",
        prefix="../",
        link_base=en_base("../experiments/experiment_33_cross_architecture"),
        language="en",
        nav_prefix="",
    )
    post_upload_page(
        read_text(TRANSLATIONS_EN / "post_upload" / "e34.md"),
        "E34 Conditional rule duel",
        "Experiment increment · E34 Conditional rule duel",
        "Whether an independently frozen 4-bit Neural K ordering predicts function-population preference in 8-bit conditional rule duels.",
        "en/post-upload-e34.html",
        "../post-upload-e34.html",
        prefix="../",
        link_base=en_base("../experiments/experiment_34_conditional_rule_duel"),
        language="en",
        nav_prefix="",
    )
    post_upload_page(
        read_text(TRANSLATIONS_EN / "post_upload" / "e35.md"),
        "E35 Mod97 frozen-function duels",
        "Experiment increment · E35 Mod97 frozen-function duels",
        "The competitive preference between real complete functions from before and after grokking in fresh networks.",
        "en/post-upload-e35.html",
        "../post-upload-e35.html",
        prefix="../",
        link_base=en_base("../experiments/experiment_35_mod97_frozen_function_duels"),
        language="en",
        nav_prefix="",
    )
    post_upload_page(
        read_text(TRANSLATIONS_EN / "post_upload" / "decision.md"),
        "Upload decision",
        "Release note · Upload decision",
        "What is included in this increment package and what is deliberately left out.",
        "en/post-upload-decision.html",
        "../post-upload-decision.html",
        prefix="../",
        link_base=en_base("../release_20260920"),
        language="en",
        nav_prefix="",
    )


def combined_experiment_markdown(experiment: Experiment) -> str:
    readme = rewrite_experiment_links(read_text(experiment.directory / "README.md"), experiment)
    motivation_path = experiment.directory / "MOTIVATION_AND_PREREGISTRATION.md"
    results_path = experiment.directory / "RESULTS_AND_CONCLUSION.md"
    motivation = read_text(motivation_path) if motivation_path.exists() else "暂无独立动机文档。"
    results = read_text(results_path) if results_path.exists() else "暂无独立结果文档。"
    motivation = rewrite_experiment_links(motivation, experiment)
    results = rewrite_experiment_links(results, experiment)
    return "\n\n".join(
        [
            "## 实验概览 {#overview}",
            strip_first_h1(readme),
            "## 为什么做、怎样判决 {#motivation}",
            strip_first_h1(motivation),
            "## 结果、解读与边界 {#results}",
            strip_first_h1(results),
        ]
    )


def experiment_footer(experiments: list[Experiment], index: int) -> str:
    previous_link = "<span></span>"
    next_link = "<span></span>"
    if index > 0:
        previous = experiments[index - 1]
        previous_link = f'<a href="{previous.slug}">← {previous.code} {html.escape(previous.title.split("：", 1)[-1])}</a>'
    if index + 1 < len(experiments):
        nxt = experiments[index + 1]
        next_link = f'<a href="{nxt.slug}">{nxt.code} {html.escape(nxt.title.split("：", 1)[-1])} →</a>'
    return f'<footer class="experiment-pager">{previous_link}{next_link}</footer>'


def build_experiment_pages(experiments: list[Experiment]) -> None:
    output = SITE_ROOT / "experiments"
    output.mkdir(parents=True, exist_ok=True)
    sidebar_list = experiment_nav(experiments, "", None) + post_upload_experiment_nav("../")

    cards = []
    for experiment in experiments:
        scripts = f"{len(experiment.scripts)} 个复现脚本"
        purpose = experiment.purpose
        if experiment.number == 16:
            purpose += " 新增Rule110中间监督：直接学习成功时的训练加速。"
        search_text = html.escape(f"{experiment.code} {experiment.title} {purpose}".lower())
        cards.append(
            f"""
            <article class="experiment-card" data-experiment-card data-search-text="{search_text}">
              <div class="experiment-card-top"><span class="experiment-code">{experiment.code}</span><span>{scripts}</span></div>
              <h2><a href="{experiment.slug}">{html.escape(experiment.title.split('：', 1)[-1])}</a></h2>
              <p>{html.escape(purpose)}</p>
              <a class="card-link" href="{experiment.slug}">查看实验说明 →</a>
            </article>
            """
        )

    total_experiments = len(experiments) + len(POST_UPLOAD_EXPERIMENTS)
    supplemental_cards = "".join(
        f'<article class="experiment-card supplemental-card" data-experiment-card '
        f'data-search-text="{html.escape(f"{code} {title_zh} {summary_zh}".lower())}">'
        f'<div class="experiment-card-top"><span class="experiment-code">{code}</span>'
        f'<span>提交后增量</span></div><h2><a href="../{href}">{html.escape(title_zh)}</a></h2>'
        f'<p>{html.escape(summary_zh)}</p><a class="card-link" href="../{href}">查看增量实验 →</a></article>'
        for code, title_zh, _title_en, href, summary_zh, _summary_en in POST_UPLOAD_EXPERIMENTS
    )


    index_body = f"""
    {topic_entry("zh", "../")}
    <div class="experiment-toolbar">
      <label for="experiment-search">搜索实验</label>
      <input id="experiment-search" type="search" placeholder="输入 E23、parity、MNIST…" data-experiment-search autocomplete="off">
      <span class="search-count" data-search-count>{total_experiments} / {total_experiments}</span>
    </div>
    <p><a href="../research-updates-latest.html"><strong>11月23日研究增补</strong></a>：五项对照并入原页，新增E39—E40，先读问题与主要结果，再查看协议和边界。</p>
    {october_navigation("zh", "../")}
    <div class="experiment-grid">{''.join(cards)}</div>
    <section class="supplement-experiments">
      <div class="section-label">提交后增量实验</div>
      <h2>新增实验与补充结果</h2>
      <div class="experiment-grid">{supplemental_cards}</div>
    </section>
    <p class="empty-search" data-empty-search hidden>没有匹配的实验。</p>
    """
    index_page = page_template(
        title="E01–E40 实验索引",
        description="每页合并实验目的、具体操作、判决标准、结果、边界和复现脚本。",
        eyebrow=f"实验档案 · {total_experiments} 组编号证据单元",
        body=index_body,
        sidebar=toc_sidebar("", sidebar_list),
        prefix="../",
        active="experiments",
        page_kind="experiment-index",
        switch_href="../en/experiments/index.html",
    )
    (output / "index.html").write_text(index_page, encoding="utf-8")

    for index, experiment in enumerate(experiments):
        source = combined_experiment_markdown(experiment)
        source = recent_updates.prepend_extension(source, f"e{experiment.number:02d}", "zh", "../", "../")
        body, toc = render_markdown(source)
        if experiment.number == 23:
            body = sample_size_entry("zh", "../") + body
        script_links = "".join(
            f'<a href="../../experiments/{experiment.directory.name}/{script.name}">{html.escape(script.name)}</a>'
            for script in experiment.scripts
        )
        source_bar = (
            '<div class="source-bar"><span>复现脚本</span><div>'
            + (script_links or "<span>本实验无独立脚本</span>")
            + "</div></div>"
        )
        extra = experiment_nav(experiments, "", experiment.number) + post_upload_experiment_nav("../")
        page = page_template(
            title=experiment.title,
            description=experiment.purpose,
            eyebrow=f"{experiment.code} · 实验详情",
            body=november_experiment_notice(f"e{experiment.number:02d}", "zh", "../") + source_bar + body,
            sidebar=toc_sidebar(toc, extra),
            prefix="../",
            active="experiments",
            page_kind="experiment",
            switch_href=f"../en/experiments/{experiment.slug}",
            article_footer=experiment_footer(experiments, index),
        )
        (output / experiment.slug).write_text(page, encoding="utf-8")


def build_canonical_increment_pages() -> None:
    """把 E31--E38 生成为统一 experiments/eNN.html 主入口。

    post-upload-eNN.html 仍由 build_post_upload 保留，作为旧链接兼容别名；
    网站索引、主文和 manifest 使用这里的 canonical 页面。
    """

    def joined(*paths: Path) -> str:
        return "\n\n".join(read_text(path) for path in paths)

    def public_title(source: str, title: str) -> str:
        """把历史报告标题替换为公开 E 编号，正文内容保持不变。"""
        if re.search(r"(?m)^#\s+", source):
            return re.sub(r"\A\s*#\s+.+?\r?\n", f"# {title}\n", source, count=1)
        return f"# {title}\n\n{source}"

    release = POST_UPLOAD
    chinese = {
        "e31": joined(
            EXPERIMENT_ROOT / "experiment_31_loss_amplitude_grokking" / "README.md",
            EXPERIMENT_ROOT / "experiment_31_loss_amplitude_grokking" / "POWER_MOD97_ALIGNMENT_REPORT.md",
            EXPERIMENT_ROOT / "experiment_31_loss_amplitude_grokking" / "POWER_MOD97_MSE_ROUNDS_REPORT.md",
            EXPERIMENT_ROOT / "experiment_31_loss_amplitude_grokking" / "MARGIN_ALIGNMENT_STATIC_VERIFICATION.md",
            EXPERIMENT_ROOT / "experiment_31_loss_amplitude_grokking" / "COPY_4BIT_MSE_AMPLITUDE_SERIES.md",
        ),
        "e32": read_text(EXPERIMENT_ROOT / "experiment_32_random_memory" / "RANDOM_MEMORY_SCALING_REPORT.md"),
        "e33": joined(
            EXPERIMENT_ROOT / "experiment_33_cross_architecture" / "README_CROSS_ARCHITECTURE_RULE_VOLUME.md",
            EXPERIMENT_ROOT / "experiment_33_cross_architecture" / "CROSS_ARCHITECTURE_RULE_VOLUME_REPORT.md",
            EXPERIMENT_ROOT / "experiment_33_cross_architecture" / "CROSS_ARCHITECTURE_SMC_FEASIBILITY.md",
            EXPERIMENT_ROOT / "experiment_33_cross_architecture" / "RESULTS_3BIT_CROSS_ARCHITECTURE_COMPLEXITY_ORDER.md",
        ),
        "e34": read_text(EXPERIMENT_ROOT / "experiment_34_conditional_rule_duel" / "README.md"),
        "e35": read_text(EXPERIMENT_ROOT / "experiment_35_mod97_frozen_function_duels" / "README.md"),
        "e36": joined(
            EXPERIMENT_ROOT / "experiment_36_peleg_g_and_c_validation" / "README.md",
            EXPERIMENT_ROOT / "experiment_36_peleg_g_and_c_validation" / "CONCLUSION.md",
        ),
        "e37": read_text(EXPERIMENT_ROOT / "experiment_37_measure_robustness" / "README.md"),
        "e38": joined(
            EXPERIMENT_ROOT / "experiment_38_width_depth_volume" / "README.md",
            EXPERIMENT_ROOT / "experiment_38_width_depth_volume" / "MOTIVATION_AND_PREREGISTRATION.md",
            EXPERIMENT_ROOT / "experiment_38_width_depth_volume" / "RESULTS_AND_CONCLUSION.md",
        ),
    }
    english = {
        "e31": read_text(TRANSLATIONS_EN / "post_upload" / "e31.md"),
        "e32": read_text(TRANSLATIONS_EN / "post_upload" / "e32.md"),
        "e33": read_text(TRANSLATIONS_EN / "post_upload" / "e33.md"),
        "e34": read_text(TRANSLATIONS_EN / "post_upload" / "e34.md"),
        "e35": read_text(TRANSLATIONS_EN / "post_upload" / "e35.md"),
        "e36": read_text(TRANSLATIONS_EN / "post_upload" / "peleg.md"),
        "e37": read_text(TRANSLATIONS_EN / "post_upload" / "e37.md"),
        "e38": read_text(TRANSLATIONS_EN / "post_upload" / "e38.md"),
    }
    meta = {
        "e31": ("E31 Loss 与幅度对齐", "E31 Loss and output amplitude", "实验增量 · E31", "Experiment increment · E31"),
        "e32": ("E32 随机记忆与跨层标定", "E32 Random memory and cross-depth calibration", "实验增量 · E32", "Experiment increment · E32"),
        "e33": ("E33 跨架构联合输出", "E33 Cross-architecture joint output", "实验增量 · E33", "Experiment increment · E33"),
        "e34": ("E34 条件规则决斗", "E34 Conditional rule duel", "实验增量 · E34", "Experiment increment · E34"),
        "e35": ("E35 Mod97 冻结函数决斗", "E35 Mod97 frozen-function duels", "实验增量 · E35", "Experiment increment · E35"),
        "e36": ("E36 Peleg/G&C 与跨方法训练对照", "E36 Peleg/G&C and cross-method training comparisons", "实验增量 · E36", "Experiment increment · E36"),
        "e37": ("E37 测度鲁棒性与 Gaussian 对应", "E37 Measure robustness and Gaussian alignment", "实验增量 · E37", "Experiment increment · E37"),
        "e38": ("E38 宽深扫描与相对目标质量", "E38 Width, depth, and relative target mass", "实验增量 · E38", "Experiment increment · E38"),
    }
    link_bases = {
        "e31": ("../../experiments/experiment_31_loss_amplitude_grokking", "../../../experiments/experiment_31_loss_amplitude_grokking"),
        "e32": ("../../experiments/experiment_32_random_memory", "../../../experiments/experiment_32_random_memory"),
        "e33": ("../../experiments/experiment_33_cross_architecture", "../../../experiments/experiment_33_cross_architecture"),
        "e34": ("../../experiments/experiment_34_conditional_rule_duel", "../../../experiments/experiment_34_conditional_rule_duel"),
        "e35": ("../../experiments/experiment_35_mod97_frozen_function_duels", "../../../experiments/experiment_35_mod97_frozen_function_duels"),
        "e36": ("../../experiments/experiment_36_peleg_g_and_c_validation", "../../../experiments/experiment_36_peleg_g_and_c_validation"),
        "e37": ("../../experiments/experiment_37_measure_robustness", "../../../experiments/experiment_37_measure_robustness"),
        "e38": ("../../experiments/experiment_38_width_depth_volume", "../../../experiments/experiment_38_width_depth_volume"),
    }
    for slug, zh_source in chinese.items():
        zh_title, en_title, zh_eyebrow, en_eyebrow = meta[slug]
        post_upload_page(
            public_title(zh_source, zh_title),
            zh_title,
            zh_eyebrow,
            f"{zh_title}的完整协议、结果和边界。",
            f"experiments/{slug}.html",
            f"../en/experiments/{slug}.html",
            prefix="../",
            nav_prefix="../",
            link_base=link_bases[slug][0],
        )
        post_upload_page(
            public_title(english[slug], en_title),
            en_title,
            en_eyebrow,
            f"Full protocol, results, and boundaries for {en_title}.",
            f"en/experiments/{slug}.html",
            f"../../experiments/{slug}.html",
            prefix="../../",
            nav_prefix="../",
            link_base=link_bases[slug][1],
            language="en",
        )
def english_experiment_markdown(experiment: Experiment) -> str:
    """英文实验正文读取 translations_en 的逐节完整翻译，不再使用 experiments_en.py 摘要。"""
    path = TRANSLATIONS_EN / "experiments" / f"e{experiment.number:02d}.md"
    if not path.exists():
        raise RuntimeError(f"缺少英文实验完整翻译：{path}")
    return rewrite_experiment_links_en(read_text(path), experiment)


def experiment_footer_en(experiments: list[Experiment], index: int) -> str:
    previous_link = "<span></span>"
    next_link = "<span></span>"
    if index > 0:
        previous = experiments[index - 1]
        previous_link = f'<a href="{previous.slug}">← {previous.code} {html.escape(EXPERIMENTS_EN[previous.number]["title"])}</a>'
    if index + 1 < len(experiments):
        nxt = experiments[index + 1]
        next_link = f'<a href="{nxt.slug}">{nxt.code} {html.escape(EXPERIMENTS_EN[nxt.number]["title"])} →</a>'
    return f'<footer class="experiment-pager">{previous_link}{next_link}</footer>'


def build_paper_en(experiments: list[Experiment], output: Path) -> None:
    source = rewrite_main_links(read_text(ROOT / "short_paper_en.md"), experiments)
    source = source.replace("(assets/figures/", "(../assets/figures/")
    title = first_heading(source, "Research narrative")
    body, toc = render_markdown(strip_first_h1(source))
    metrics = """
    <div class="metric-strip" aria-label="Document overview">
      <div><strong>40</strong><span>numbered evidence units</span></div>
      <div><strong>30</strong><span>historical archive experiments</span></div>
      <div><strong>10</strong><span>post-upload experiments</span></div>
      <div><strong>4</strong><span>areas of October evidence</span></div>
      <div><strong>4</strong><span>narrative result figures</span></div>
    </div>
    """
    disclosure = """
    <aside class="research-disclosure" role="note" aria-labelledby="research-disclosure-title-en">
      <div class="disclosure-kicker" id="research-disclosure-title-en">Research status notice</div>
      <p>From synthetic rules to language models, one question runs through this research. When many solutions fit the same answers, why are some more common and useful on new problems? The site distinguishes measurements on small networks, explanations of implementation cost and <a href="epilogue.html">hypotheses about large language models</a>.</p>
      <p>AI wrote the text of the research narrative, evidence ledger and experiment notes. The author reviewed an earlier version of <a href="theory-core.html">Core Theory</a> paragraph by paragraph and revised it extensively. Later additions await review. This site is a research record, not a final paper.</p>
      <p><strong>Mathematical contributions and review.</strong> The author helped guide the overall research direction, particularly the exploration of pressure balance. GPT-6.3 Astra took the lead in the mathematical formulation and derivations concerning exponential contraction, pressure balance, and the application of arithmetic tensor geometry in this project. The author has not yet reviewed all the derivations in full and will continue to study, clarify, and develop this work.</p>
      <div class="disclosure-links">
        <a href="evidence-ledger.html">Open the evidence ledger</a>
        <a href="experiments/index.html">Browse E01–E40 and scripts</a>
      </div>
    </aside>
    """
    core_entry = """
    <div class="core-entry-banner">
      <div><strong>Want the core claims first?</strong><span>Skip the research chronology and open the standalone framework for simplicity, Neural K-profiles, joint outputs, prediction, agreement, and AGI relations.</span></div>
      <a href="theory-core.html">Open Core Theory →</a>
    </div>
    <nav class="ledger-path" aria-label="Main theoretical account">
      <span>2026-10-30 Theoretical account</span>
      <a href="ait-connections.html">Neural Network Generalization and Algorithmic Information Theory</a>
    </nav>
    """
    page = page_template(
        title=title,
        description="An experiment-led account of training loss, function volume, optimizer transport, and the Neural K-profile.",
        eyebrow="Research narrative · English edition",
        body=volume_entry("en") + recent_updates.latest_notice("en", "") + disclosure + core_entry + metrics + body,
        sidebar=toc_sidebar(toc, '<a class="sidebar-action" href="experiments/index.html">Browse all experiments →</a>', language="en"),
        prefix="../",
        nav_prefix="",
        active="paper",
        page_kind="paper",
        language="en",
        switch_href="../index.html",
        article_footer='<footer class="article-footer"><a href="experiments/index.html">Continue to the E01–E40 experiment index →</a></footer>',
    )
    (output / "index.html").write_text(page, encoding="utf-8")


def build_ledger_en(experiments: list[Experiment], output: Path) -> None:
    source = rewrite_ledger_links_en(read_text(ROOT / "evidence_ledger_en.md"), experiments)
    title = first_heading(source, "Evidence ledger")
    body, toc = render_markdown(strip_first_h1(source))
    body = re.sub(
        r'<p>(<a href="experiments/e\d+\.html">E\d+</a>)',
        r'<p class="evidence-experiment">\1',
        body,
    )
    notice = '<div class="notice warning"><strong>Internal evidence ledger</strong><span>This page retains detailed measurements, negative results, and scope limits. Start with the research narrative on a first read.</span></div>'
    reading_path = """
    <nav class="ledger-path" aria-label="Recommended evidence-ledger reading path">
      <span>Recommended path</span>
      <a href="#abstract">Abstract</a>
      <a href="#3-the-experimental-verdict-chain">Verdict chain</a>
      <a href="#4-the-theoretical-picture-to-which-the-experimental-chain-finally-converged">Integrated picture</a>
      <a href="#6-boundaries-of-the-conclusions-and-open-problems">Boundaries</a>
    </nav>
    """
    page = page_template(
        title=title,
        description="Measurement definitions, decisive numbers, negative results, and scope boundaries.",
        eyebrow="Internal material · English evidence edition",
        body=topic_entry("en") + notice + reading_path + body,
        sidebar=toc_sidebar(toc, '<a class="sidebar-action" href="index.html">Return to the narrative →</a>', language="en"),
        prefix="../",
        nav_prefix="",
        active="ledger",
        page_kind="ledger",
        language="en",
        switch_href="../evidence-ledger.html",
    )
    (output / "evidence-ledger.html").write_text(page, encoding="utf-8")


def build_references_en(output: Path) -> None:
    source = read_text(ROOT / "references_en.md")
    title = first_heading(source, "References")
    body, toc = render_markdown(strip_first_h1(source))
    reference_count = len(re.findall(r"(?m)^###\s+R\d+", source))
    summary = f'<div class="reference-summary"><strong>{reference_count}</strong><span>explicit bibliographic entries grouped by their role in this archive.</span></div>'
    page = page_template(
        title=title,
        description="External research cited by this website, with full metadata, primary-paper links, and the role of each citation.",
        eyebrow="External research · English references",
        body=summary + body,
        sidebar=toc_sidebar(toc, '<a class="sidebar-action" href="index.html">Return to the research narrative →</a>', language="en"),
        prefix="../",
        nav_prefix="",
        active="references",
        page_kind="references",
        language="en",
        switch_href="../references.html",
    )
    (output / "references.html").write_text(page, encoding="utf-8")


def build_theory_core_en(output: Path) -> None:
    source = read_text(ROOT / "theory_core_en.md")
    source = source.replace(
        "(translations_en/theory/mdl_identifiability_grokking_derivation.md)",
        "(post-upload-mdl.html)",
    )
    title = first_heading(source, "Core theory")
    body, toc = render_markdown(strip_first_h1(source))
    supplement_links = """
    <div class="metric-strip" aria-label="Theory supplements">
      <div><strong><a href="static-volume.html">Static volume and internal solutions</a></strong><span>Exponential contraction, pressure balance, and feature learning</span></div>
      <div><strong><a href="static-features.html">Feature learning and interpretability</a></strong><span>Feature reuse, new heads and interventions on output weights</span></div>
      <div><strong><a href="ait-connections.html">Algorithmic information theory</a></strong><span>Rich representations, simplicity bias, and precision adjustment</span></div>
      <div><strong><a href="post-upload-language.html">Strict probability language</a></strong><span>Joint outputs, function mass, and updates</span></div>
      <div><strong><a href="post-upload-mdl.html">Long MDL–grokking derivation</a></strong><span>Competitor mass and sample transitions</span></div>
      <div><strong><a href="experiments/e37.html">E37 Measure robustness</a></strong><span>Gaussian, Euclidean balls, and training correspondence</span></div>
      <div><strong><a href="post-upload-theory-update.html">Full theory increment</a></strong><span>Strict language and weekend theory corrections</span></div>
      <div><strong><a href="post-upload-estimator.html">Neural K estimator</a></strong><span>CGF, saddlepoint, and 520-node backtest</span></div>
      <div><strong><a href="width-double-descent.html">Double descent and width evidence</a></strong><span>Capacity and time axes with the complete E38 SMC results</span></div>
      <div><strong><a href="complexity-methods.html">Complexity measurement methods</a></strong><span>Finite rule queries and functions implemented by weights</span></div>
    </div>
    """
    body = body + supplement_links
    page = page_template(
        title=title,
        description="The minimal framework for simplicity, Neural K-profiles, static versus dynamical selection, joint outputs, prediction, information gain, agreement, and symbolic emergence.",
        eyebrow="Standalone framework · Core theory only",
        body=body,
        sidebar=toc_sidebar(toc, '<a class="sidebar-action" href="index.html">Return to the research narrative →</a>', language="en"),
        prefix="../",
        nav_prefix="",
        active="core",
        page_kind="core",
        language="en",
        switch_href="../theory-core.html",
    )
    (output / "theory-core.html").write_text(page, encoding="utf-8")


def build_experiment_pages_en(experiments: list[Experiment], output: Path) -> None:
    experiment_output = output / "experiments"
    experiment_output.mkdir(parents=True, exist_ok=True)
    sidebar_list = experiment_nav_en(experiments, "", None) + post_upload_experiment_nav("../", "en")
    cards = []
    for experiment in experiments:
        translated = EXPERIMENTS_EN[experiment.number]
        script_label = f"{len(experiment.scripts)} reproduction script" + ("s" if len(experiment.scripts) != 1 else "")
        purpose = translated["purpose"]
        if experiment.number == 16:
            purpose += " Added: Rule110 intermediate supervision when direct learning succeeds."
        search_text = html.escape(f'{experiment.code} {translated["title"]} {purpose}'.lower())
        cards.append(
            f'<article class="experiment-card" data-experiment-card data-search-text="{search_text}">'
            f'<div class="experiment-card-top"><span class="experiment-code">{experiment.code}</span><span>{script_label}</span></div>'
            f'<h2><a href="{experiment.slug}">{html.escape(translated["title"])}</a></h2>'
            f'<p>{html.escape(purpose)}</p>'
            f'<a class="card-link" href="{experiment.slug}">Open experiment details →</a></article>'
        )
    total_experiments = len(experiments) + len(POST_UPLOAD_EXPERIMENTS)
    supplemental_cards = "".join(
        f'<article class="experiment-card supplemental-card" data-experiment-card '
        f'data-search-text="{html.escape(f"{code} {title_en} {summary_en}".lower())}">'
        f'<div class="experiment-card-top"><span class="experiment-code">{code}</span>'
        f'<span>post-upload</span></div><h2><a href="../{href}">{html.escape(title_en)}</a></h2>'
        f'<p>{html.escape(summary_en)}</p><a class="card-link" href="../{href}">Open increment →</a></article>'
        for code, _title_zh, title_en, href, _summary_zh, summary_en in POST_UPLOAD_EXPERIMENTS
    )
    index_body = f"""
    {topic_entry("en", "../")}
    <div class="experiment-toolbar">
      <label for="experiment-search-en">Search experiments</label>
      <input id="experiment-search-en" type="search" placeholder="Try E23, parity, MNIST…" data-experiment-search autocomplete="off">
      <span class="search-count" data-search-count>{total_experiments} / {total_experiments}</span>
    </div>
    <p><a href="../research-updates-latest.html"><strong>November 23 research update</strong></a>: five additions extend existing pages; E39–E40 cover two new questions. Start with the questions and results, then inspect protocols and limits.</p>
    {october_navigation("en", "../")}
    <div class="experiment-grid">{''.join(cards)}</div>
    <section class="supplement-experiments">
      <div class="section-label">Post-upload experiments</div>
      <h2>New experiments after the preprint</h2>
      <div class="experiment-grid">{supplemental_cards}</div>
    </section>
    <p class="empty-search" data-empty-search hidden>No matching experiment.</p>
    """
    index_page = page_template(
        title="E01–E40 Experiment Index",
        description="Each page combines the motivation, actual design, decision criteria, results, limits, and source-script links.",
        eyebrow=f"Experiment archive · {total_experiments} numbered evidence units",
        body=index_body,
        sidebar=toc_sidebar("", sidebar_list, language="en"),
        prefix="../../",
        nav_prefix="../",
        active="experiments",
        page_kind="experiment-index",
        language="en",
        switch_href="../../experiments/index.html",
    )
    (experiment_output / "index.html").write_text(index_page, encoding="utf-8")

    for index, experiment in enumerate(experiments):
        translated = EXPERIMENTS_EN[experiment.number]
        source = recent_updates.prepend_extension(english_experiment_markdown(experiment), f"e{experiment.number:02d}", "en", "../../", "../")
        body, toc = render_markdown(source)
        if experiment.number == 23:
            body = sample_size_entry("en", "../") + body
        script_links = "".join(
            f'<a href="../../../experiments/{experiment.directory.name}/{script.name}">{html.escape(script.name)}</a>'
            for script in experiment.scripts
        )
        source_bar = '<div class="source-bar"><span>Scripts</span><div>' + (script_links or "<span>No standalone script</span>") + "</div></div>"
        page = page_template(
            title=f'{experiment.code}: {translated["title"]}',
            description=translated["purpose"],
            eyebrow=f"{experiment.code} · Experiment details",
            body=november_experiment_notice(f"e{experiment.number:02d}", "en", "../") + source_bar + body,
            sidebar=toc_sidebar(toc, experiment_nav_en(experiments, "", experiment.number) + post_upload_experiment_nav("../", "en"), language="en"),
            prefix="../../",
            nav_prefix="../",
            active="experiments",
            page_kind="experiment",
            language="en",
            switch_href=f"../../experiments/{experiment.slug}",
            article_footer=experiment_footer_en(experiments, index),
        )
        (experiment_output / experiment.slug).write_text(page, encoding="utf-8")


def build_english_site(experiments: list[Experiment]) -> None:
    if set(EXPERIMENTS_EN) != set(range(1, 31)):
        raise RuntimeError("English experiment titles must cover E01–E30 exactly.")
    missing_translations = [
        f"e{number:02d}.md"
        for number in range(1, 31)
        if not (TRANSLATIONS_EN / "experiments" / f"e{number:02d}.md").exists()
    ]
    if missing_translations:
        raise RuntimeError(f"缺少英文实验完整翻译：{missing_translations}")
    required_translation_files = [
        TRANSLATIONS_EN / "theory" / "probability_language.md",
        TRANSLATIONS_EN / "theory" / "minimal_statistical_language_audit.md",
        TRANSLATIONS_EN / "theory" / "mdl_identifiability_grokking_derivation.md",
        TRANSLATIONS_EN / "theory" / "weekend_theory_update.md",
        TRANSLATIONS_EN / "theory" / "measure_robustness_and_gaussian_alignment.md",
        TRANSLATIONS_EN / "architecture_bias" / "website_estimator_full.md",
    ]
    missing_theory_translations = [str(path) for path in required_translation_files if not path.exists()]
    if missing_theory_translations:
        raise RuntimeError(f"缺少英文理论补充翻译：{missing_theory_translations}")
    output = SITE_ROOT / "en"
    output.mkdir(parents=True, exist_ok=True)
    build_paper_en(experiments, output)
    build_ledger_en(experiments, output)
    build_references_en(output)
    build_theory_core_en(output)
    build_experiment_pages_en(experiments, output)
    build_post_upload_en()


def copy_assets() -> None:
    assets = SITE_ROOT / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    shutil.copy2(WEB_ASSETS / "site.css", assets / "site.css")
    shutil.copy2(WEB_ASSETS / "site.js", assets / "site.js")
    figure_output = assets / "figures"
    figure_output.mkdir(parents=True, exist_ok=True)
    for figure in FIGURE_ROOT.glob("*.png"):
        shutil.copy2(figure, figure_output / figure.name)
    for folder, names in READER_ASSETS.items():
        output = assets / folder
        output.mkdir(exist_ok=True)
        for name in names:
            shutil.copy2(ROOT / "assets" / folder / name, output / name)


def copy_public_theory_sources() -> None:
    """把理论源稿放入静态站点，方便从网页直接复查完整版本。"""
    sources = {
        **{f"{lang}/{stem}_{lang}.md": ROOT / f"{stem}_{lang}.md"
           for stem in STUDIES for lang in ("zh", "en")},
        **{f"{lang}/epilogue_{lang}.md": ROOT / f"epilogue_{lang}.md" for lang in ("zh", "en")},
        "zh/ait_connections_zh.md": ROOT / "ait_connections_zh.md",
        "en/ait_connections_en.md": ROOT / "ait_connections_en.md",
        "zh/width_double_descent_zh.md": ROOT / "width_double_descent_zh.md",
        "en/width_double_descent_en.md": ROOT / "width_double_descent_en.md",
        "zh/complexity_measurement_methods_zh.md": ROOT / "complexity_measurement_methods_zh.md",
        "en/complexity_measurement_methods_en.md": ROOT / "complexity_measurement_methods_en.md",
        "zh/minimal_strict_statistical_language_tutorial_zh.md": ROOT / "minimal_strict_statistical_language_tutorial_zh.md",
        "zh/minimal_strict_statistical_language_zh.md": POST_UPLOAD / "theory" / "minimal_strict_statistical_language_zh.md",
        "zh/minimal_statistical_language_audit_zh.md": POST_UPLOAD / "theory" / "minimal_statistical_language_audit_zh.md",
        "zh/WEEKEND_THEORY_UPDATE.md": POST_UPLOAD / "theory" / "WEEKEND_THEORY_UPDATE.md",
        "zh/MDL_FRONTIER_AND_GROKKING.md": POST_UPLOAD / "theory" / "MDL_FRONTIER_AND_GROKKING.md",
        "zh/mdl_identifiability_grokking_derivation_zh.md": POST_UPLOAD / "theory" / "mdl_identifiability_grokking_derivation_zh.md",
        "zh/MEASURE_ROBUSTNESS_AND_GAUSSIAN_ALIGNMENT_ZH.md": POST_UPLOAD / "theory" / "MEASURE_ROBUSTNESS_AND_GAUSSIAN_ALIGNMENT_ZH.md",
        "en/probability_language.md": TRANSLATIONS_EN / "theory" / "probability_language.md",
        "en/minimal_statistical_language_audit.md": TRANSLATIONS_EN / "theory" / "minimal_statistical_language_audit.md",
        "en/weekend_theory_update.md": TRANSLATIONS_EN / "theory" / "weekend_theory_update.md",
        "en/mdl_identifiability_grokking_derivation.md": TRANSLATIONS_EN / "theory" / "mdl_identifiability_grokking_derivation.md",
        "en/measure_robustness_and_gaussian_alignment.md": TRANSLATIONS_EN / "theory" / "measure_robustness_and_gaussian_alignment.md",
    }
    for stem, *_ in NOVEMBER_PAGES:
        for language in ("zh", "en"):
            relative = f"{language}/{stem}_{language}.md"
            sources[relative] = ROOT / f"{stem}_{language}.md"
    for topic in READER_TOPICS:
        for language in ("zh", "en"):
            name = f"reader_notes/{topic}_{language}.md"
            sources[f"{language}/{name}"] = ROOT / name
    output = SITE_ROOT / "source_docs"
    for relative, source in sources.items():
        if not source.exists():
            raise RuntimeError(f"缺少理论源稿：{source}")
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def copy_november_assets() -> None:
    """只发布各专题根目录的轻量证据，不递归收集原始结果或临时缓存。"""
    allowed = {".json", ".csv", ".py", ".txt", ".png", ".svg"}
    for stem, *_ in NOVEMBER_PAGES:
        source = (ROOT / stem).parent
        if not source.is_relative_to(NOVEMBER_ROOT):
            continue
        published = []
        for path in sorted(source.iterdir()):
            is_readme = path.name in {"README_zh.md", "README_en.md"}
            is_norm_endpoints = path == NOVEMBER_ROOT / "training_controls/endpoints.csv.gz"
            if not path.is_file() or path.name.startswith(".") or not (path.suffix.lower() in allowed or is_readme or is_norm_endpoints):
                continue
            if path.stat().st_size > 20 * 1024 * 1024:
                raise RuntimeError(f"新增公开附件过大，需要明确整理：{path}")
            destination = SITE_ROOT / "assets" / "updates_20261106" / path.relative_to(NOVEMBER_ROOT)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
            published.append(destination)
        package = SITE_ROOT / "assets" / "updates_20261106" / source.relative_to(NOVEMBER_ROOT) / "package.zip"
        # 固定ZIP元数据，避免重建网站产生无意义的二进制变化。
        with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for path in published:
                info = zipfile.ZipInfo(path.name, date_time=(2026, 11, 6, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                archive.writestr(info, path.read_bytes())


def build_october_theory_pages() -> None:
    """发布双语理论说明，不改正式论文，也不将方法方案伪装成新实验。"""
    specifications = (
        ("epilogue", "epilogue.html",
         "从神经网络的压缩能力到大语言模型的智能", "From Neural Compression to Intelligence in Large Language Models",
         "语言保留了什么结构？预测下一个符号为什么可能让网络学会复用这些结构？",
         "What structure does language preserve, and why might predicting the next symbol lead a network to reuse it?"),
        ("ait_connections", "ait-connections.html",
         "神经网络泛化与算法信息论", "Neural Network Generalization and Algorithmic Information Theory",
         "从丰富表示、简单性偏置与精度调节，连接复杂度、共享结构、信息增益和数据量相变。",
         "Connecting rich representations, simplicity bias, and precision adjustment to complexity, shared structure, information gain, and sample-size transitions."),
        ("width_double_descent", "width-double-descent.html",
         "双下降解释与宽度证据", "Double descent and width evidence",
         "容量轴与时间轴的条件解释、E38完整SMC结果及明确标注的探索对照。",
         "A conditional account of capacity and time axes, complete E38 SMC results, and explicitly labeled exploratory comparisons."),
        ("complexity_measurement_methods", "complexity-methods.html",
         "复杂度测量方法", "Complexity measurement methods",
         "规则的有限查询估计与训练快照所实现函数的测量方案；尚未新增验证实验。",
         "Proposed finite-query estimation of rules and measurement of functions implemented by checkpoints; no new validation experiments."),
    ) + NOVEMBER_PAGES
    for language in ("zh", "en"):
        output = SITE_ROOT if language == "zh" else SITE_ROOT / "en"
        routes = {
            (ROOT / f"theory_core_{language}.md").resolve(): output / "theory-core.html",
            **{(ROOT / f"{stem}_{language}.md").resolve(): output / (stem.replace("_", "-") + ".html")
               for stem in STUDIES},
            (ROOT / f"references_{language}.md").resolve(): output / "references.html",
            (ROOT / f"evidence_ledger_{language}.md").resolve(): output / "evidence-ledger.html",
            (ROOT / f"width_double_descent_{language}.md").resolve(): output / "width-double-descent.html",
            (ROOT / f"complexity_measurement_methods_{language}.md").resolve(): output / "complexity-methods.html",
            (ROOT / f"ait_connections_{language}.md").resolve(): output / "ait-connections.html",
            (POST_UPLOAD / "theory/minimal_strict_statistical_language_zh.md").resolve(): output / "post-upload-language.html",
            (TRANSLATIONS_EN / "theory/probability_language.md").resolve(): output / "post-upload-language.html",
            (POST_UPLOAD / "theory/mdl_identifiability_grokking_derivation_zh.md").resolve(): output / "post-upload-mdl.html",
            (TRANSLATIONS_EN / "theory/mdl_identifiability_grokking_derivation.md").resolve(): output / "post-upload-mdl.html",
        }
        for stem, filename, *_ in specifications:
            for target_language in ("zh", "en"):
                destination_root = SITE_ROOT if target_language == "zh" else SITE_ROOT / "en"
                routes[(ROOT / f"{stem}_{target_language}.md").resolve()] = destination_root / filename
        for directory in EXPERIMENT_ROOT.glob("experiment_*"):
            match = re.match(r"experiment_(\d+)_", directory.name)
            if not match or not 1 <= int(match[1]) <= 38:
                continue
            number = int(match[1])
            destination = output / f"experiments/e{number:02d}.html"
            for source in directory.glob("*.md"):
                routes[source.resolve()] = destination
            routes[(TRANSLATIONS_EN / f"experiments/e{number:02d}.md").resolve()] = destination
            routes[(TRANSLATIONS_EN / f"post_upload/e{number:02d}.md").resolve()] = destination

        def rewrite_link(match: re.Match[str], source_dir: Path) -> str:
            raw = match.group(1)
            target, separator, fragment = raw.partition("#")
            if not target or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", target):
                return match.group(0)
            source = (source_dir / target).resolve()
            if source in routes:
                destination = routes[source]
                # 只保留在中英文源稿中显式共用的稳定锚点。
                if fragment not in {
                    "theory-core.html": {"minimal-sufficient-representation", "macro-universality", "training-precision-allocation", "training-time-agreement", "weighted-contraction", "order-stability"},
                    "interpretation-update.html": {"features-and-task-scope", "training-precision-allocation", "grokking-precision-selection", "volume-curve-composition", "macro-universality", "radial-toy-model"},
                    "ait-connections.html": {"continuous-output-resolution", "hard-function-resolution", "levin-temperature", "deep-ensemble-prediction", "relative-simplicity", "neural-dialects", "useful-bias", "parity-construction"},
                    "epilogue.html": {"two-compressions", "renaming", "static-test"},
                    "tinystories.html": {"read", "performance", "tokens", "protocol", "scale"},
                    "interpretability.html": {"length", "bias", "dual-reference", "xor", "translation", "knowledge", "cognition"},
                    "update-geometry.html": {"order-stability", "norm-loss-width"},
                    "update-consensus.html": {"training-time-agreement"},
                    "update-related-work.html": {"omnigrok"},
                    "width-double-descent.html": {"rule30-width-transition", "post-fit-generalization-lag", "rule30-norm-data-gap", "effective-loss", "rule30-effective-check", "width-concentration"},
                    "static-volume.html": {"ordering", "resources", "pressure", "duel-depth", "limits", "shared-feasibility", "coordination", "edge-cost", "logic-gates", "derivations", "sgd-norm"},
                    "static-features.html": {"switch", "transfer", "joint", "complements", "same-sign"},
                    "update-training-controls.html": {"rule30-norm-agreement"},
                }.get(destination.name, ()):
                    fragment = ""
            elif source.is_relative_to(ROOT / "assets"):
                destination = SITE_ROOT / "assets" / source.relative_to(ROOT / "assets")
            elif source.is_relative_to(NOVEMBER_ROOT):
                destination = SITE_ROOT / "assets" / "updates_20261106" / source.relative_to(NOVEMBER_ROOT)
                if not destination.is_file():
                    raise RuntimeError(f"专题链接未纳入公开附件：{raw}")
            elif source.is_relative_to(ROOT):
                destination = source
            else:
                raise RuntimeError(f"公开理论页不能链接框架目录外的本地材料：{raw}")
            relative = Path(os.path.relpath(destination, output)).as_posix()
            return f"]({relative}{'#' + fragment if separator and fragment else ''})"

        def linked_markdown(path: Path) -> str:
            return re.sub(r"\]\(([^)]+)\)", lambda m: rewrite_link(m, path.parent), read_text(path))

        for stem, filename, title_zh, title_en, description_zh, description_en in specifications:
            source_path = ROOT / f"{stem}_{language}.md"
            source = linked_markdown(source_path)
            body, toc = render_markdown(strip_first_h1(source))
            if filename in {"research-updates.html", "update-scaffolding.html", "update-geometry.html", "update-consensus.html"}:
                body = recent_updates.latest_notice(language, "") + body
            is_chinese = language == "zh"
            title = title_zh if is_chinese else title_en
            back = "返回理论核心 →" if is_chinese else "Back to core theory →"
            if any(filename == row[1] for row in NOVEMBER_PAGES):
                label = "本轮进展总览" if is_chinese else "Research update overview"
                body = f'<nav class="ledger-path"><a href="research-updates.html">{label}</a></nav>' + body
            if source_path.is_relative_to(NOVEMBER_ROOT):
                package = SITE_ROOT / "assets" / "updates_20261106" / source_path.parent.relative_to(NOVEMBER_ROOT) / "package.zip"
                package_href = Path(os.path.relpath(package, output)).as_posix()
                label = "下载本专题公开材料包（ZIP）" if is_chinese else "Download this topic's public materials (ZIP)"
                note = "包含双语说明与已发布附件；核验范围见正文。" if is_chinese else "Includes both language versions and published attachments; verification scope is stated below."
                body = f'<p class="source-bar"><a href="{package_href}" download>{label}</a><span>{note}</span></p>' + body
                topic = source_path.parent.name
                if topic in READER_TOPICS:
                    intro, _ = render_markdown(linked_markdown(ROOT / "reader_notes" / f"{topic}_{language}.md"))
                    if topic == "scaffolding":
                        assets = Path(os.path.relpath(SITE_ROOT / "assets/mod3_reproduction", output)).as_posix()
                        names = ("训练源码", "运行说明") if is_chinese else ("Training sources", "Run instructions")
                        intro += (f'<p><a href="{assets}/original_sources.zip">{names[0]}</a> · '
                                  f'<a href="{assets}/README_{language}.md">{names[1]}</a></p>')
                    body = f'<div class="reader-intro">{intro}</div>' + body
            eyebrow = "理论补充 · 证据与方案分开" if is_chinese else "Theory supplement · Evidence and proposals distinguished"
            if filename == "epilogue.html":
                eyebrow = "研究结语 · 机制假说" if is_chinese else "Epilogue · A mechanistic hypothesis"
            if filename == "complexity-methods.html":
                body = sample_size_entry(language, "") + body
            page = page_template(
                title=title,
                description=description_zh if is_chinese else description_en,
                eyebrow=eyebrow,
                body=body,
                sidebar=toc_sidebar(toc, f'<a class="sidebar-action" href="theory-core.html">{back}</a>', language=language),
                prefix="" if is_chinese else "../",
                nav_prefix="",
                active="core",
                page_kind="core",
                language=language,
                switch_href=f"en/{filename}" if is_chinese else f"../{filename}",
            )
            (output / filename).write_text(page, encoding="utf-8")


def story_reader(zh: bool, prefix: str) -> str:
    def select(key: str, cn: str, en: str) -> str:
        return f'<label>{cn if zh else en}<select id="story-{key}"></select></label>'

    return f"""
    <section class="story-reader tex2jax_ignore" id="story-reader" hidden>
      <div class="story-controls">
        {select("level", "采样档位", "CE level")}
        {select("prompt", "开头", "Opening")}
        {select("control", "训练对照", "Training run")}
        {select("temperature", "温度", "Temperature")}
        {select("seed", "解码种子", "Decode seed")}
        <label class="story-blind"><input type="checkbox" id="story-blind">{"盲读" if zh else "Blind"}</label>
      </div>
      <p lang="en" id="story-opening"></p>
      <div id="story-pair"></div>
      <p id="story-status" role="status"></p>
    </section>
    <script src="{prefix}assets/continuations.js"></script>
    """


def write_study_archive(dest: Path, folder: Path, names: tuple[str, ...], date: str) -> None:
    with zipfile.ZipFile(dest, "w") as archive:
        for name in names:
            entry = zipfile.ZipInfo(name, tuple(map(int, date.split("-"))) + (0, 0, 0))
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, (folder / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)


def build_static_studies() -> None:
    """主题名同时确定源稿、双语页面、资源目录和复核包的路径。"""
    # 让直接打开 HTML 的读者也能读样本，无需 fetch、服务器或远端模型。
    data = json.loads(read_text(SITE_ROOT / "assets/tinystories/samples.json"))
    reader = read_text(WEB_ASSETS / "story-reader.js")
    payload = json.dumps(data, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    (SITE_ROOT / "assets/continuations.js").write_text(f"{reader.rstrip()}({payload});\n", encoding="utf-8")
    for stem, (files, _) in STUDIES.items():
        assets = SITE_ROOT / "assets" / stem
        filename = stem.replace("_", "-") + ".html"
        date = STUDY_DATES[stem]
        write_study_archive(assets / "evidence.zip", assets, files, date)
        if stem in RUN_SOURCES:
            write_study_archive(assets / "source.zip", ROOT / "reproduction" / stem, RUN_SOURCES[stem], date)

        for language in ("zh", "en"):
            zh = language == "zh"
            prefix = "" if zh else "../"
            output = SITE_ROOT if zh else SITE_ROOT / "en"
            source = read_text(ROOT / f"{stem}_{language}.md")
            source = source.replace("(assets/", f"({prefix}assets/")
            body, toc = render_markdown(strip_first_h1(source))
            if stem == "tinystories":
                if body.count("<!-- STORY_READER -->") != 1:
                    raise ValueError("TinyStories 续写入口缺失")
                body = body.replace("<!-- STORY_READER -->", story_reader(zh, prefix))
            label = "复核数据与脚本 (ZIP)" if zh else "Data and checks (ZIP)"
            eyebrow = "独立研究专题" if zh else "Research special"
            if stem == "interpretability":
                eyebrow = "理论讨论 · 机制猜想" if zh else "Essay · Working hypotheses"
                label = "实验源码与复核表 (ZIP)" if zh else "Experiment code and data (ZIP)"
            elif stem == "mnist_cnn_features":
                eyebrow = "独立实验" if zh else "Independent experiment"
            elif stem in DECEMBER_TOPICS:
                eyebrow = "实证专题" if zh else "Empirical study"
            source_label = "实验复现入口" if zh else "Reproduce the experiments"
            repo = "https://github.com/ball-lightning6/neural-sculpting-paradigm/tree/master/research/neural_k_framework"
            folders = {**{key: f"reproduction/{key}" for key in RUN_SOURCES},
                       "interpretability": "assets/interpretability"}
            links = []
            if stem in RUN_SOURCES:
                guide = "字段与复核说明" if zh else "Data and verification notes"
                run_label = "从头运行源码 (ZIP)" if zh else "Source for reruns (ZIP)"
                links += [f'<a href="{prefix}assets/{stem}/source.zip" download>{run_label}</a>',
                          f'<a href="{prefix}assets/{stem}/evidence.zip" download>{label}</a>',
                          f'<a href="{prefix}assets/{stem}/guide_{language}.md">{guide}</a>']
            links.append(f'<a href="{repo}/{folders.get(stem, "reproduction")}">{source_label}</a>')
            heading = "实验材料" if zh else "Materials"
            body += (f'<div class="source-bar"><span>{heading}</span><div>'
                     + " ".join(links) + '</div></div>')
            download = f'<a class="sidebar-action" href="{prefix}assets/{stem}/evidence.zip">{label}</a>'
            page = page_template(
                title=first_heading(source, "Static volume"),
                description=STUDY_DESCRIPTIONS[stem][0 if zh else 1],
                eyebrow=f"{eyebrow} · {date}",
                body=body, sidebar=toc_sidebar(toc, download, language),
                prefix=prefix, nav_prefix="", active="core" if stem == "interpretability" else "post-upload",
                page_kind=filename[:-5],
                language=language, switch_href=("en/" if zh else "../") + filename,
            )
            (output / filename).write_text(page, encoding="utf-8")


def build_recent_pages() -> None:
    """新问题独立编号，既有问题的补充由原实验页面承载。"""
    for language in ("zh", "en"):
        is_chinese = language == "zh"
        output = SITE_ROOT if is_chinese else SITE_ROOT / "en"
        prefix = "" if is_chinese else "../"
        source = recent_updates.document("", language, prefix, "")
        body, toc = render_markdown(strip_first_h1(source))
        label = "全部实验" if is_chinese else "All experiments"
        page = page_template(
            title=first_heading(source, "研究增补" if is_chinese else "Research update"),
            description=("按问题整理11月的新实验、原页补充与证据边界。" if is_chinese else
                         "November experiments, additions to earlier pages, and the limits of the evidence, organized by question."),
            eyebrow="研究进展 · 2026-11-23" if is_chinese else "Research update · 2026-11-23",
            body=volume_entry(language) + body,
            sidebar=toc_sidebar(toc, f'<a class="sidebar-action" href="experiments/index.html">{label}</a>', language),
            prefix=prefix, nav_prefix="", active="post-upload", page_kind="research-update",
            language=language,
            switch_href="en/research-updates-latest.html" if is_chinese else "../research-updates-latest.html",
        )
        (output / "research-updates-latest.html").write_text(page, encoding="utf-8")
        for code, title_zh, title_en, href, summary_zh, summary_en in recent_updates.NEW_EXPERIMENTS:
            slug = code.lower()
            asset_prefix = "../" if is_chinese else "../../"
            source = recent_updates.document(recent_updates.NEW_TOPICS[slug], language, asset_prefix, "../")
            body, toc = render_markdown(strip_first_h1(source))
            if slug == "e39":
                label = ("独立实验：静态采样能预测 CNN 对笔迹的响应吗？" if is_chinese else
                         "Independent experiment: Can static sampling predict CNN responses to handwriting?")
                body += f'<p><a href="../mnist-cnn-features.html">{label}</a></p>'
            overview_label = "返回本次增补总览" if is_chinese else "Back to this update"
            page = page_template(
                title=f"{code} {title_zh if is_chinese else title_en}",
                description=summary_zh if is_chinese else summary_en,
                eyebrow="实验档案 · 2026-11-23" if is_chinese else "Experiment archive · 2026-11-23",
                body=body,
                sidebar=toc_sidebar(toc, post_upload_experiment_nav("../", language), language),
                prefix=asset_prefix, nav_prefix="../", active="experiments", page_kind="experiment",
                language=language,
                switch_href=f"../en/{href}" if is_chinese else f"../../{href}",
                article_footer=f'<footer class="article-footer"><a href="../research-updates-latest.html">{overview_label}</a></footer>',
            )
            (output / href).write_text(page, encoding="utf-8")


def prepare_site_root() -> None:
    resolved = SITE_ROOT.resolve()
    if resolved.parent != ROOT.resolve():
        raise RuntimeError(f"拒绝清理意外路径：{resolved}")
    if SITE_ROOT.exists():
        shutil.rmtree(SITE_ROOT)
    SITE_ROOT.mkdir(parents=True)


def write_manifest(experiments: list[Experiment]) -> None:
    experiment_items = [
        {
            "id": item.code,
            "title_zh": item.title,
            "title_en": EXPERIMENTS_EN[item.number]["title"],
            "page_zh": f"experiments/{item.slug}",
            "page_en": f"en/experiments/{item.slug}",
        }
        for item in experiments
    ]
    experiment_items.extend(
        {
            "id": code,
            "title_zh": title_zh,
            "title_en": title_en,
            "page_zh": href,
            "page_en": f"en/{href}",
        }
        for code, title_zh, title_en, href, _summary_zh, _summary_en in POST_UPLOAD_EXPERIMENTS
    )
    payload = {
        "title": "Neural K 研究档案",
        "entry": "index.html",
        "languages": {"zh-CN": "index.html", "en": "en/index.html"},
        "core_theory": {"zh-CN": "theory-core.html", "en": "en/theory-core.html"},
        "epilogue": {"zh-CN": "epilogue.html", "en": "en/epilogue.html"},
        **{stem: {
            "date": STUDY_DATES[stem],
            "entry": {"zh-CN": stem.replace("_", "-") + ".html", "en": "en/" + stem.replace("_", "-") + ".html"},
            "evidence": f"assets/{stem}/evidence.zip",
        } for stem in STUDIES},
        "october_theory": {
            "algorithmic_information": {"zh-CN": "ait-connections.html", "en": "en/ait-connections.html"},
            "double_descent": {"zh-CN": "width-double-descent.html", "en": "en/width-double-descent.html"},
            "complexity_methods": {"zh-CN": "complexity-methods.html", "en": "en/complexity-methods.html"},
        },
        "october_2026_extensions": {
            "date": "2026-10-27",
            "experiments": [slug.upper() for slug in OCTOBER_EXTENSIONS],
            "anchor": "update-20261027",
            "categories": {
                "training_correspondence": ["E36"],
                "complexity": ["E31", "E33"],
                "measure_robustness": ["E37"],
                "memory_calibration": ["E32"],
            },
        },
        "november_2026_update": {
            "baseline": "3834fb3",
            "through": "2026-11-06",
            "entry": {"zh-CN": "research-updates.html", "en": "en/research-updates.html"},
            "pages": [{"source_stem": row[0], "zh-CN": row[1], "en": f"en/{row[1]}"} for row in NOVEMBER_PAGES],
            "experiment_links": NOVEMBER_EXPERIMENT_LINKS,
            "new_experiment_ids": [],
        },
        "november_23_2026_update": recent_updates.manifest(),
        "experiment_count": len(experiment_items),
        "experiments": experiment_items,
    }
    (SITE_ROOT / "site-manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def normalize_generated_html() -> None:
    for path in SITE_ROOT.rglob("*.html"):
        source = path.read_text(encoding="utf-8")
        normalized = "\n".join(line.rstrip() for line in source.splitlines()) + "\n"
        path.write_text(normalized, encoding="utf-8")


def main() -> None:
    experiments = [e for e in load_experiments() if e.number <= 30]
    if len(experiments) != 30:
        raise RuntimeError(f"预期 30 个实验目录，实际得到 {len(experiments)} 个。")
    missing_extensions = [
        str(path) for slug in OCTOBER_EXTENSIONS for path in october_extension_paths(slug)
        if not path.is_file()
    ]
    missing_extensions.extend(
        str(path) for stem in ("ait_connections", "epilogue") for language in ("zh", "en")
        if not (path := ROOT / f"{stem}_{language}.md").is_file()
    )
    missing_extensions.extend(
        str(path) for stem, *_ in NOVEMBER_PAGES for language in ("zh", "en")
        if not (path := ROOT / f"{stem}_{language}.md").is_file()
    )
    missing_extensions.extend(
        str(path) for topic in READER_TOPICS for language in ("zh", "en")
        if not (path := ROOT / "reader_notes" / f"{topic}_{language}.md").is_file()
    )
    missing_extensions.extend(
        str(path) for folder, names in READER_ASSETS.items() for name in names
        if not (path := ROOT / "assets" / folder / name).is_file()
    )
    missing_extensions.extend(str(path) for path in recent_updates.required_files() if not path.is_file())
    missing_extensions.extend(
        str(path) for folder, names in RUN_SOURCES.items() for name in names
        if not (path := ROOT / "reproduction" / folder / name).is_file()
    )
    missing_extensions.extend(
        str(path) for stem in STUDIES for language in ("zh", "en")
        if not (path := ROOT / f"{stem}_{language}.md").is_file()
    )
    if missing_extensions:
        raise RuntimeError(f"新增双语源稿未齐，不清理现有站点：{missing_extensions}")
    prepare_site_root()
    copy_assets()
    copy_public_theory_sources()
    copy_november_assets()
    recent_updates.copy_assets(SITE_ROOT)
    build_paper(experiments)
    build_ledger(experiments)
    build_references()
    build_theory_core()
    build_experiment_pages(experiments)
    build_post_upload()
    build_english_site(experiments)
    build_canonical_increment_pages()
    build_october_theory_pages()
    build_recent_pages()
    build_static_studies()
    write_manifest(experiments)
    normalize_generated_html()
    html_count = len(list(SITE_ROOT.rglob("*.html")))
    print(f"Built {html_count} HTML pages in {SITE_ROOT}")


if __name__ == "__main__":
    main()
