"""从复核包重绘图，默认用无界面的 Agg 后端。"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from check import PAIRS, ROOT, rows

INK, TEAL, RUST = "#162e37", "#006c60", "#b34622"
BOTH = LinearSegmentedColormap.from_list("effects", ["#22578b", "#f8f8f5", "#bd381d"])
POS = LinearSegmentedColormap.from_list("responses", ["#edf5f4", "#65bbb0", "#004e4b"])
GROUPS = ["P", "A", "B", "sgd", "adam"]

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 12,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": "#9aafac",
        "axes.titleweight": "bold",
        "ytick.color": INK,
        "xtick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)


def save(fig, stem, zh):
    fig.savefig(
        ROOT / (stem + ("_zh.png" if zh else "_en.png")),
        dpi=160,
        bbox_inches="tight",
        pad_inches=0.15,
        facecolor="white",
    )
    plt.close(fig)


def grid(labels, names, width):
    nr, nc = len(labels), len(names)
    fig, axes = plt.subplots(nr, nc, figsize=(width, width * nr / nc), squeeze=False)
    fig.subplots_adjust(hspace=0.14, wspace=0.10, left=0.15, right=0.99, top=0.90, bottom=0.08)
    for ax in axes.flat:
        ax.axis("off")
    for ax, name in zip(axes[0], names):
        ax.set_title(name, fontsize=11, pad=10)
    for ax, label in zip(axes[:, 0], labels):
        ax.text(-0.13, 0.5, label, transform=ax.transAxes, ha="right", va="center", weight="bold")
    return fig, axes


def image(ax, mat, cmap, low, high):
    ax.imshow(mat, interpolation="nearest", cmap=cmap, vmin=low, vmax=high)


def handwriting(zh):
    with np.load(ROOT / 'responses.npz', allow_pickle=False) as data:
        ix = np.where(data['labels'] == 8)[0][:4]
        fig, ax = grid(
            [f"#{k}" for k in data["ids"][ix]],
            ["笔迹" if zh else "Input", "SMC A", "SMC B", "SGD", "Adam", "未训练" if zh else "Prior"],
            9.1,
        )
        for j, i in enumerate(ix):
            image(ax[j, 0], data["examples"][j], "gray_r", 0, 255)
            for l, g in enumerate(("A", "B", "sgd", "adam", "P"), 1):
                image(ax[j, l], data[g + "_occlusion"][i].reshape(5, 5), BOTH, -0.65, 0.65)
        fig.text(
            0.56,
            0.014,
            "蓝：相对较小        遮挡效应残差        红：相对较大"
            if zh
            else "Blue: lower        Residual occlusion effect        Red: higher",
            ha="center",
            fontsize=11,
        )
        save(fig, "handwriting", zh)


def pair_table(zh):
    scores = {(r["metric"], r["pair"]): float(r["mean"]) for r in rows("mean_pairs")}
    scores.update({(r["metric"], p): float(r[p]) for r in rows("channel_similarity") for p in PAIRS})
    metrics = [
        ("label_agreement", "答案一致率", "Answer agreement"),
        ("matched_kernels", "一层卷积核", "Layer 1 filters"),
        ("response1", "一层激活图", "Layer 1 activations"),
        ("response2", "二层激活图", "Layer 2 activations"),
        ("gram", "二层表征残差", "Layer 2 residual"),
        ("occlusion", "遮挡残差", "Occlusion residual"),
        ("mean_ablation2", "二层替换效应", "Layer 2 intervention"),
    ]
    val = np.array([[scores[k, p] for p in PAIRS] for k, *_ in metrics])
    fig, ax = plt.subplots(figsize=(9, 5.0))
    ax.imshow(val, cmap=POS, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(6), ["SGD\nSGD", "Adam\nAdam", "SMC\nSMC", "SGD\nAdam", "SMC\nSGD", "SMC\nAdam"])
    ax.set_yticks(range(len(metrics)), [v[1 if zh else 2] for v in metrics])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=8)
    ax.spines[:].set_visible(False)
    for i, row in enumerate(val):
        for j, x in enumerate(row):
            ax.text(
                j,
                i,
                f"{x:.3f}",
                color="white" if x > 0.66 else INK,
                ha="center",
                va="center",
                weight="bold",
            )
    ax.axvline(2.5, color="white", lw=4)
    for i in range(len(metrics) - 1):
        ax.axhline(i + 0.5, color="white", lw=1)
    save(fig, "pairs", zh)


def channels(f, zh):
    text = (
        ["核 1", "核 2", "核 3", "核 4", "二层最大化", "真实局部", "输入 8", "输入 3"]
        if zh
        else ["Filter 1", "Filter 2", "Filter 3", "Filter 4", "L2 max", "Patch", "Input 8", "Input 3"]
    )
    fig, ax = grid(["未训练" if zh else "Prior", "SMC A", "SMC B", "SGD", "Adam"], text, 10)
    for i, g in enumerate(GROUPS):
        for j, k in enumerate(f[g + "_kernel"]):
            v = np.max(np.abs(k))
            image(ax[i, j], k, BOTH, -v, v)
        image(ax[i, 4], f[g + "_am2"][0], "gray_r", 0, 1)
        patch = f[g + "_patch2"][0, 0]
        if patch.min() >= 0:
            image(ax[i, 5], patch, "gray_r", 0, 255)
        else:
            ax[i, 5].text(0.5, 0.5, "无激活" if zh else "Inactive", ha='center')
        act = f[g + "_map2"][:2, 0]
        for j, m in enumerate(act):
            image(ax[i, 6 + j], m, POS, 0, max(act.max(), 1e-12))
    fig.text(
        0.56,
        0.018,
        "左：第一层的全部卷积核      右：第二层通道 1 的局部与响应"
        if zh
        else "Left: all first-layer filters      Right: local patterns and activations of layer 2, channel 1",
        fontsize=11,
        ha="center",
    )
    save(fig, "channels", zh)


def occlusion(f, zh):
    fig, ax = grid(
        ["SMC A", "SMC B", "SGD", "Adam"],
        ["输入", "Grad-CAM", "读出贡献", "遮挡降幅"]
        if zh
        else ["Input", "Grad-CAM", "Contribution", "Occlusion drop"],
        6.8,
    )
    for i, g in enumerate(GROUPS[1:]):
        image(ax[i, 0], f["pics"][0], "gray_r", 0, 255)
        cam = f[g + "_gradcam"][0]
        image(ax[i, 1], cam, POS, 0, max(cam.max(), 1.0e-12))
        if not cam.any():
            ax[i, 1].text(2, 2, "全零" if zh else "All zeros", ha="center", va="center", weight="bold")
        for j, k in enumerate(("contrib", "occlusion"), 2):
            z = f[g + "_" + k][0]
            v = np.max(np.abs(z))
            image(ax[i, j], z, BOTH, -v, v)
    save(fig, "occlusion", zh)


def initialization(zh):
    table = {(v["design"], v["setting"], v["optimizer"]): v for v in rows("comparisons")}
    ref = next(
        float(v["mean"]) for v in rows("mean_pairs") if v["pair"] == "SMC_SMC" and v["metric"] == "gram"
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, design, keys, ticks, title in [
        (
            axes[0],
            "orig",
            ["large", "base", "half", "quarter", "eighth"],
            ["1.5", "1", "0.5", "0.25", "0.125"],
            "独立起点：标准差倍率" if zh else "Independent starts: scale factor",
        ),
        (
            axes[1],
            "reuse",
            ["none", "r50", "r90", "full"],
            ["0", "0.5", "0.9", "1"],
            "同族起点：初值相关系数" if zh else "Shared starts: correlation",
        ),
    ]:
        for opt, color, marker in [("sgd", TEAL, "o"), ("adam", RUST, "s")]:
            for stat, style in [("within", "-"), ("cross", ":")]:
                y = [float(table[design, k, opt]["gram_" + stat]) for k in keys]
                ax.plot(
                    ticks,
                    y,
                    color=color,
                    marker=marker,
                    ls=style,
                    lw=2,
                    label=opt.upper() if opt == "sgd" else "Adam",
                )
        ax.axhline(ref, ls="--", c="#5a728a", lw=1.6, label="SMC")
        ax.set_ylim(0, 1.06)
        ax.set_title(title, pad=14, fontsize=13)
        ax.grid(axis="y", color="#e2e9ea")
        ax.set_axisbelow(True)
    axes[0].set_ylabel("二层表征残差相似度" if zh else "Layer 2 residual similarity")
    fig.subplots_adjust(bottom=0.25, wspace=0.13)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles[::2], ["SGD", "Adam", "SMC 内" if zh else "Within SMC"], loc="lower center", ncol=3
    )
    fig.text(
        0.5,
        0.117,
        "实线：训练组内    点线：训练与独立 SMC 对比"
        if zh
        else "Solid: within training method    Dotted: training vs. independent SMC",
        ha="center",
        fontsize=11,
    )
    save(fig, "initialization", zh)


if __name__ == "__main__":
    with np.load(ROOT / "features.npz", allow_pickle=False) as features:
        for zh in [True, False]:
            handwriting(zh)
            pair_table(zh)
            channels(features, zh)
            occlusion(features, zh)
            initialization(zh)
    if (ROOT / 'sweep_means.csv').exists():
        import sweep_figures

        sweep_figures.run()
