"""从同目录公开表绘制中英文图。需要 NumPy、Matplotlib 和中文字体。"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent
INK, MUTED, LINE = "#162e37", "#51626b", "#dce5e4"
TEAL, RUST, BLUE = "#006c60", "#b34622", "#305690"
METHODS = ("pool", "chain", "sgd", "white", "adam")
COLORS = [TEAL, TEAL, BLUE, BLUE, BLUE]
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False, "font.size": 12, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": "#9aafac", "axes.titleweight": "bold",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 11,
})


def rows(stem):
    with (ROOT / (stem + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def labels(zh):
    return (["静态 SMC", "静态独立链", "SGD", "白化 SGD", "Adam"] if zh else
            ["Static SMC", "Static chains", "SGD", "Whitened SGD", "Adam"])


def axis(ax, names, title):
    ax.set_title(title, pad=15, loc="left", fontsize=14)
    ax.set_yticks(np.arange(len(names)), labels=names)
    ax.set_ylim(len(names)-.5, -.5)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0, pad=8, labelsize=11)
    ax.grid(axis="x", color=LINE, lw=.9)


def save(fig, stem, lang):
    fig.savefig(ROOT / f"{stem}_{lang}.png", facecolor="white", dpi=178, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def switch(lang):
    zh = lang == "zh"
    data = {(r["method"], r["metric"]): r for r in rows("swap")}
    fig, ax = plt.subplots(figsize=(9.6, 4.2))
    axis(ax, labels(zh), "翻号后，交换任务能答对多少？" if zh else "Accuracy on the swapped task")
    ax.set(xticks=[50, 55, 60, 65, 70, 75], xlim=(48.6, 76.8))
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.axhline(1.5, color="#aebfbb", lw=1, ls="--")
    for i, key in enumerate(METHODS):
        r = data[key, "swap"]
        v, lo, hi = (100*float(r[f]) for f in ("value", "low", "high"))
        control = 100*float(data[key, "random"]["value"])
        ax.hlines(i, control, v, lw=2.5, color="#c3d4d0")
        ax.scatter(control, i, s=57, marker="D", color=RUST, zorder=3, label="random" if i == 0 else None)
        ax.errorbar(v, i, xerr=[[v-lo], [hi-v]], capsize=4, lw=2, color=COLORS[i], marker="o", ms=8)
        ax.text(hi+.65, i, f"{v:.2f}%", va="center", color=COLORS[i], weight="bold", fontsize=11)
    handles = [plt.Line2D([], [], marker=m, color=col, lw=0, ms=8) for m, col in zip(("D","o","o"), (RUST,TEAL,BLUE))]
    ax.legend(handles, (["随机翻号", "静态预报", "实际训练"] if zh else
                        ["Random flips", "Static forecast", "Trained networks"]),
              ncols=3, loc="upper center", bbox_to_anchor=(.50, -.13), handlelength=.9)
    save(fig, "switch", lang)


def cooperation(lang):
    zh = lang == "zh"
    fig, axes = plt.subplots(1, 3, figsize=(10.1, 3.45))
    fig.subplots_adjust(wspace=.48, bottom=.15, top=.76)
    mass = {round(np.exp(-float(r["t"])), 4): float(r["correctMass"]) for r in rows("complements")}
    names = ["甲", "乙"] if zh else ["A", "B"]
    for ax, eps in zip(axes, (None, .3, .001)):
        p = .5 if eps is None else mass[eps]
        cells = np.array([[1-p, p], [p, 1-p]]) / 2
        ax.imshow(cells, interpolation="nearest", cmap="BuGn", vmin=0, vmax=.52)
        ax.set_title(("先验" if zh else "Prior") if eps is None else f"BCE ≤ {eps}", pad=12)
        ax.set_xticks([0, 1], labels=names)
        ax.set_yticks([0, 1], labels=names)
        ax.tick_params(length=0, pad=6)
        ax.xaxis.tick_top()
        ax.spines[:].set_visible(False)
        for (i, j), v in np.ndenumerate(cells):
            text = f"{100*v:.4f}%" if eps == .001 else f"{100*v:.2f}%"
            ax.text(j, i, text, va="center", ha="center", color="white" if v >= .3 else INK, fontsize=11)
        ax.set_xlabel(("互补 " if zh else "Opposite ") + (f"{p:.3%}" if eps == .001 else f"{p:.2%}"), labelpad=10)
    save(fig, "cooperation", lang)


def transfer(lang):
    zh = lang == "zh"
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.1), sharey=True)
    fig.subplots_adjust(wspace=.18)
    titles = (["隐藏能量差的变化", "新头正确率差的变化"] if zh else
              ["Shift in hidden energy gap", "Shift in new-head accuracy gap"])
    for j, (ax, file, metric) in enumerate(zip(axes, ("tasks", "heads"), ("D", "D_probe"))):
        axis(ax, labels(zh), titles[j])
        ax.set_xlim(0, [6.1, 44][j])
        ax.axhline(1.5, color="#aebfbb", lw=1, ls="--")
        ax.set_xlabel("百分点" if zh else "Percentage points", labelpad=7)
        data = {r["method"]: r for r in rows(file) if r["metric"] == metric
                and r["contrast"] == "effect" and float(r["encoding"]) == .7}
        for i, key in enumerate(METHODS):
            lo, mid, hi = [100*float(data[key][k]) for k in ("low", "value", "high")]
            ax.barh(i, mid, height=.45, color=COLORS[i], alpha=.88)
            ax.errorbar(mid, i, xerr=[[mid-lo], [hi-mid]], capsize=4, lw=1.7, color=INK)
            ax.text(hi+[.13,1.0][j], i, "%.2f" % mid, va="center", fontsize=11)
    save(fig, "transfer", lang)


def geometry(lang):
    zh = lang == "zh"
    methods = ("sgd", "scaled", "adam")
    names = ["SGD", "分层 SGD" if zh else "Scaled SGD", "Adam"]
    data = {(r["method"], r["view"], r["contrast"]): float(r["cos"]) for r in rows("geometry")}
    fig, ax = plt.subplots(figsize=(9.6, 4.1))
    axis(ax, names, "隐藏关系变化的方向余弦" if zh else "Cosine of hidden-geometry changes")
    ax.set(xlim=(0, 1.04), xticks=np.arange(0, 1.01, .2))
    items = [("joint", "static_mean", TEAL), ("joint", "negative_prior_mean", MUTED),
             ("residual", "static_mean", BLUE)]
    for j, (field, key, color) in enumerate(items):
        bars = ax.barh(np.arange(3)+.23*(j-1), [data[m, field, key] for m in methods], color=color, height=.201)
        ax.bar_label(bars, fmt="%.3f", color=color, padding=4, fontsize=10)
    ax.legend((["共同正交补", "负先验核基准", "扣除模板后"] if zh else
               ["Joint complement", "Negative prior baseline", "After template removal"]),
              loc="upper center", bbox_to_anchor=(.50, -.14), ncols=3, handlelength=1.3, columnspacing=1.5)
    save(fig, "geometry", lang)


def path(lang):
    zh = lang == "zh"
    fig, (a, b) = plt.subplots(1, 2, sharey=True, figsize=(10, 3.75))
    fig.subplots_adjust(wspace=.18)
    names = ["静态" if zh else "Static", "WW", "RR", "R 加动量" if zh else "R + momentum"]
    axis(a, names, "隐藏层类别能量" if zh else "Class energy")
    axis(b, names, "单模型分类错误率" if zh else "Single-model error")
    y = np.arange(4)
    branches = {r["name"]: float(r["category"])*100 for r in rows("branches")}
    parts = {r["method"]: r for r in rows("breakdown")}
    keys = ("low", "WW", "RR", "momR5")
    mean, disagreement = [np.array([float(parts[k][col])*100 for k in keys]) for col in ("average_error", "variance")]
    a.set(xticks=[0, 10, 20, 30, 40, 50], xlim=(0, 55))
    b.set(xticks=[0, 3, 6, 9, 12], xlim=(0, 14.1))
    for ax in (a, b):
        ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    bars = a.barh(y, [branches[k] for k in ("static5", "WW", "RR", "momR5")], height=.51, color=TEAL)
    a.bar_label(bars, fmt="%.2f", padding=4, fontsize=11)
    b.barh(y, mean, height=.51, color=BLUE, label="均值项" if zh else "Mean term")
    b.barh(y, disagreement, left=mean, height=.51, color=RUST, label="分歧项" if zh else "Disagreement")
    for i, value in enumerate(mean+disagreement):
        b.text(value+.18, i, f"{value:.2f}", va="center", fontsize=11)
    b.legend(ncols=2, loc="upper center", bbox_to_anchor=(.45, -.14), handlelength=1.1, columnspacing=1.3)
    save(fig, "path", lang)


if __name__ == "__main__":
    for language in ("zh", "en"):
        plt.rcParams["font.family"] = "sans-serif" if language == "zh" else "DejaVu Sans"
        for draw in (switch, cooperation, transfer, geometry, path):
            draw(language)
