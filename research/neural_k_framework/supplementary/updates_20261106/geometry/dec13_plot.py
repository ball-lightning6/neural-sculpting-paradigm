"""从 recheck_dec13.py --figures 生成两张共用插图。"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata, spearmanr

OUT = Path(__file__).resolve().parent


def panels():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), layout="constrained")
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(color="#dce5e7", linewidth=.8)
        ax.tick_params(length=0, pad=6, colors="#425466", labelsize=11)
        for edge in ax.spines.values():
            edge.set_visible(False)
    return fig, axes


def draw(order, width):
    early, late = order
    fig, axes = panels()
    for ax, x, y, label in [(axes[0], early, late, "A"), (axes[1], rankdata(early), rankdata(late), "B")]:
        m = max(np.max(x), np.max(y))
        ax.plot([0, m], [0, m], color="#c25732", ls="--", lw=1.5)
        ax.scatter(x, y, color="#006d77", alpha=.43, s=9, lw=0)
        ax.set_xlim(-m*.02, m*1.05)
        ax.set_ylim(-m*.02, m*1.05)
        a, b = r"$\kappa(0.04 \to 0.01)$", r"$\kappa(0.01 \to 0.004)$"
        if label == "B":
            a, b = f"rank({a})", f"rank({b})"
        ax.set_xlabel(a, fontsize=13)
        ax.set_ylabel(b, fontsize=13)
        ax.text(.04, .93, label, transform=ax.transAxes, fontsize=14, weight="bold")
    axes[0].text(.04, .83, "N = 1,992", transform=axes[0].transAxes, fontsize=13)
    axes[1].text(.04, .83, f"Spearman = {spearmanr(early,late).statistic:.4f}",
                 transform=axes[1].transAxes, fontsize=13)
    fig.savefig(OUT / "dec13_order.png", dpi=150)
    plt.close(fig)

    eps, raw, aligned = width
    fig, axes = panels()
    for ax, tab, tag in zip(axes, (raw, aligned), ("A", "B")):
        for w, c, marker, v in zip((64,128,256,512), ("#304985","#218ca4","#018255","#c04a20"),
                                   ("o","s","^","D"), tab):
            ax.plot(eps, v, marker=marker, ms=4.8, label=f"W = {w}", lw=2.1, color=c)
            if tag == "A" or w in (64,512):
                ax.text(.293, v[-1] + (-1 if tag == "B" and w == 64 else .45), f"{v[-1]:.2f}",
                        fontsize=12, va="center", color=c)
        ax.set_xlim(.608,.246)
        ax.set_ylim(0,52)
        ax.set_xticks(eps)
        ax.set_xlabel("BCE" if tag == "A" else "BCE (W = 64)", fontsize=13)
        ax.set_ylabel(r"median  $\log_{10}(V_s / V_f)$", fontsize=12)
        ax.text(.04, .93, tag, transform=ax.transAxes, fontsize=14, weight="bold")
        ax.legend(loc="upper left", bbox_to_anchor=(.02,.90), frameon=False)
    fig.savefig(OUT / "dec13_width.png", dpi=150)
    plt.close(fig)
