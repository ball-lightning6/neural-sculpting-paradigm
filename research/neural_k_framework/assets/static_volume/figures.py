"""从随页公开的 CSV 重绘中英文图。需要 NumPy、Matplotlib 和中文字体。"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parent
INK, MUTED, LINE = "#162e37", "#51626b", "#dce5e4"
TEAL, RUST, BLUE = "#006c60", "#b34622", "#305690"
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Microsoft YaHei", "Noto Sans CJK SC", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False, "font.size": 12, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": "#9aafac", "axes.titleweight": "bold",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "legend.fontsize": 11,
})


def columns(name, *keys):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return np.array([[float(r[k]) for k in keys] for r in csv.DictReader(f)]).T


def panels():
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    fig.subplots_adjust(left=.072, right=.97, bottom=.18, top=.84, wspace=.24)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=LINE, linewidth=.8)
        ax.tick_params(length=0, pad=7, labelsize=11)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    return fig, axes


def save(fig, stem, lang):
    fig.savefig(ROOT / (stem+"_"+lang+".png"), facecolor="white", dpi=178, bbox_inches="tight", pad_inches=.18)
    plt.close(fig)


def plateau(lang):
    zh = lang == "zh"
    q, k, fixed, selection = columns("window", "q", "k", "fixed", "selection")
    fig, (a, b) = panels()
    for ax in (a, b):
        ax.set(xlim=(4, 23.25), xticks=[4, 8, 12, 16, 20, 23])
        ax.axvline(1/.07, color=MUTED, lw=1.4, ls=":")
        ax.set_xlabel("等幅参考裕量 q" if zh else "Reference margin q", labelpad=7)
    a.set_title("收缩系数何时上升？" if zh else "When does the slope rise?", pad=14, loc="left")
    a.set_ylim(12.8, 24.6)
    a.plot(q, k, color=TEAL, lw=3)
    a.axhline(1/.07, color=RUST, lw=1.6, ls="--")
    a.text(5,15.4, "平台近似 1/s" if zh else "Plateau near 1/s", color=RUST)
    a.text(13.8,22.3, "平衡点触及上限" if zh else "Cap reached", ha="right", fontsize=11, color=MUTED)
    b.set_title("重新选择的补偿减弱" if zh else "Reselection loses its effect", pad=14, loc="left")
    b.set_ylim(-.12, 3.75)
    b.plot(q, fixed, lw=2.5, color=BLUE, label="固定表征变陡项" if zh else "Fixed-feature term")
    b.plot(q, selection, lw=2.5, color=RUST, ls="--", label="重选补偿项" if zh else "Reselection term")
    b.legend(loc="upper right")
    save(fig,"window",lang)


def graph(lang):
    zh = lang == "zh"
    x, y = columns("interventions", "local", "actual")
    fig, (a, b) = panels()
    names = (["复制首位", "复制次位", "单例外", "常数", "异或"] if zh else
             ["Copy first", "Copy second", "Exception", "Constant", "XOR"])
    with (ROOT/"interventions.csv").open(encoding="utf-8",newline="") as f:
        ratios = {r["task"]:100*(float(r["ratio"])-1) for r in csv.DictReader(f)
                  if r["graph"]=="fork" and r["act"]=="tanh" and r["knob"]=="A"}
    a.grid(False)
    a.set_title("放大同一支路，任务改变结果" if zh else "Same branch, different tasks", pad=14, loc="left")
    for i, task in enumerate(["first","second","exception","constant","xor"]):
        v = ratios[task]
        color = TEAL if v>0 else RUST
        a.barh(4-i,v,height=.52,color=color)
        a.text(v+(.8 if v>0 else -.8),4-i,f"{v:+.1f}%",color=color,va="center",
               ha="left" if v>0 else "right",fontsize=11)
    a.set(xlim=(-31,26),yticks=range(4,-1,-1),yticklabels=names)
    a.spines["left"].set_visible(False)
    a.axvline(0,color=MUTED,lw=1)
    a.set_xlabel("达标体积变化（%）" if zh else "Change in passing mass (%)",labelpad=7)
    b.set_title("四张计算图的 80 项干预" if zh else "80 tests on four graphs",pad=14,loc="left")
    limits=(min(x.min(),y.min())-.04,max(x.max(),y.max())+.04)
    b.set(xlim=limits,ylim=limits)
    b.plot(limits,limits,ls="--",lw=1.3,color=MUTED)
    b.axhline(0,color=LINE,lw=.8)
    b.scatter(x,y,s=25,c=np.where(x*y>0,TEAL,RUST),alpha=.78,lw=.5,edgecolors="white")
    b.set_xlabel("一阶预报  Δ ln V" if zh else "First-order forecast  Δ ln V",labelpad=7)
    b.set_ylabel("实测  Δ ln V" if zh else "Observed  Δ ln V",labelpad=4)
    fig.subplots_adjust(wspace=.36)
    save(fig,"graphs",lang)


def mnist(lang):
    zh = lang=="zh"
    i,j,pred,obs=columns("digit_pairs","i","j","static","sgd")
    palette = LinearSegmentedColormap.from_list("change",[BLUE,"#f9f9f6",RUST])
    fig,axes=plt.subplots(1,2,figsize=(9.8,4.45))
    fig.subplots_adjust(left=.045,right=.87,bottom=.09,top=.86,wspace=.13)
    titles=["静态预报", "SGD 实测 · 64 次平均"] if zh else ["Static prediction", "SGD · mean of 64 runs"]
    for ax,data,title in zip(axes,(pred,obs),titles):
        matrix=np.zeros((10,10))
        matrix[i.astype(int),j.astype(int)]=data
        im=ax.imshow(matrix,cmap=palette,vmin=-.24,vmax=.24,interpolation="nearest")
        ax.set(xticks=range(10),yticks=range(10))
        ax.tick_params(length=0,pad=7)
        ax.spines[:].set_visible(False)
        ax.set_title(title,pad=13,loc="left")
    cax=fig.add_axes([.9,.09,.019,.77])
    fig.colorbar(im,cax=cax,ticks=[-.24,-.12,0,.12,.24])
    cax.tick_params(length=0,pad=5,labelsize=10)
    save(fig,"mnist",lang)


def records(name):
    with (ROOT / (name + ".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sharing(lang):
    zh = lang == "zh"
    fig, (a, b) = panels()
    fig.subplots_adjust(wspace=.34)
    data = records("groups")
    for key, title, color, symbol in (("xor", "XOR", TEAL, "o"),
                                      ("bit", "复制一位" if zh else "Copy one bit", RUST, "s")):
        r = [row for row in data if row["task"] == key]
        t, frac, prices = [np.array([float(p[k]) for p in r]) for k in ("tau", "active", "K")]
        for ax, y in ((a, 100*frac), (b, prices/prices[0])):
            ax.plot(t, y, lw=2.4, marker=symbol, ms=6.5, color=color, label=title)
    a.set_title("有多少组一起出力？" if zh else "Strong groups (%)", loc="left", pad=14)
    b.set_title("收缩系数相对起点的倍数" if zh else "Slope relative to start", loc="left", pad=14)
    a.set(ylim=(-4, 105), yticks=[0, 25, 50, 75, 100], yticklabels=[f"{v}%" for v in range(0, 101, 25)])
    b.set(ylim=(.96, 1.57), yticks=[1, 1.15, 1.3, 1.45])
    for ax in (a, b):
        ax.set(xlim=(.06, .52), xticks=[.08, .16, .24, .36, .50])
        ax.set_xlabel(("归一化精度 " if zh else "Scaled depth ") + r"$t/\sqrt{M}$", labelpad=7)
        ax.legend(loc="upper left")
    save(fig, "sharing", lang)


def cnn(lang):
    zh = lang == "zh"
    fig, (a, b) = panels()
    fig.subplots_adjust(wspace=.31)
    a.set_title("局部收缩系数" if zh else "Local contraction slope", loc="left", pad=14)
    b.set_title("两端系数的涨幅" if zh else "Increase across the window", loc="left", pad=14)
    a.set_xlabel("平均 BCE 门槛" if zh else "Mean BCE threshold", labelpad=7)
    a.set(xlim=(-.25, 8.25), xticks=[0, 2, 4, 6, 8], xticklabels=[".010", ".0056", ".0032", ".0018", ".001"],
          ylim=(60, 94), yticks=[60, 68, 76, 84, 92])
    b.set(ylim=(0, 63), yticks=[0, 15, 30, 45, 60], yticklabels=[f"{x}%" for x in range(0, 61, 15)])
    for i, (key, title, color, symbol) in enumerate([
            ("adjacent", "相邻" if zh else "Adjacent", TEAL, "o"),
            ("count", "计数" if zh else "Count", RUST, "s")]):
        series = [p for p in records("cnn_steps") if p["task"] == key]
        a.plot([int(r["slot"]) for r in series], [float(r["k"]) for r in series],
               marker=symbol, color=color, lw=2.4, label=title)
        row = next(v for v in records("cnn") if v["tag"] == "combined" and v["task"] == key)
        y = [100*(float(row[k])-1) for k in ("frozen_ratio", "prior_ratio", "ratio")]
        bars = b.bar(np.arange(3)+(i-.5)*.41, y, color=color, width=.37)
        b.bar_label(bars, fmt="%.1f", padding=4, fontsize=10, color=color)
    b.set_xticks(range(3), ["冻结预报", "重配预报", "实测"] if zh else ["Fixed", "Adaptive", "Measured"])
    a.legend(ncols=2, loc="upper left", handlelength=1.4, columnspacing=1.2)
    save(fig, "cnn", lang)


def coordination(lang):
    zh = lang == "zh"
    fig, (a, b) = panels()
    fig.subplots_adjust(wspace=.65)
    curves = records("adoption")
    names = (["独立（回看）", "一路内", "两路内", "跨路互补"] if zh else
             ["Free (post hoc)", "One bank", "Both banks", "Across banks"])
    colors = (MUTED, BLUE, RUST, TEAL)
    a.axhline(50, color=MUTED, ls="--", lw=1)
    b.axvline(0, color=MUTED, ls="--", lw=1)
    for i, row in enumerate(records("coordination")):
        data = [r for r in curves if r["ties"] == row["ties"]]
        t = [float(r["t"]) for r in data]
        use = [100 * float(r["share"]) for r in data]
        a.plot(t, use, marker="o", ms=3.4, color=colors[i], lw=2)
        pred = float(row["forecast"])
        lo, hi = float(row["t_low"]), float(row["t_high"])
        b.plot([lo-pred, hi-pred], [i, i], color=colors[i], lw=6, solid_capstyle="butt")
        b.scatter(float(row["estimate"])-pred, i, s=43, color=colors[i], edgecolors="white", zorder=4)
    a.set_title("强修正占比（%）" if zh else "Strong correction (%)", loc="left", pad=16)
    a.set(xlim=(1., 33.), ylim=(-3., 103.), yticks=[0, 25, 50, 75, 100], xticks=[2, 7, 12, 17, 22, 27, 32])
    a.set_xlabel("精度要求 t" if zh else "Precision t", labelpad=9)
    b.set_title("过半区间相对预报的位置" if zh else "Crossing minus forecast", loc="left", pad=16)
    b.set_yticks(range(4), labels=names)
    for tick, color in zip(b.get_yticklabels(), colors):
        tick.set_color(color)
    b.set(ylim=(3.55, -.55), xlim=(-.55, 1.08), xticks=[-.5, 0, .5, 1])
    b.set_xlabel("区间：实测两档    点：插值" if zh else "Bar: measured bracket    Dot: interpolation", labelpad=9, fontsize=10.8)
    save(fig, "coordination", lang)


def norms(lang):
    zh = lang == "zh"
    fig, (a, b) = panels()
    fig.set_size_inches(11, 4.55)
    fig.subplots_adjust(wspace=.35)
    sphere = [r for r in records("norm_spheres") if r["scheme"] == "free"]
    a.set_title("相对复制一位，多付多少？" if zh else "Extra cost over copying one bit", loc="left", pad=14)
    for key, color, marker, label in (("parity4", RUST, "o", "四位奇偶" if zh else "Parity4"),
                                      ("parity2", TEAL, "s", "两位异或" if zh else "XOR2")):
        gap = [float(r[key]) - float(r["copy"]) for r in sphere]
        a.plot([float(r["radius"]) for r in sphere], gap, lw=2.5, color=color,
               marker=marker, ms=6, label=label)
    a.set(xticks=[48, 56, 72, 96], ylim=(0, 110))
    a.set_xlabel("固定的标准化半径" if zh else "Fixed standardized radius", labelpad=7)
    a.set_ylabel("额外成本（bit）" if zh else "Extra cost (bits)")
    a.legend(loc="upper right")

    data = [r for r in records("norm_holdout") if float(r["eps"]) == .01]
    b.set_title("22 类留出规则，BCE = 0.01" if zh else "22 held-out classes at BCE = 0.01", loc="left", pad=14)
    b.plot([14, 52], [14, 52], color=MUTED, ls="--", lw=1.4, zorder=1)
    for key, color, marker, label in (("unit", BLUE, "o", "σ = 1"), ("prior", RUST, "^", "σ = 1.75")):
        b.scatter([float(r["SGD"]) for r in data], [float(r[key]) for r in data],
                  s=40, color=color, marker=marker, edgecolors="white", linewidth=.5, label=label)
    b.set(xlim=(14, 52), ylim=(14, 52), xticks=[20, 30, 40, 50])
    b.set_xlabel("SGD 首次达标的 RMS 半径" if zh else "RMS radius at first SGD crossing", labelpad=7)
    b.set_ylabel("静态预测" if zh else "Static prediction")
    b.legend(loc="upper left")
    save(fig, "norms", lang)


def gates(lang):
    zh = lang == "zh"
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), width_ratios=(.85, 1.15))
    fig.subplots_adjust(left=.03, right=.98, top=.82, bottom=.14, wspace=.48)
    a.set_title("三门树：哪几位能先合并？" if zh else "Which bits meet first?", loc="left", pad=14)
    a.set(xlim=(-.2, 2.25), ylim=(-.55, 3.55))
    a.axis("off")
    for i in range(4):
        y = 3-i
        mid = 2.5 if i < 2 else .5
        a.plot([.15, 1], [y, mid], lw=2, color=MUTED)
        a.text(0, y, f"$x_{i+1}$", ha="center", va="center", fontsize=16)
    for y, letter in [(2.5, "A"), (.5, "B")]:
        a.plot([1, 2], [y, 1.5], color=MUTED, lw=2)
        a.scatter(1, y, s=1050, color=TEAL, zorder=3)
        a.text(1, y, letter, color="white", ha="center", va="center", weight="bold", zorder=4)
    a.scatter(2, 1.5, s=1050, color=TEAL, zorder=3)
    a.text(2, 1.5, "C", color="white", ha="center", va="center", weight="bold", zorder=4)

    data = {r["label"]: r for r in records("gate_rules")}
    b.set_title("新增成本相对各自的 AND(1, 2)" if zh else "Extra cost relative to AND(1, 2)", loc="left", pad=14)
    b.set(yticks=[2, 1, 0], yticklabels=["AND(1, 2)", "AND(1, 3)", "四位 AND" if zh else "4-bit AND"],
          ylim=(-.55, 2.55), xlim=(0, 2.17), xticks=[0, .5, 1, 1.5, 2])
    b.tick_params(length=0, pad=7, labelsize=11)
    b.set_axisbelow(True)
    b.grid(axis="x", color=LINE)
    for field, color, dy, label in [("norm", TEAL, .17, "三门树" if zh else "Gate tree"),
                                    ("retest", BLUE, -.17, "tanh MLP")]:
        costs = np.array([float(data[tag][field]) for tag in ("AND12", "AND13", "AND4")])
        bars = b.barh(np.arange(2, -1, -1)+dy, costs/costs[0], .27, color=color, label=label)
        b.bar_label(bars, fmt="%.2f", padding=5, fontsize=10)
    b.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2)
    save(fig, "gates", lang)


def duel(lang):
    zh = lang == "zh"
    fig, (a, b) = panels()
    fig.subplots_adjust(wspace=.43, bottom=.27)
    data = {r["tag"]: r for r in records("duels") if float(r["cut"]) == .001}
    names = (["奇偶 / 异或", "异或 / 多数", "异或 / 选择器"] if zh else
             ["Parity\nvs XOR", "XOR\nvs majority", "XOR\nvs selector"])
    a.set_title("冲突行上选择左侧的比例" if zh else "Follow left on conflicts", loc="left", pad=14)
    b.set_title("全表成本差：左减右（bit）" if zh else "Full cost: left minus right (bits)", loc="left", pad=14)
    for ax in (a, b):
        ax.set(xticks=range(3), xticklabels=names, xlim=(-.45, 2.45))
        ax.tick_params(axis="x", labelsize=10)
    a.set(ylim=(-7, 107), yticks=[0, 25, 50, 75, 100], yticklabels=[f"{v}%" for v in range(0, 101, 25)])
    b.set(ylim=(-720, 695), yticks=[-600, -300, 0, 300, 600])
    b.axhline(0, color=MUTED, lw=1.2)
    a.axhline(50, color=MUTED, lw=1.1, ls=":")
    for i, task in enumerate(("par", "maj", "mux")):
        for ax, field in ((a, "adam"), (b, "full_c")):
            tags = ["11", "21", "12"] if ax is a else ["11", "21"]
            y = [100*float(data[task+"_"+d][field]) if ax is a else
                 float(data[task+"_"+d][field])-float(data[task+"_"+d]["full_s"]) for d in tags]
            ax.vlines(i, min(y), max(y), lw=3, color="#c3d4d0")
            for d, value, color, mark in zip(tags, y, (BLUE, TEAL, RUST), ("s", "o", "D")):
                ax.scatter(i, value, s=69, color=color, marker=mark, zorder=3,
                           label=d if i == 0 else None)
    handles, _ = a.get_legend_handles_labels()
    fig.legend(handles, (["各一层", "左侧加深", "右侧加深（仅左图）"] if zh else
                         ["One each", "Deeper left", "Deeper right (left panel only)"]),
               loc="lower center", bbox_to_anchor=(.52, -.015), ncols=3)
    save(fig, "duel", lang)


if __name__ == "__main__":
    for language in ("zh","en"):
        plt.rcParams["font.family"] = "sans-serif" if language == "zh" else "DejaVu Sans"
        plateau(language)
        sharing(language)
        cnn(language)
        graph(language)
        coordination(language)
        norms(language)
        gates(language)
        duel(language)
        mnist(language)
