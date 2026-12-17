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


if __name__ == "__main__":
    for language in ("zh","en"):
        plt.rcParams["font.family"] = "sans-serif" if language == "zh" else "DejaVu Sans"
        plateau(language)
        graph(language)
        mnist(language)
