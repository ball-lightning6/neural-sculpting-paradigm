"""用同一横坐标展示五位接线及复制计数。需要 Matplotlib 和中文字体。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from check import HERE, prior


def plot(lang, n, counts):
    zh = lang == "zh"
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "Noto Sans CJK SC", "DejaVu Sans"]
    ink, muted, teal, red = "#182126", "#526871", "#157c77", "#bb3c30"
    fig = plt.figure(figsize=(9.6, 5.0))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(-1.05, 5.6), ylim=(0, 5.0))
    ax.axis("off")

    def label(x, y, text, color=ink, size=14, align="center", bold=False):
        ax.text(x, y, text, color=color, fontsize=size, ha=align, va="center",
                weight="bold" if bold else "normal")

    label(-.86, 4.62, "输入位置" if zh else "Input bit", align="left", bold=True)
    windows = ("左窗口", "中窗口", "右窗口") if zh else ("Left window", "Middle window", "Right window")
    for start, title in enumerate(windows):
        y = 4.09 - .40 * start
        label(-.86, y, title, muted, 12, "left")
        for i in range(1, 6):
            active = start < i <= start+3
            color = red if i == 3 else teal
            ax.add_patch(Rectangle((i-.47, y-.135), .94, .27, lw=0,
                                   color=color if active else "#eff3f4"))
    ax.plot([-.86,5.46],[2.92,2.92],color="#cdd8da",lw=1)
    label(-.86, 2.58, "复制或取反" if zh else "Copy or invert", align="left", bold=True)
    label(-.86, 2.22, f"共 {n:,} 张平衡表" if zh else f"{n:,} balanced", muted, 11, "left")
    if not zh:
        label(-.86,1.94,"truth tables",muted,11,"left")
    for i, value in enumerate(counts, 1):
        color = red if i==3 else teal
        height = value*2.04/max(counts)
        label(i,4.62,str(i),color,16,bold=True)
        ax.bar(i,height,width=.63,bottom=.34,color=color)
        label(i,height+.55,f"{value:,}",color,16,bold=True)
    ax.plot([.51,5.49],[.34,.34],color="#aeb9be",lw=1)
    fig.savefig(HERE/f"windows_{lang}.png",dpi=160,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    _, n, pairs, _ = prior()
    for lang in ("zh", "en"):
        plot(lang,n,[sum(pair) for pair in pairs])
