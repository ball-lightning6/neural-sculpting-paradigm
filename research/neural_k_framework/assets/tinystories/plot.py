"""从附件 CSV 重绘四张图。依赖 Pillow 和微软雅黑或 Noto Sans CJK。"""
import csv
from functools import lru_cache
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
MARKS = ("4.60", "4.20", "4.00", "3.80", "3.60", "3.45", "3.40", "3.35")
ADAM = ("20261224", "20261225", "20261226")
INK, SUB, GRID = "#152E33", "#4A6469", "#DFE6E6"
GREEN, BLUE, RED = "#00796B", "#2460AF", "#BD4B36"
COLORS = (GREEN, BLUE, RED)
X = [128 + 126 * i for i in range(8)]
WIDTH, SCALE = 1080, 2


def read(name):
    with (HERE / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@lru_cache(None)
def font(size, bold):
    names = ("msyhbd.ttc", "NotoSansCJK-Bold.ttc") if bold else ("msyh.ttc", "NotoSansCJK-Regular.ttc")
    for name in names:
        try:
            return ImageFont.truetype(name, size * SCALE)
        except OSError:
            pass
    raise OSError("Microsoft YaHei / Noto Sans CJK")


class Figure:
    def __init__(self, height, zh):
        self.size = WIDTH, height
        self.zh = zh
        self.im = Image.new("RGB", (WIDTH * SCALE, height * SCALE), "white")
        self.d = ImageDraw.Draw(self.im, "RGBA")

    def label(self, x, y, text, size=32, color=INK, bold=False, align="l", width=None):
        if isinstance(text, tuple):
            text = text[0 if self.zh else 1]
        while width and self.d.textlength(text, font=font(size, bold)) > width * SCALE:
            size -= 1
        self.d.text((x * SCALE, y * SCALE), text, fill=color, font=font(size, bold), anchor=align + "m")

    def line(self, coords, color=GRID, width=2):
        self.d.line([(x * SCALE, y * SCALE) for x, y in coords], fill=color, width=width * SCALE)

    def marker(self, x, y, i, radius, outline=2):
        r = radius * SCALE
        x, y = x * SCALE, y * SCALE
        box = (x-r, y-r, x+r, y+r)
        if i == 1:
            self.d.rectangle(box, BLUE, "white", outline * SCALE)
        elif i == 2:
            self.d.polygon([(x-r, y), (x, y-r), (x+r, y), (x, y+r)], RED, "white", outline * SCALE)
        else:
            self.d.ellipse(box, GREEN, "white", outline * SCALE)

    def axes(self, top, bottom, lo, hi, ticks):
        def y(v):
            return bottom - (v - lo) / (hi - lo) * (bottom - top)
        for tick in ticks:
            self.line([(104, y(tick)), (1030, y(tick))])
            self.label(84, y(tick), f"{tick:.1f}", 32, SUB, align="r")
        for px, mark in zip(X, MARKS):
            self.label(px, bottom + 43, mark, 31, SUB, align="m")
        return y

    def series(self, values, y, overlap=False):
        # 三条测试 CE 几乎重合；用不同宽度、间断线和嵌套标记保留各自的实测位置。
        order = (1, 2, 0) if len(values) == 3 else (1, 0)
        points = [list(zip(X, map(y, row))) for row in values]
        for i in order:
            width = (5, 12, 9)[i] if overlap else 6
            if i != 2:
                self.line(points[i], COLORS[i], width)
            else:
                for (x1, y1), (x2, y2) in zip(points[i], points[i][1:]):
                    for j in range(0, 12, 3):
                        self.line([(x1 + (x2-x1)*k/12, y1 + (y2-y1)*k/12) for k in (j, j+2)], RED, width)
        for i in order:
            for x, py in points[i]:
                self.marker(x, py, i, (9, 18, 17)[i] if overlap else (13, 12, 17)[i])

    def save(self, name):
        lang = "zh" if self.zh else "en"
        final = self.im.resize(self.size, Image.Resampling.LANCZOS)
        final.quantize(colors=256, dither=Image.Dither.NONE).save(HERE / f"{name}_{lang}.png", optimize=True)


def performance(zh):
    rows = {(r["mark"], r["model"]): r for r in read("performance.csv")}
    values = {}
    for field in ("test", "gain", "top1"):
        series = []
        for models in (("smc",), ("sgd",), ADAM):
            assert all(rows[m, k]["matched"] != "False" for m in MARKS for k in models)
            series.append([mean(float(rows[m, k][field]) for k in models) for m in MARKS])
        values[field] = series

    f = Figure(1760, zh)
    f.label(46, 64, ("训练损失相近时的测试表现", "Test results at matched training loss"), 54, bold=True, width=992)
    f.label(48, 137, ("TinyStories  /  512 篇测试故事，8 档均在配对容差内",
                      "TinyStories  /  512 test stories, 8 matched levels"), 34, SUB)
    for i, (x, label) in enumerate(zip((68, 390, 592), (
            ("SMC 预抽粒子", "SMC draw"), "SGD", ("AdamW 三种子均值", "AdamW (3-seed mean)")))):
        f.marker(x, 218, i, (15, 14, 19)[i])
        f.label(x+33, 218, label, 35, COLORS[i], True, width=409 if i == 2 else None)
    f.line([(46, 274), (1034, 274)])
    f.label(48, 334, ("测试 CE", "Test CE"), 42, bold=True)
    f.label(1032, 336, "nat / token", 31, SUB, align="r")
    y = f.axes(397, 716, 3.32, 4.72, [3.4, 3.7, 4.0, 4.3, 4.6])
    f.series(values["test"], y, overlap=True)
    f.label(48, 857, ("换错前文后，续段 CE 的增加量", "CE increase with a swapped prefix"), 42, bold=True)
    f.label(48, 919, ("替换开头 64 个词元，对原文第 65 至 96 个词元计分。",
                      "Swap tokens 1 to 64; score the original tokens 65 to 96."), 33, SUB, width=980)
    y = f.axes(983, 1270, .05, .53, [.1, .2, .3, .4, .5])
    f.series(values["gain"], y)
    f.label(540, 1388, ("训练 CE 档位（按档等距，向右损失更低）",
                        "Training CE levels (equally spaced, lower to the right)"), 33, SUB, align="m", width=982)
    f.line([(46, 1450), (1034, 1450)])
    f.label(48, 1498, ("3.35 档", "At 3.35"), 37, bold=True)
    for j, (field, label) in enumerate(zip(("test", "gain", "top1"),
                                           (("测试 CE", "Test CE"), ("错配代价", "CE increase"), "Top-1"))):
        f.label(48, 1562 + j*66, label, 34, SUB)
    for i, (x, name) in enumerate(zip((416, 664, 913), ("SMC", "SGD", "AdamW"))):
        f.label(x, 1498, name, 35, COLORS[i], True, "m")
        for j, (field, fmt) in enumerate(zip(("test", "gain", "top1"), (".5f", ".3f", ".2%"))):
            f.label(x, 1562 + j*66, format(values[field][i][-1], fmt), 36, align="m")
    f.save("performance")


def tokens(zh):
    ranks = [r for r in read("token_ranks.csv") if r["code"] == "335"]
    bands = {(r["code"], r["against"]): r for r in read("token_bands.csv")}
    path = [bands[str(round(100*float(m))), "sgd"] for m in MARKS]
    f = Figure(1620, zh)
    f.label(46, 62, ("同一词元的向量长度排名", "Token vector length ranks"), 54, bold=True)
    f.label(48, 137, ("3.35 档  /  每点一个词元，排名越高，向量越长。",
                      "At 3.35  /  One dot per token. Higher rank means longer."), 33, SUB, width=985)
    f.label(48, 192, ("横轴为 SMC 百分位，纵轴为对照模型百分位。",
                      "Percentile ranks: SMC on x, comparison model on y."), 33, SUB, width=985)
    for left, name, k, color in ((100, "SGD", "sgd", BLUE), (626, "AdamW", ADAM[0], RED)):
        rho = float(bands["335", k]["rho"])
        f.label(left+192, 283, f"{name}   ρ = {rho:.3f}", 37, color, True, "m")
        for pct in (0, 25, 50, 75, 100):
            p = 384 * pct / 100
            f.line([(left, 716-p), (left+384, 716-p)])
            if pct % 50 == 0:
                f.label(left-18, 716-p, str(pct), 30, SUB, align="r")
                f.label(left+p, 760, str(pct), 30, SUB, align="m")
        f.line([(left, 716), (left+384, 332)], "#A3B9B8", 3)
        for r in ranks:
            x = left + 384 * float(r["smc"]) / len(ranks)
            y = 716 - 384 * float(r[k]) / len(ranks)
            f.d.ellipse([(SCALE*(x-4), SCALE*(y-4)), (SCALE*(x+4), SCALE*(y+4))], color+"85")
    f.label(540, 836, ("1,205 个训练中出现的普通词元  /  对照种子 20261224",
                       "1,205 observed non-special tokens  /  Seed 20261224"), 32, SUB, align="m", width=990)
    f.line([(46, 894), (1034, 894)])
    f.label(48, 959, ("SMC 与 SGD 的长度排名相关", "SMC and SGD rank correlation"), 42, bold=True)
    for i, (x, label) in enumerate(zip((68, 490), (("全部词元", "All tokens"), ("相近词频组内", "Within frequency bands")))):
        f.marker(x, 1038, i, 14)
        f.label(x+30, 1038, label, 35, COLORS[i], True)
    y = f.axes(1112, 1375, .16, 1.03, [.2, .4, .6, .8, 1.0])
    f.series([[float(r[k]) for r in path] for k in ("rho", "within_freq")], y)
    f.label(540, 1490, ("训练 CE 档位（按档等距）", "Training CE levels (equally spaced)"), 33, SUB, align="m")
    f.label(540, 1562, ("按训练词频分 30 组，同频不拆分。只比较长度，不比较方向。",
                       "30 frequency bands, ties kept together. Length, not direction."), 31, SUB, align="m", width=997)
    f.save("tokens")


if __name__ == "__main__":
    for zh in (True, False):
        performance(zh)
        tokens(zh)
