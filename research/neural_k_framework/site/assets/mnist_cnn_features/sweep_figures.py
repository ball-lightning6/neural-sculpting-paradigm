"""用公开数据重绘跨 CE 曲线和固定笔迹示例，不访问实验目录。"""
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from check_sweep import ROOT, table, NODES, MEASURES

LABELS = ['0.30', '0.10', '0.03', '0.01']
X = np.arange(4)
INK, BLUE, GREEN, RUST, GRAY = '#152e39', '#285699', '#007363', '#b44d23', '#71848a'
NAMES = ['SMC', 'SGD', 'Adam']
CROSS = ['SMC / SGD', 'SMC / Adam']
plt.rcParams.update(
    {
        'font.family': 'sans-serif',
        'font.sans-serif': ['Microsoft YaHei', 'Noto Sans CJK SC', 'SimHei', 'DejaVu Sans'],
        'axes.unicode_minus': False,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'font.size': 11,
        'axes.titlecolor': INK,
        'text.color': INK,
        'axes.edgecolor': '#91a7ac',
    }
)


def seq(rows, key, **selection):
    by = {r['node']: float(r[key]) for r in rows if all(r[k] == v for k, v in selection.items())}
    return np.array([by[n] for n in NODES])


def save(f, name, zh):
    f.savefig(
        ROOT / ('path_' + name + ('_zh.png' if zh else '_en.png')),
        dpi=145,
        bbox_inches='tight',
        pad_inches=0.12,
    )
    plt.close(f)


def panel(ax, caption):
    ax.set_title(caption, loc='left', weight='bold', fontsize=12, pad=9)
    ax.grid(color='#dce6e6', lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xticks(X, labels=LABELS)


def chart(title, sub):
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.5))
    fig.suptitle(title, x=0.075, ha='left', y=0.973, weight='bold', fontsize=16)
    fig.text(0.075, 0.90, sub, fontsize=11, color='#455b66')
    fig.subplots_adjust(left=0.09, right=0.975, top=0.80, bottom=0.12, hspace=0.44, wspace=0.20)
    return fig, axes.flat


def finish(fig, stem, zh, labels, description):
    if labels:
        fig.legend(
            fig.axes[0].lines[: len(labels)],
            labels,
            loc='upper right',
            bbox_to_anchor=(0.98, 0.984),
            ncol=len(labels),
            frameon=False,
        )
    fig.text(0.53, 0.028, description, ha='center', fontsize=10.5, color='#445a67')
    save(fig, stem, zh)


def draw(ax, x, y, i, colors=(BLUE, GREEN, RUST)):
    ax.plot(x, y, marker=['D', 'o', '^'][i], color=colors[i], ms=7.6, mec='white', mew=0.5, lw=2)


def overview(zh):
    f, axes = chart(
        'MNIST CNN  |  泛化随训练损失的变化' if zh else 'MNIST CNN  |  Generalization across loss levels',
        '横轴为各组实际平均训练 CE（对数轴，从高到低）。SMC 每档 24 池，每池 256 个槽；两种优化器各 64 个起点。'
        if zh
        else 'Mean training CE on a reversed log scale. SMC: 24 pools of 256 slots per level. Optimizers: 64 starts each.',
    )
    titles = (
        ['官方测试准确率 (%)', '官方测试交叉熵', '二层特征：最近类中心准确率 (%)', '一层卷积核的相邻权重余弦']
        if zh
        else [
            'Official test accuracy (%)',
            'Official test cross-entropy',
            'Layer 2: nearest-centroid accuracy (%)',
            'Layer 1: adjacent-weight cosine',
        ]
    )
    rows = table('means')
    for ax, k, t in zip(axes, ['acc', 'test_ce', 'layer2', 'neighbor'], titles):
        panel(ax, t)
        ax.set_xscale('log')
        for i, g in enumerate(('smc', 'sgd', 'adam')):
            draw(
                ax,
                seq(rows, 'ce', group=g),
                seq(rows, k, group=g) * (100 if k in ('acc', 'layer2') else 1),
                i,
            )
        ax.set_xlim(0.4, 0.007)
        ax.set_xticks([0.3, 0.1, 0.03, 0.01], labels=LABELS)
        ax.set_xticks([], minor=True)
    finish(
        f,
        'accuracy',
        zh,
        NAMES,
        '前三档 SMC 为软加权快照，末档为硬门。二层测量另用 500 张支持图和 500 张留出图。'
        if zh
        else 'Three soft snapshots, then a hard gate. The layer 2 readout uses 500 support and 500 evaluation images.',
    )


def alignments(zh):
    f, axes = chart(
        '高 loss 时，静态预测偏差更大吗？' if zh else 'Do discrepancies grow at higher loss?',
        '横轴为训练 CE 档位。上排先平均再比较，越高越像。下排先逐对比较，再校正组内相似度，越低越接近。'
        if zh
        else 'Training CE levels. Top: compare means (higher is closer). Bottom: adjust for within-group similarity (lower is closer).',
    )
    pop = table('population')
    pairs = table('core_pairs')
    names = ['遮挡残差', '二层表征残差'] if zh else ['Occlusion residual', 'Layer 2 residual']
    for j, (ax, metric, name) in enumerate(zip(axes, ['occlusion', 'gram'] * 2, names * 2)):
        suffix = ['：群体方向余弦', '：组内校正差距'] if zh else [': cosine of group means', ': adjusted gap']
        panel(ax, name + suffix[j // 2])
        for i, g in enumerate(('sgd', 'adam')):
            y = (
                seq(pop, 'combined', metric=metric, optimizer=g)
                if j < 2
                else seq(pairs, 'delta_' + g, metric=metric)
            )
            draw(ax, X, y, i, [GREEN, RUST])
        if j >= 2:
            ax.plot(X, seq(pairs, 'delta_train', metric=metric), ls='--', color=GRAY)
    for row in f.axes[:2], f.axes[2:]:
        low, high = np.array([ax.get_ylim() for ax in row]).T
        for ax in row:
            ax.set_ylim(min(low), max(high))
    finish(
        f,
        'features',
        zh,
        CROSS,
        '校正差距 = 两组各自组内相似度的平均 − 跨组相似度。下排灰虚线为 SGD 与 Adam 之间的差距。'
        if zh
        else 'Gap = mean within-group similarity minus cross-group similarity. Dashed: SGD vs. Adam.',
    )


def channel_figure(zh):
    f, axes = chart(
        '通道响应与使用方式' if zh else 'Channel responses and interventions',
        '按第一批图上的激活匹配通道，固定对应关系后换图评价。上排是逐对相关，灰线为 SGD 与 Adam。'
        if zh
        else 'Channels matched on one panel and evaluated on another. Gray lines compare SGD and Adam.',
    )
    rows = table('channel_pairs')
    titles = (
        ['二层激活图相关', '二层均值替换后的逐图效应相关', '冻结二层后换线性头：准确率 (%)', '原头，逐个替换二层通道：降幅 (百分点)']
        if zh
        else [
            'Layer 2 activation correlation',
            'Per-image intervention correlation',
            'Layer 2 probe accuracy (%)',
            'Mean replacement: accuracy drop (pp)',
        ]
    )
    for ax, title in zip(axes, titles):
        panel(ax, title)
    for j, metric in enumerate(['response2', 'mean_ablation2']):
        ax = f.axes[j]
        for i, g in enumerate(['SMC_SGD', 'SMC_Adam', 'Adam_SGD']):
            draw(ax, X, seq(rows, g, metric=metric), i, [GREEN, RUST, GRAY])
        ax.legend(CROSS + ['SGD / Adam'], frameon=False, fontsize=9, ncol=3, loc='upper left')
        ax.margins(y=0.4)
    rows = table('probes')
    for j, metric in enumerate(['probe2', 'mean_drop2']):
        ax = f.axes[j + 2]
        for i, g in enumerate(['SMC', 'sgd', 'adam']):
            draw(ax, X, seq(rows, metric, method=g), i)
        ax.margins(y=0.4)
        ax.legend(NAMES, frameon=False, fontsize=9, ncol=3, loc='upper left')
    finish(
        f,
        'channels',
        zh,
        [],
        '横轴为训练 CE 档位。每池固定取 32 个槽，池内按原权重归一。下排的准确率和降幅均在留出面板上计算。'
        if zh
        else 'Training CE levels. The same 32 slots per pool, with normalized weights. Accuracy and drops use the holdout panel.',
    )


def maps(zh):
    colors = LinearSegmentedColormap.from_list('effects', ['#185589', '#fcfaf4', '#b5311b'])
    with np.load(ROOT / 'responses.npz') as z:
        ix = np.flatnonzero(z['labels'] == 8)[0]
        image = z['examples'][0]
        identity = z['ids'][ix]
    f, axes = plt.subplots(3, 5, figsize=(10, 6.6))
    f.subplots_adjust(left=0.12, right=0.98, top=0.805, bottom=0.09, wspace=0.12, hspace=0.14)
    f.suptitle(
        '同一个 8，遮住哪里影响更大？' if zh else 'Where does occlusion matter for this eight?',
        ha='left',
        x=0.06,
        y=0.97,
        weight='bold',
        fontsize=17,
    )
    for a, name in zip(axes[0], ['留出图' if zh else 'Input'] + ['CE ' + l for l in LABELS]):
        a.set_title(name, pad=9)
    with np.load(ROOT / 'sweep_vectors.npz') as z:
        for i, name in enumerate(NAMES):
            axes[i, 0].imshow(image, cmap='gray_r')
            axes[i, 0].text(
                -0.12, 0.5, name, ha='right', va='center', transform=axes[i, 0].transAxes, weight='bold'
            )
            for j, k in enumerate(NODES):
                arr = z[k + '_' + ('SMC' if i == 0 else name.lower()) + '_occlusion'][ix]
                axes[i, j + 1].imshow(
                    arr.reshape(5, 5), cmap=colors, vmin=-0.60, vmax=0.60, interpolation='nearest'
                )
    for ax in axes.flat:
        ax.axis('off')
    f.text(
        0.06,
        0.87,
        f'原留出面板内第一个 8，编号 {identity}。逐位置比较真类与其余类的分差下降。'
        if zh
        else f'First eight on the held-out panel, row {identity}. Drop in the true-class margin at each location.',
    )
    f.text(
        0.54,
        0.029,
        '扣除同类共性和局部墨量后再归一。红为相对较大，蓝为相对较小；四档共用色标。'
        if zh
        else 'After removing class and ink templates. Red: larger; blue: smaller. Shared scale.',
        ha='center',
    )
    save(f, 'handwriting', zh)


def shared_start(zh):
    labels = (
        ['一层卷积核', '一层激活图', '二层激活图', '二层表征残差', '遮挡残差', '二层替换效应', '答案一致率']
        if zh
        else [
            'First-layer filters',
            'Layer 1 activations',
            'Layer 2 activations',
            'Layer 2 residual',
            'Occlusion residual',
            'Layer 2 intervention',
            'Answer agreement',
        ]
    )
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    rows = table('initialization')
    vals = np.stack([seq(rows, 'estimate', metric=k) for k in MEASURES])
    shade = LinearSegmentedColormap.from_list('extra', ['#eef5f5', '#73c1b0', '#005446'])
    ax.imshow(vals, aspect='auto', cmap=shade, vmin=0, vmax=max(0.85, vals.max()))
    ax.set_yticks(range(7), labels=labels)
    ax.set_xticks(X, labels=['CE ' + l for l in LABELS])
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=10)
    ax.spines[:].set_visible(False)
    for i, line in enumerate(vals):
        for j, v in enumerate(line):
            ax.text(
                j,
                i,
                f'{v:.4f}',
                color='white' if v > 0.58 else INK,
                ha='center',
                va='center',
                weight='bold',
            )
        ax.axhline(i + 0.5, color='white', lw=2)
    ax.set_title(
        '共享初值带来的额外相似度：SGD 与 Adam' if zh else 'Extra similarity from shared starts: SGD vs. Adam',
        pad=18,
        loc='left',
        fontsize=14,
    )
    save(fig, 'initialization', zh)


def run():
    for zh in [True, False]:
        overview(zh)
        alignments(zh)
        channel_figure(zh)
        maps(zh)
        shared_start(zh)


if __name__ == '__main__':
    run()
