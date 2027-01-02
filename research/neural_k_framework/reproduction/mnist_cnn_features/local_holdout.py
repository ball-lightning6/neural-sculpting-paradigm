"""对新图片先冻结静态预报，再解封已归档的 SGD 与 Adam 做对照。"""
import argparse
from pathlib import Path
import io
import zipfile
import csv
import json

import numpy as np
import torch

import verify_zip
from dataset import RAW
from prepare import read

import analyze as a
from analyze import study_maps
from deliver import store, objfile, sha

HERE = Path(__file__).resolve().parent
SEED = 2027010205
BOOT = 1500
MAJOR = ('gram', 'residual3', 'occlusion', 'occlusion_raw')


def fresh(test=False):
    with np.load(HERE / 'mnist.npz', allow_pickle=False) as z:
        frozen = dict(mean=float(z['mean']), std=float(z['std']), train_ids=z['ids'].tolist())
        tx = z['tx']
    x = read(RAW, 'train-images-idx3-ubyte')
    y = read(RAW, 'train-labels-idx1-ubyte')
    if test:
        # QA 只回放已用过的测试面板，不用真正的留出图计算任何网络的响应。
        with np.load(HERE / 'mnist.npz', allow_pickle=False) as z:
            return z['tx'][z['panel']], z['ty'][z['panel']], z['panel'], frozen
    used = {img.tobytes() for img in tx}
    used.update(img.tobytes() for img in x[frozen['train_ids']])
    rng = np.random.default_rng(SEED)
    groups = []
    for k in range(10):
        ids = []
        for j in rng.permutation(np.flatnonzero(y == k)):
            if x[j].tobytes() not in used:
                ids.append(j)
                used.add(x[j].tobytes())
            if len(ids) == 100:
                break
        groups.append(ids)
    ids = np.array(groups).reshape(10, 2, 50).transpose(1, 0, 2).ravel()
    assert not set(ids).intersection(frozen['train_ids'])
    return x[ids], y[ids], ids, frozen


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-14)


def center(x):
    return x - x.mean(-1, keepdims=True)


def save_csv(file, rows):
    with file.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


class Panel:
    def __init__(self, test):
        x, y, self.ids, meta = fresh(test)
        assert np.array_equal(y, np.tile(np.arange(10).repeat(50), 2))
        self.meta = meta
        self.raw = x
        self.labels = y
        self.pixels = a.normalize(x, meta)
        self.windows = a.first_windows(self.pixels)
        self.maps = np.arange(500, 1000).reshape(10, 50)[:, :20].ravel()
        self.templates = np.stack(
            [a.gram(t[None])[0].numpy() for t in (self.pixels, torch.eye(10).repeat_interleave(50, 0))]
        )
        self.ink = None
        self.signature = a.sha(self.raw.tobytes() + self.labels.tobytes() + self.ids.tobytes())

    @torch.no_grad()
    def observe(self, t, seed):
        t = t.float()
        assert t.shape[1:] == (2410,) and bool(torch.isfinite(t).all())
        shuffled = t.clone()
        w = shuffled[:, :100].reshape(-1, 4, 25)
        ix = np.random.default_rng(seed).random(w.shape).argsort(-1)
        w.copy_(w.gather(2, torch.from_numpy(ix)))
        assert torch.equal(w.sort().values, t[:, :100].reshape(-1, 4, 25).sort().values)
        raw = []
        for r, s in zip(t.split(8), shuffled.split(8)):
            h1, h2, z = a.forward(r, self.windows)
            _, h2s, _ = a.forward(s, self.windows)
            nb, edge = a.kernels(r)
            c1 = a.measures(h1)[1]
            c2 = a.measures(h2)[1]
            after = a.measures(h2s)[1]
            correct = (z.argmax(2) == torch.from_numpy(self.labels)).double().mean(1)
            score = torch.stack([nb.mean(1), edge.mean(1), c1, c2, after, c2 - after, correct], 1)
            raw.append((score.numpy(), a.gram(h2).numpy()))
        _, drops, ink = study_maps(t, self.raw[self.maps], self.labels[self.maps], self.meta)
        if self.ink is None:
            self.ink = ink
        assert np.array_equal(self.ink, ink)
        return dict(
            summary=np.concatenate([p[0] for p in raw]),
            gram=np.concatenate([p[1] for p in raw]),
            heat=norm(center(drops)),
        )


def write_forecast(folder, arrays, meta):
    folder.mkdir(parents=True, exist_ok=True)
    dst = folder / 'static_forecast.npz'
    if dst.exists() or (folder / 'sealed.json').exists():
        raise FileExistsError('留出预测已封存，请另设输出名。')
    store(dst, arrays, compact=True)
    meta['forecast_sha256'] = sha(dst)
    meta['logic'] = {
        p.name: sha(p)
        for p in (
            Path(__file__),
            HERE / 'analyze.py',
            HERE / 'dataset.py',
            HERE / 'prepare.py',
            HERE / 'mnist.npz',
        )
    }
    objfile(folder / 'sealed.json', meta)


def freeze(archive, folder, test):
    cfg, status, entries = verify_zip.verify(archive)
    if not entries:
        raise ValueError('未完成任何池')
    if test:
        assert cfg['package'] == 'QA_ONLY'
    else:
        from run import manifest, SEEDS, POOLS, N

        # 原始 5090 包还对当时的操作说明计算摘要；只对完整归档按原字节另行识别。
        historical = sha(archive) == '6e1c6f7b854bb2d3d0f1c1a65641255c04eeafecfa5561bf89acf57cc5eece75'
        if cfg['package'] != manifest() and not historical:
            raise ValueError('采样包指纹不一致，请使用同一份准备好的输入和程序。')
        assert cfg['seeds'] == SEEDS and cfg['pools'] == POOLS and cfg['particles'] == N
        assert cfg['depth'] == [1 + i % 2 for i in range(POOLS)]
        assert len(entries) == POOLS and status['status'] == 'done'
        if any(r['n_above'] for r in entries):
            raise ValueError('硬门边界有争议，保留全部原始池，先核查')
    panel = Panel(test)
    arrays = {'ids': panel.ids, 'templates': panel.templates}
    keys = []

    def collect(label, weights, seed):
        print('冻结', label, flush=True)
        data = panel.observe(weights, seed)
        keys.append(label)
        for k, v in data.items():
            # 按网络等权、按池独立；避免把同一家系当作多次实验。
            arrays[label + '_' + k] = v.mean(0) if k != 'summary' else v

    n = 4 if test else 32
    with zipfile.ZipFile(archive) as z:
        for r in entries:
            with np.load(io.BytesIO(z.read('results/pool_%02d.npz' % r['id'])), allow_pickle=False) as f:
                collect(
                    r['arm'] + str(r['id']),
                    torch.from_numpy(f['theta'][:: cfg['particles'] // n]),
                    SEED + 500 + r['id'],
                )
    for i in range(2):
        collect('P' + str(i), a.prior(2027010201 + i)[:n], SEED + 300 + i)
    arrays['ink'] = panel.ink
    write_forecast(
        folder,
        arrays,
        dict(
            qa=test,
            archive_sha=sha(archive),
            panel_hash=panel.signature,
            keys=keys,
            completed=status['completed'],
            expected=cfg['pools'],
            codes='A 常规 / B 加倍 / P 随机初始化',
        ),
    )
    print('已冻结：', folder / 'sealed.json', '未读取训练权重。')


def remove_class(x):
    y = x.reshape(-1, 10, 20, 25)
    return (y - y.mean(2, keepdims=True)).reshape(-1, 200, 25)


def transforms(templates, prior, ink):
    two = np.linalg.qr(templates.T)[0]
    three = np.linalg.qr(np.vstack([templates, prior]).T)[0]
    flow = norm(remove_class(center(ink)[None]))

    def apply(g, m):
        partial = remove_class(m)
        return dict(
            gram=g - (g @ two) @ two.T,
            residual3=g - (g @ three) @ three.T,
            occlusion=partial - (partial * flow).sum(-1, keepdims=True) * flow,
            occlusion_raw=m,
        )

    return apply


def cos(x, y):
    return float(np.mean((norm(x) * norm(y)).sum(-1)))


def loop_interval(x, y, p, seed, metric):
    # 对池和训练起点分别重抽。所有空间格、图片在一次重抽中共享相同权重。
    rng = np.random.default_rng(seed)
    ax = rng.multinomial(len(x), np.ones(len(x)) / len(x), size=BOOT) / len(x)
    ay = rng.multinomial(len(y), np.ones(len(y)) / len(y), size=BOOT) / len(y)
    if x.ndim == 2:
        # 用原始内积表计算各重抽均值的夹角。
        def mat(w, g, v):
            return ((w @ g) * v).sum(1)

        den = np.sqrt(np.maximum(1e-30, mat(ay, y @ y.T, ay)))
        s = mat(ax, x @ y.T, ay) / (den * np.sqrt(np.maximum(1e-30, mat(ax, x @ x.T, ax))))
        b = ay @ (y @ norm(p)) / den
        return [np.quantile(s - b, [0.025, 0.975]).tolist()]

    def mean_map(z, w):
        return (w @ z.reshape(len(z), -1)).reshape(len(w), 200, 25)

    low = []
    for k in range(0, BOOT, 50):
        u = norm(mean_map(x, ax[k : k + 50]))
        v = norm(mean_map(y, ay[k : k + 50]))
        shifted = np.roll(u.reshape(-1, 10, 20, 25), 1, axis=2).reshape(u.shape)
        low.append(np.stack([((u - norm(p)) * v).sum(2).mean(1), ((u - shifted) * v).sum(2).mean(1)], 1))
    return np.quantile(np.concatenate(low), [0.025, 0.975], axis=0).T.tolist()


def score(folder, test):
    meta = load_json(folder / 'sealed.json')
    assert meta['qa'] == test and sha(folder / 'static_forecast.npz') == meta['forecast_sha256']
    for p in [
        Path(__file__),
        HERE / 'analyze.py',
        HERE / 'dataset.py',
        HERE / 'prepare.py',
        HERE / 'mnist.npz',
    ]:
        assert sha(p) == meta['logic'][p.name]
    panel = Panel(test)
    assert panel.signature == meta['panel_hash']
    with np.load(folder / 'static_forecast.npz', allow_pickle=False) as pack:
        data = {k: pack[k] for k in pack.files}
    keys = meta['keys']
    prior = np.stack([data[k + '_gram'] for k in keys if k.startswith('P')]).mean(0)
    convert = transforms(data['templates'], prior, data['ink'])
    static = {}
    per_model = []

    def record(tag, values):
        for i, v in enumerate(values):
            per_model.append(
                dict(
                    group=tag,
                    i=i,
                    **dict(
                        zip(
                            [
                                'neighbor',
                                'step',
                                'centroid1',
                                'centroid2',
                                'shuffled2',
                                'decrease',
                                'head',
                            ],
                            v,
                        )
                    )
                )
            )

    for k in keys:
        record(k, data[k + '_summary'])
    for arm in ['A', 'B', 'P']:
        members = [k for k in keys if k.startswith(arm)]
        if not members:
            continue
        static[arm] = convert(
            *[np.stack([data[k + '_' + key] for k in members]) for key in ['gram', 'heat']]
        )
    controls = {}
    for method in ['sgd', 'adam']:
        with np.load(HERE / 'results_trained' / (method + '.npz'), allow_pickle=False) as z:
            t = torch.from_numpy(z['endpoint'][:4] if test else z['endpoint'])
        result = panel.observe(t, SEED + 99)
        np.testing.assert_array_equal(panel.ink, data['ink'])
        record(method, result['summary'])
        controls[method] = convert(result['gram'], result['heat'])
    rows = []
    for arm in static:
        if arm == 'P':
            continue
        for name in MAJOR:
            x = static[arm][name]
            p = static['P'][name].mean(0)
            u = x.mean(0)
            for method in controls:
                y = controls[method][name]
                v = y.mean(0)
                main = cos(u, v)
                split = cos(y[::2].mean(0), y[1::2].mean(0))
                rand = cos(p, v) if name != 'residual3' else None
                inter = (
                    np.mean([cos(x[i], x[j]) for i in range(len(x)) for j in range(i)])
                    if len(x) > 1
                    else None
                )
                shifted = (
                    np.roll(u.reshape(10, 20, 25), 1, axis=1).reshape(200, 25) if x.ndim == 3 else None
                )
                mismatch = cos(shifted, v) if shifted is not None else None
                intervals = (
                    loop_interval(x, y, p, SEED + len(x), name)
                    if len(x) >= 4 and name in ('gram', 'occlusion')
                    else []
                )
                rows.append(
                    dict(
                        arm=arm,
                        pools=len(x),
                        optimizer=method,
                        metric=name,
                        cosine=main,
                        random=rand,
                        wrong_image=mismatch,
                        across_pools=inter,
                        train_half=split,
                        difference_to_random_95=intervals[0] if intervals else '',
                        difference_to_wrong_image_95=intervals[1] if len(intervals) > 1 else '',
                    )
                )
    save_csv(folder / 'prediction.csv', rows)
    save_csv(folder / 'per_model.csv', per_model)
    print('仅固定面板与起点重抽，非总体置信结论。', folder / 'prediction.csv')


def load_json(p):
    return json.loads(p.read_text(encoding='utf8'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=['freeze', 'score'])
    ap.add_argument('folder', type=Path)
    ap.add_argument('--archive', type=Path)
    ap.add_argument('--qa', action='store_true', help='只允许 QA 包和旧面板')
    args = ap.parse_args()
    torch.set_num_threads(4)
    if args.action == 'freeze':
        if not args.archive:
            ap.error('freeze 需要 --archive')
        freeze(args.archive, args.folder, args.qa)
    else:
        score(args.folder, args.qa)
