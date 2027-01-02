"""核验 24 池和三档软快照，只在 CPU 前向评分。"""
import argparse
from contextlib import contextmanager
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import torch

from deliver import objfile, sha, store
from local_holdout import Panel, a, load_json, save_csv
from model import ROOT, configure, grouped, load, losses, patches
from run import N, POOLS, SEEDS
from sampler import EPS, MARKS
from verify_zip import verify

TRAIN = ROOT / 'results_trained'
REF = ROOT / 'report'
WORK = ROOT / 'sweep'
SCORES = WORK / 'scores'
LEVELS = WORK / 'by_level'
OUT = WORK / 'tables'
NODES = tuple(f'ce{round(x*100):02d}' for x in (*MARKS, EPS))
SLOTS = np.arange(0, N, 8)


def score_file(pool, node):
    return SCORES / f'pool{pool:02d}_{node}.npz'


@contextmanager
def snapshots(source):
    """只读取命名正确的 NPZ，不展开不受信的 ZIP 路径。"""
    names = {f'pool_{j:02d}_{n}.npz' for j in range(POOLS) for n in NODES[:-1]}
    if source.is_dir():
        paths = {p.name: p for p in source.iterdir() if p.suffix == '.npz'}
        if set(paths) != names:
            raise ValueError('请直接指定包含 72 份软快照的 results/soft 目录')
        yield lambda name: paths[name].read_bytes()
    else:
        with zipfile.ZipFile(source) as z:
            files = [p for p in z.namelist() if p.endswith('.npz')]
            paths = {Path(p).name: p for p in files}
            if len(files) != len(names) or set(paths) != names:
                raise ValueError('软快照缺失、重名或混有其他 NPZ；请单独打包 results/soft')
            yield lambda name: z.read(paths[name])


def inspect_soft(data, row):
    with np.load(io.BytesIO(data), allow_pickle=False) as pack:
        theta, logw, ce, root = (pack[k] for k in ('theta', 'logw', 'loss', 'root'))
        beta = float(pack['beta'])
        assert theta.shape == (N, 2410) and np.isfinite(theta).all()
        assert ce.shape == logw.shape == root.shape == (N,)
        assert np.isfinite(ce).all() and np.isfinite(logw).all()
        assert (root >= 0).all() and (root < N).all()
        assert int(pack['stage']) == row['level']
        weights = np.exp(logw)
        fam = np.bincount(root, weights=weights, minlength=N)
        assert np.count_nonzero(fam) == row['roots']
        np.testing.assert_allclose(
            [weights.sum(), beta, weights @ ce, 1 / (fam @ fam)],
            [1.0, row['beta'], row['mean'], row['family_ess']],
            rtol=1e-10,
        )
        return theta, ce, weights, beta


def validate(hard, get):
    seal = load_json(REF / 'sealed.json')
    if (
        seal['qa']
        or sha(hard) != seal['archive_sha']
        or sha(REF / 'static_forecast.npz') != seal['forecast_sha256']
    ):
        raise ValueError('主包或基线封存不一致，先完成 freeze 和 score')
    cfg, status, entries = verify(hard)
    assert len(entries) == POOLS and cfg['particles'] == N and cfg['seeds'] == SEEDS
    assert status['status'] == 'done' and not any(r['n_above'] for r in entries)
    identity = {
        'archive': seal['archive_sha'],
        'panel': seal['panel_hash'],
        'input': sha(ROOT / 'mnist.npz'),
    }
    for method in ('sgd', 'adam'):
        identity[method] = sha(TRAIN / (method + '.npz'))
    trace = []
    with zipfile.ZipFile(hard) as z:
        for j, entry in enumerate(entries):
            assert entry['arm'] == 'AB'[j % 2]
            log = [json.loads(b) for b in z.read(f'results/pool_{j:02d}.jsonl').splitlines()]
            for tag, mark in zip(NODES[:-1], MARKS):
                row = next(r for r in log if r['phase'] == 'anneal' and r['mean'] <= mark)
                name = f'pool_{j:02d}_{tag}.npz'
                data = get(name)
                inspect_soft(data, row)
                identity[name] = hashlib.sha256(data).hexdigest()
                trace.append(
                    dict(
                        pool=j,
                        node=tag,
                        arm=entry['arm'],
                        level=row['level'],
                        beta=row['beta'],
                        mean=row['mean'],
                        roots=row['roots'],
                        family_ess=row['family_ess'],
                    )
                )
    return identity, trace


class Replay:
    def __init__(self):
        configure()
        self.panel = Panel(False)
        assert self.panel.signature == load_json(REF / 'sealed.json')['panel_hash']
        d = load('cpu')
        self.blocks = {}
        for key in ('', 't'):
            self.blocks[key] = [
                (patches(x), y) for x, y in zip(d[key + 'x'].split(500), d[key + 'y'].split(500))
            ]
        self.basis = np.linalg.qr(self.panel.templates.T)[0]

    @torch.inference_mode()
    def predict(self, weights, key):
        stats = []
        for w in weights.split(16):
            ce, correct = [], []
            for px, y in self.blocks[key]:
                z = grouped(w, px)[0]
                ce.append(losses(z, y))
                correct.append((z.argmax(2) == y).double().mean(1))
            stats.append(torch.stack([torch.stack(ce).mean(0), torch.stack(correct).mean(0)], 1))
        return torch.cat(stats).numpy().T

    @torch.inference_mode()
    def measure(self, path, weights, expected, probs, scored=None, beta=0.0):
        w = torch.as_tensor(weights, dtype=torch.float32)
        assert w.ndim == 2 and w.shape[1] == 2410 and torch.isfinite(w).all()
        if scored is None:
            train, fit = self.predict(w, '')
            test, acc = self.predict(w, 't')
        else:
            # 终点 256 槽已在原包中逐网计分，只补全未存下的留出特征。
            train, fit, test, acc = [scored[k] for k in ('ce', 'fit', 'test_ce', 'acc')]
            assert len(train) == 256 and max(train) <= 0.01
        np.testing.assert_allclose(train, expected, atol=3e-6, rtol=0.0)
        cent, gram = [], []
        for t in w.split(8):
            h1, h2, _ = a.forward(t, self.panel.windows)
            cent.append(torch.stack([a.measures(h1)[1], a.measures(h2)[1]], 1).numpy())
            gram.append(a.gram(h2).numpy())
        first, second = np.concatenate(cent).T
        g = np.concatenate(gram)
        g -= (g @ self.basis) @ self.basis.T
        neighbor = a.kernels(w)[0].mean(1).numpy()
        assert np.isfinite(probs).all() and np.isclose(probs.sum(), 1.0)
        stats = dict(
            ce=train,
            fit=fit,
            test_ce=test,
            acc=acc,
            layer1=first,
            layer2=second,
            neighbor=neighbor,
            prob=probs,
        )
        stats.update(
            residual=probs @ g,
            native_ce=expected,
            beta=beta,
            selected=weights[SLOTS] if len(w) == 256 else weights,
        )
        store(path, stats, compact=True)
        print(path.name, len(w), *(round(float(probs @ v), 6) for v in (train, acc, second)), flush=True)


def run(hard, soft, check_only=False):
    with snapshots(soft) as get:
        identity, trace = validate(hard, get)
        replay = Replay()
        print('核验通过：24 池、72 份快照、训练端点与留出面板', flush=True)
        if check_only:
            return
        stamp = WORK / 'inputs.json'
        if WORK.exists() and (not stamp.exists() or load_json(stamp) != identity):
            raise ValueError('已有不同输入的回放，需另用新目录。')
        WORK.mkdir(exist_ok=True)
        objfile(stamp, identity)
        SCORES.mkdir(exist_ok=True)
        OUT.mkdir(exist_ok=True)
        save_csv(OUT / 'trace.csv', trace)
        for method in ('sgd', 'adam'):
            with np.load(TRAIN / (method + '.npz'), allow_pickle=False) as t:
                assert t['all_nodes'].shape == (4, 64, 2410)
                np.testing.assert_array_equal(t['endpoint'], t['all_nodes'][-1])
                if method == 'sgd':
                    init = t['init']
                else:
                    np.testing.assert_array_equal(init, t['init'])
                for i, node in enumerate(NODES):
                    ce = t['observed'][i]
                    assert (ce <= (*MARKS, EPS)[i]).all()
                    dest = SCORES / f'{method}_{node}.npz'
                    if not dest.exists():
                        replay.measure(dest, t['all_nodes'][i], ce, np.full(64, 1 / 64))
        with zipfile.ZipFile(hard) as z:
            for j in range(POOLS):
                path = score_file(j, NODES[-1])
                if not path.exists():
                    with np.load(
                        io.BytesIO(z.read(f'results/pool_{j:02d}.npz')), allow_pickle=False
                    ) as d:
                        replay.measure(path, d['theta'], d['ce'], np.full(N, 1 / N), scored=d)
        for r in trace:
            j, node = r['pool'], r['node']
            path = score_file(j, node)
            if not path.exists():
                data = get(f'pool_{j:02d}_{node}.npz')
                theta, ce, w, beta = inspect_soft(data, r)
                replay.measure(path, theta, ce, w, beta=beta)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('soft', type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    run(args.archive, args.soft, args.check_only)
