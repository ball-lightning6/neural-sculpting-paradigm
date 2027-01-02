"""全量特征、实际 CE 匹配、有限预算反加权和逐池/配对起点区间。"""
import numpy as np
from returned_secondary import rows as read
from local_holdout import save_csv
from sweep_inputs import NODES, REF, OUT, SCORES, EPS

METRICS = ['ce', 'fit', 'acc', 'test_ce', 'layer1', 'layer2', 'neighbor']
B = 5000


def write(name, data):
    save_csv(OUT / name, data)


def table(path):
    with np.load(path, allow_pickle=False) as f:
        return np.stack([f[m] for m in METRICS], 1), f['prob'], f['residual']


def conf(x):
    return np.quantile(x, [0.025, 0.975], axis=0)


def cells(folder):
    log = {(int(r['pool']), r['node']): r for r in read(OUT / 'trace.csv')}
    results = {}
    diagnostics = []
    matches = []
    gram = {}
    for stage, tag in enumerate(NODES):
        target = int(tag[-2:]) / 100
        for method in ('sgd', 'adam'):
            arr, _, vector = table(folder / f'{method}_{tag}.npz')
            results[method, tag] = arr
            gram[method, tag] = vector
        all_s = []
        hard = []
        sub = []
        units = []
        matrices = []
        for j in range(24):
            path = folder / f'pool{j:02}_{tag}.npz'
            x, p, g = table(path)
            matrices.append(g)
            assert x.shape == (256, len(METRICS)) and np.isclose(p.sum(), 1.0)
            if stage < 3:
                with np.load(path, allow_pickle=False) as f:
                    e = f['native_ce']
                    np.testing.assert_allclose(x[:, 0], e, atol=3e-6, rtol=0.0)
                    beta = float(f['beta'])
                    np.testing.assert_allclose(p @ e, float(log[j, tag]['mean']), atol=1e-11)
                # 软目标 dμ exp(-β [CE-.01]+) → dμ 1(CE<=target)
                keep = e <= target
                logq = np.log(p[keep]) + beta * np.maximum(e[keep] - EPS, 0)
                q = np.zeros_like(p)
                q[keep] = np.exp(logq - np.logaddexp.reduce(logq))
            else:
                e = x[:, 0]
                keep = e <= target
                q = p.copy()
                assert keep.all()
            assert np.isclose(q.sum(), 1)
            w = p[::8] / p[::8].sum()
            all_s.append(p @ x)
            hard.append(q @ x)
            sub.append(w @ x[::8])
            units.append((x, p))
            diagnostics.append(
                dict(
                    tag=tag,
                    pool=j,
                    arm='AB'[j % 2],
                    mass=p @ keep,
                    original_ess=1 / (p @ p),
                    hard_ess=1 / (q @ q),
                    hard_max=q.max(),
                    slots_ess=1 / (w @ w),
                    ce=p @ x[:, 0],
                    acc=p @ x[:, 2],
                    hard_ce=q @ x[:, 0],
                    hard_acc=q @ x[:, 2],
                )
            )
        gram['smc', tag] = np.mean(matrices, 0)
        x = np.array(all_s)
        for name, values in [('smc', x), ('A', x[::2]), ('B', x[1::2]), ('hard', hard), ('slots', sub)]:
            results[name, tag] = np.asarray(values)
        # 实测 CE：对 nominal × (0.8,1] 作 20 个等宽箱，A/B 至少分别有六池非空。
        # 每箱先按原权重算池均值，再等权合并有效池与 A/B，最后按受训端点频率汇总。
        for method in ('sgd', 'adam'):
            y = results[method, tag]
            yy = []
            ss = []
            for b in range(80, 100):
                lo, hi = target * b / 100, target * (b + 1) / 100
                take = (y[:, 0] > lo) & (y[:, 0] <= hi)
                if not take.any():
                    continue
                bins = [[], []]
                for j, (x, p) in enumerate(units):
                    t = (x[:, 0] > lo) & (x[:, 0] <= hi)
                    if t.any():
                        bins[j % 2].append((p[t] / p[t].sum()) @ x[t])
                if min(map(len, bins)) < 6:
                    continue
                mean = (np.mean(bins[0], 0) + np.mean(bins[1], 0)) / 2
                ss.extend([mean] * int(take.sum()))
                yy.extend(y[take])
            row = dict(node=tag, method=method, seeds=len(yy))
            for k, m in enumerate(METRICS):
                row[m + '_train'] = np.mean(yy, 0)[k] if yy else ''
                row[m + '_smc'] = np.mean(ss, 0)[k] if ss else ''
                row[m + '_gap'] = np.mean(np.asarray(ss) - yy, 0)[k] if yy else ''
            matches.append(row)
    return results, diagnostics, matches, gram


def run():
    data, diag, matched, vec = cells(SCORES)
    write('pools.csv', diag)
    write('matched.csv', matched)
    rng = np.random.default_rng(202701031)
    pool_ix = np.column_stack([2 * rng.integers(0, 12, (B, 12)) + j for j in (0, 1)])
    seed_ix = rng.integers(0, 64, (B, 64))
    mean = []
    draw = {}
    for (method, tag), x in data.items():
        m = x.mean(0)
        mean.append(dict(group=method, node=tag, units=len(x), **dict(zip(METRICS, m))))
        if len(x) in (24, 64):
            vals = x[pool_ix if len(x) == 24 else seed_ix].mean(1)
            draw[method, tag] = np.vstack((m, vals))
        if method in ('sgd', 'adam', 'smc', 'hard'):
            print(tag, method, ' '.join(f'{s:.5f}' for s in m))
    write('means.csv', mean)
    changes = []

    def diff(k, who, stage, x):
        ci = conf(x[1:])
        for i, m in enumerate(METRICS):
            changes.append(
                dict(
                    quantity=k, group=who, node=stage, metric=m, value=x[0, i], lo=ci[0, i], hi=ci[1, i]
                )
            )

    for method in ('smc', 'hard', 'sgd', 'adam'):
        for t in NODES:
            diff('mean', method, t, draw[method, t])
        for t, u in [
            ('ce30', 'ce10'),
            ('ce10', 'ce03'),
            ('ce03', 'ce01'),
            ('ce10', 'ce01'),
            ('ce30', 'ce01'),
        ]:
            diff('later_minus_earlier', method, t + '_' + u, draw[method, u] - draw[method, t])
    for method in ('sgd', 'adam'):
        for tag in NODES:
            for sm in ('smc', 'hard'):
                diff(sm + '_minus_optimizer', method, tag, draw[sm, tag] - draw[method, tag])
        x = draw['smc', 'ce30'] - draw[method, 'ce30']
        y = draw['smc', 'ce01'] - draw[method, 'ce01']
        diff('abs_gap_early_minus_late', method, 'ce30_ce01', abs(x) - abs(y))
    write('changes.csv', changes)
    cos = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
    gram = []
    for s, d in [('smc', 'sgd'), ('smc', 'adam'), ('sgd', 'adam')]:
        for t in NODES:
            for u in NODES:
                gram.append(
                    dict(
                        left=s,
                        right=d,
                        node1=t,
                        node2=u,
                        level_cos=cos(vec[s, t], vec[d, u]),
                        difference_cos=cos(vec[s, t] - vec[s, u], vec[d, t] - vec[d, u])
                        if t != u
                        else '',
                    )
                )
    write('geometry.csv', gram)
    audit = read(REF / 'pool_audit.csv')
    np.testing.assert_allclose(
        [float(t['test_acc']) for t in audit], data['smc', 'ce01'][:, 2], atol=1e-12
    )


if __name__ == '__main__':
    run()
