"""汇总尺度干预与母起点 × 批次序列的完整交叉。统计按训练起点和静态池计算。"""
import os

for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[k] = '2'
from pathlib import Path
import csv
import json
import numpy as np
from score_init import fixed_reference, KEYS, HERE, BASE, REF
from returned_tests import draws, within, cross
from returned_norms import SIGMA
from local_holdout import save_csv

NBOOT = 10000
SEED = 2027010234
REPORT = HERE / 'init_report'
GEN = np.random.default_rng(SEED)
WA, WB, WT, WU, WF, WJ = [draws(GEN, n, NBOOT) for n in [12, 12, 64, 64, 16, 8]]
POOL = np.hstack([WA, WB]) / 2
OLD = fixed_reference()
DIGITS = list(KEYS)
static = {}
for metric in KEYS:
    matrix = OLD[metric, 'static']
    assert matrix.shape == (24, 24)
    static[metric] = (
        66 * within(WA, matrix[::2, ::2])
        + 66 * within(WB, matrix[1::2, 1::2])
        + 144 * cross(WA, WB, matrix[::2, 1::2])
    ) / 276


def interval(x):
    return dict(zip(('estimate', 'lo', 'hi'), map(float, [x[0], *np.quantile(x[1:], [0.025, 0.975])])))


def store_int(rows, kind, tag, method, metric, vals):
    for k, arr in vals.items():
        rows.append(
            dict(design=kind, setting=tag, optimizer=method, metric=metric, stat=k, **interval(arr))
        )


def norms(pack, tag, phase, method):
    init = pack['init'].astype('f8')
    w = pack['endpoint'].astype('f8')
    steps = pack['step']
    n = len(w)
    assert (steps >= 0).all(), '检查到未过线起点，不能把未过线终点和其他网络一起汇总'
    assert (pack['ce'] <= 0.01).all()
    if 'previous_ce' in pack.files:
        assert (pack['previous_ce'] > 0.01).all()
    else:
        # 复用组在训练中已核对前一步，归档保留了权重而非该字段；独立复算见 check_init.py。
        assert phase == 'reuse' and pack['previous'].shape == w.shape
    assert np.max(np.abs(pack['ice'] - 0.01)) < 3e-6

    def rms(x):
        return np.sqrt((x * x).sum(1).mean())

    def cos(u, v):
        return (u * v).sum(1) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))

    out = dict(
        design=phase,
        setting=tag,
        optimizer=method,
        n=n,
        reached=int((steps >= 0).sum()),
        ce0=pack['ce0'].mean(),
        ce=pack['ce'].mean(),
        step_median=np.median(steps),
        step_max=steps.max(),
        test_acc=pack['test_acc'].mean(),
        test_ce=pack['test_ce'].mean(),
        seconds=float(pack['seconds']),
        interp_max_error=np.abs(pack['ice'] - 0.01).max(),
        raw_init=rms(init),
        white_init=rms(init / SIGMA),
        raw_end=rms(w),
        white_end=rms(w / SIGMA),
    )
    for layer, sl in [('conv1', slice(0, 104)), ('conv2', slice(104, 400)), ('head', slice(400, 2410))]:
        out[layer] = rms(w[:, sl])
        out[layer + '_init_cos'] = cos(init[:, sl], w[:, sl]).mean()
    return out


def compare_row(value, match, target, base):
    dist = np.abs(value - target)
    delta = (value + target) * 0.5 - match
    out = dict(within=value, cross=match, abs_gap=dist, delta=delta)
    if base is not None:
        b, c = base
        out.update(
            within_increase=value - b,
            cross_increase=match - c,
            gap_reduction=np.abs(b - target) - dist,
            delta_change=(value - b) * 0.5 - (match - c),
        )
    return out


def analyze_scale(rows, summary, models):
    plans = {
        'orig': ['base', 'half', 'quarter', 'eighth', 'conv', 'head', 'large'],
        'new': ['base', 'quarter', 'eighth'],
    }
    for kind, conditions in plans.items():
        w = WT if kind == 'orig' else WU
        for method in ['sgd', 'adam']:
            control = {}
            for tag in conditions:
                prefix = f'{kind}_{tag}_{method}.npz'
                with np.load(BASE / prefix) as z:
                    rec = norms(z, tag, kind, method)
                    if tag == 'base':
                        orig = z['init']
                    expected = np.repeat(z['scales'], [104, 296, 2010])
                    np.testing.assert_allclose(z['init'], orig * expected, rtol=1e-7)
                    models.append(rec)
                record = dict(design=kind, setting=tag, optimizer=method)
                with np.load(HERE / 'pairs' / prefix) as p:
                    assert p['keep'].all()
                    for k in KEYS:
                        v = within(w, p['within_' + k])
                        c = cross(w, POOL, p['cross_' + k])
                        if tag == 'base':
                            control[k] = (v, c)
                        numbers = compare_row(v, c, static[k], control[k])
                        numbers['shell'] = within(w, p['shell_' + k])
                        store_int(rows, kind, tag, method, k, numbers)
                        record.update({k + '_' + key: float(x[0]) for key, x in numbers.items()})
                summary.append(record)


def pairs_off(w):
    v = w[:, :, None] * w[:, None, :]
    idx = np.arange(v.shape[-1])
    v[:, idx, idx] = 0.0
    flat = v.reshape(len(v), -1)
    return flat / flat.sum(1, keepdims=True)


def analyze_reuse(rows, summary, models, fullstats):
    ff = pairs_off(WF)
    jj = pairs_off(WJ)
    fgrid = (WF[:, :, None] * WJ[:, None, :]).reshape(len(WF), 128)

    def calc(m):
        s = m.reshape(16, 8, 16, 8)
        # 同母异序、异母同序、异母异序，排除同一原始编号。
        family = np.einsum('ijik->ijk', s).reshape(16, 64)
        order = np.einsum('ijkj->jik', s).reshape(8, 256)
        grid = s.transpose(0, 2, 1, 3).reshape(256, 64)
        return [(WF @ family * jj).sum(1), (WJ @ order * ff).sum(1), (ff @ grid * jj).sum(1)]

    for method in ['sgd', 'adam']:
        control = {}
        for tag in ['none', 'r50', 'r90', 'full']:
            basefile = tag + '_' + method + '.npz'
            with np.load(HERE / 'reuse' / basefile) as z:
                rec = norms(z, tag, 'reuse', method)
                models.append(rec)
                rec['n'] = 128
                rho = float(z['rho'])
                fi = z['family']
                ji = z['order']
                assert np.array_equal(fi, np.repeat(np.arange(16), 8)) and np.array_equal(
                    ji, np.tile(np.arange(8), 16)
                )
                if tag == 'none' and method == 'sgd':
                    order0 = z['order0']
                assert np.array_equal(order0, z['order0'])
                assert np.unique(order0, axis=0).shape[0] == 8
                assert len(np.unique(z['init'], axis=0)) == (16 if tag == 'full' else 128)
                assert len(np.unique(z['endpoint'], axis=0)) == 128
                init = z['init'].astype(float) / SIGMA
                ini = init / np.linalg.norm(init, axis=1, keepdims=True)
                initial = calc(ini @ ini.T)
                acc = z['test_acc']
                first = z['step']
                allw = z['endpoint']
                full = dict(
                    method=method,
                    tag=tag,
                    rho=rho,
                    observed_init=initial[0][0],
                    different_init=initial[2][0],
                    within_family_step_sd=first.reshape(16, 8).std(1).mean(),
                    within_family_acc_sd=acc.reshape(16, 8).std(1).mean(),
                )
                # 单独查看打乱顺序后，输出标签究竟变不变。
                pred = z['predictions']
                full['within_family_output_diff'] = float(
                    np.mean(
                        [
                            np.mean(g[i] != g[j])
                            for g in pred.reshape(16, 8, -1)
                            for i in range(8)
                            for j in range(i)
                        ]
                    )
                )
                fullstats.append(full)
            with np.load(HERE / 'pairs_reuse' / basefile) as p:
                assert p['keep'].all()
                record = dict(design='reuse', setting=tag, optimizer=method)
                for k in KEYS:
                    same, order, different = calc(p['within_' + k])
                    both = (fi[:, None] == fi) & (ji[:, None] != ji)
                    assert np.isclose(same[0], p['within_' + k][both].mean())
                    c = cross(fgrid, POOL, p['cross_' + k])
                    if tag == 'none':
                        control[k] = (same, c)
                    values = compare_row(same, c, static[k], control[k])
                    values.update(
                        different_families=different,
                        shared_order=order,
                        sharing_gain=same - different,
                        order_gain=order - different,
                        shell=calc(p['shell_' + k])[0],
                    )
                    if tag == 'full':
                        full[k + '_family_lo'] = min(
                            p['within_' + k][both & (fi[:, None] == i)].mean() for i in range(16)
                        )
                        full[k + '_family_hi'] = max(
                            p['within_' + k][both & (fi[:, None] == i)].mean() for i in range(16)
                        )
                    store_int(rows, 'reuse', tag, method, k, values)
                    record.update({k + '_' + key: float(x[0]) for key, x in values.items()})
            summary.append(record)


def main():
    rows = []
    summary = []
    models = []
    family = []
    for k in KEYS:
        store_int(rows, 'SMC', 'reference', 'SMC', k, {'within': static[k]})
    analyze_scale(rows, summary, models)
    analyze_reuse(rows, summary, models, family)
    REPORT.mkdir(exist_ok=True)
    save_csv(REPORT / 'intervals.csv', rows)
    keys = list(dict.fromkeys(k for row in summary for k in row))
    save_csv(REPORT / 'comparisons.csv', [{k: r.get(k, '') for k in keys} for r in summary])
    save_csv(REPORT / 'training.csv', models)
    save_csv(REPORT / 'reuse_checks.csv', [{k: v.get(k, '') for k in family[3]} for v in family])
    for r in summary:
        print(
            r['design'],
            r['optimizer'],
            r['setting'],
            np.round([r[k + '_within'] for k in KEYS], 3),
            np.round([r[k + '_cross'] for k in KEYS], 3),
        )
    print('最大插值变化', max(abs(v[k + '_within'] - v[k + '_shell']) for k in KEYS for v in summary))


if __name__ == '__main__':
    main()
