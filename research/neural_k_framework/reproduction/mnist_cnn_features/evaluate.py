"""CPU 分析入口。只读取输入与已生成的模型，不启动采样、训练或续跑。"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def call(script, *args):
    print('分析：', script, *args, flush=True)
    env = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4')
    subprocess.run(
        [sys.executable, '-B', '-u', '-X', 'utf8', script + '.py', *args], cwd=ROOT, env=env, check=True
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=['freeze', 'score', 'init', 'sweep'])
    parser.add_argument('--archive', type=Path, default=ROOT / 'MNIST_CNN_results.zip')
    parser.add_argument('--soft', type=Path, default=ROOT / 'results' / 'soft',
                        help='四档分析使用的软快照目录或单独的 ZIP')
    args = parser.parse_args()
    archive = args.archive.resolve(strict=True)
    if args.step == 'freeze':
        call('local_holdout', 'freeze', 'report', '--archive', archive)
    elif args.step == 'score':
        call('local_holdout', 'score', 'report')
        call('returned_pairs', archive, 'report')
        for step in ('returned_secondary', 'returned_controls', 'returned_tests'):
            call(step, 'report')
        for step in ('returned_channels', 'verify_channels', 'channel_pairs'):
            call(step, archive, 'report')
        call('channel_similarity', 'report')
        for step in ('channel_pair_check', 'returned_norms', 'norm_balance', 'check_norms'):
            call(step, archive, 'report')
    elif args.step == 'init':
        call('score_init', archive)
        call('score_reuse', archive)
        call('summarize_init')
        call('check_init')
    else:
        soft = args.soft.resolve(strict=True)
        call('sweep_inputs', archive, soft)
        call('sweep_features')
        call('sweep_stats')
        call('sweep_compare')
        call('sweep_projection', archive)


if __name__ == '__main__':
    main()
