"""复用初值组的配对评分；不改写第一轮结果。"""
from pathlib import Path
import argparse
import score_init as s


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    args = parser.parse_args()
    s.OUT = s.HERE / 'pairs_reuse'
    s.BASE = s.HERE / 'reuse'
    s.main(args.archive)
