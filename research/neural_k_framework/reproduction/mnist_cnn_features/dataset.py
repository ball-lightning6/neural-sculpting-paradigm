"""从公开 IDX 重建训练集、原测试集以及可独立重建的留出划分。"""
import argparse
import gzip
import json
from urllib.request import urlopen

from prepare import FILES, ROOT, digest, prepare

SAMPLER = [
    "prepare.py",
    "model.py",
    "sampler.py",
    "deliver.py",
    "run.py",
    "verify_zip.py",
    "test_law.py",
]
RAW = ROOT / 'raw'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download', action='store_true', help='只下载缺失的 MNIST gzip 文件')
    args = parser.parse_args()
    RAW.mkdir(exist_ok=True)
    target = ROOT / 'mnist.npz'
    manifest = ROOT / 'SHA256.json'
    if target.exists() or manifest.exists():
        raise FileExistsError('请使用新解压目录，避免覆盖已有运行的输入。')
    if args.download:
        for name in FILES:
            dest = RAW / (name + '.gz')
            if not (RAW / name).exists() and not dest.exists():
                with urlopen(
                    'https://ossci-datasets.s3.amazonaws.com/mnist/' + dest.name, timeout=90
                ) as resp:
                    content = resp.read()
                if digest(gzip.decompress(content)) != FILES[name]:
                    raise ValueError('IDX 不匹配：' + name)
                dest.write_bytes(content)
    # 原 prepare 校验解压字节、划分顺序与训练图及标签的 SHA256。
    prepare(RAW, target)
    hashes = {n: digest((ROOT / n).read_bytes()) for n in [*SAMPLER, target.name]}
    manifest.write_text(json.dumps(hashes, indent=2) + '\n', encoding='utf8')
    print('输入已就绪：', target.name, '采样包指纹', digest(manifest.read_bytes()))


if __name__ == '__main__':
    main()
