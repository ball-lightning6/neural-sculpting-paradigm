"""所有新数据、断点和读出都在本目录下的 work 内。"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE / "work"
DATA = ROOT / "data"
OUT = ROOT / "matched"
TEMP = OUT / "temperature"
TABLES = OUT / "tables"

# 来自原始百万档打包清单，按文件字节校验，包含容器和分词表。
HASHES = {'manifest.json': '9d0666dcb05bf06a1ef4d33cc52f53f06e553c5995c004dfed0ccf062eeef4b7', 'stories.npz': '040cd29776d3050dd20258c270226d1f99f4d853e9c9b45be5ad2e9c7be1e682', 'tokenizer.json': 'f748b71f1e07542165493947924ad1691932398c91b0b2255ca8ec2bfc896cd1'}

if not __debug__:
    raise RuntimeError("复现实验必须保留断言，请勿使用 python -O")
