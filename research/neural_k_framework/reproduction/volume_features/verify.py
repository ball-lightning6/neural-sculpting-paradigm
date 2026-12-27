"""仅核对源码包；不解压、不导入实验、不调用设备。"""
import csv
import hashlib
import posixpath
import re
import zipfile
from collections import Counter
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent


def main():
    with (ROOT / "manifest.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    paths = {r["path"] for r in rows}
    with zipfile.ZipFile(ROOT / "source.zip") as z:
        if len(rows) != len(paths) or sorted(paths) != sorted(z.namelist()):
            raise ValueError("清单与压缩包条目不一致或有重名")
        for row in rows:
            key = row["path"]
            path = PurePosixPath(key)
            if path.is_absolute() or ".." in path.parts or "\\" in key or ":" in key:
                raise ValueError(key)
            data = z.read(key)
            if len(data) != int(row["bytes"]) or hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(key)
            text = data.decode("utf-8-sig")
            if path.suffix == ".py":
                compile(text, key, "exec")
            elif path.suffix in {".cpp", ".hpp", ".cu"}:
                for dep in re.findall(r'(?m)^\s*#include\s+"([^"]+)"', text):
                    if posixpath.normpath(str(path.parent / dep)) not in paths:
                        raise ValueError(f"{key} 缺少 {dep}")
    print(f"已核对 {len(rows)} 项：", dict(sorted(Counter(Path(k).suffix for k in paths).items())))


if __name__ == "__main__":
    main()
