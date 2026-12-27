"""只用标准库检查源码包；指定新路径时展开并接回仓库中已有的程序。"""

import argparse
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parents[1] / "experiments"
F = "research/function_information_conservation/"
C = "research/ca_phase_transition/"
PUBLIC = {
    "e13/experiment_and_shortcut_sgd_dynamics.py": (
        "experiment_13_and_shortcut_sgd_intervention",
        "c65c4c075a2af7eb203c73d10b578bfd5ffcb578eedb9ff63c50d6b3ac6ab73f"),
    "e36/experiment.py": (
        "experiment_36_peleg_g_and_c_validation",
        "7d0702ef2dcf3ffebf18b780e88721c617d3eead8135ce600683bedad94d8939"),
    F + "experiment_3bit_cross_architecture_complexity_order.py": (
        "experiment_37_measure_robustness",
        "a1bfc92539104ab0818da4dbcfdb7af50733eee984ea4e5f27b8a71a515bc687"),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def public_file(folder, name, expected):
    path = EXPERIMENTS / folder / name
    data = path.read_text(encoding="utf-8-sig").encode()
    if sha(data) != expected:
        raise ValueError(f"已交脚本版本变化，请先核对：{path.name}")
    return data


def load_sources():
    expected = {}
    for row in (HERE / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = row.split("  ", 1)
        path = PurePosixPath(name)
        if (path.parts[:1] != ("research",) or ".." in path.parts or
                "\\" in name or ":" in name or path.suffix not in {".py", ".md", ".json"}):
            raise ValueError(name)
        expected[name] = digest
    with zipfile.ZipFile(HERE / "source.zip") as archive:
        if sorted(archive.namelist()) != sorted(expected):
            raise ValueError("源码包与清单不符")
        files = {name: archive.read(name) for name in expected}
    for name, data in files.items():
        if sha(data) != expected[name]:
            raise ValueError(f"校验失败：{name}")
    for name, (folder, digest) in PUBLIC.items():
        files[name] = public_file(folder, Path(name).name, digest)

    # 公共模型和许可直接沿用已交文件；差异采用原文的零基、右开行区间。
    stem = C + "experiment_power_mod97_grokking_mechanism"
    patch = json.loads(files.pop(stem + ".delta.json"))
    raw = public_file("experiment_31_loss_amplitude_grokking",
                      "experiment_power_mod97_raw_mse01.py", patch["base_sha256"])
    lines = raw.decode().splitlines(keepends=True)
    for start, stop, text in reversed(patch["changes"]):
        lines[start:stop] = [text]
    power = "".join(lines).encode()
    if sha(power) != patch["sha256"]:
        raise ValueError("Power 原稿还原失败")
    files[stem + ".py"] = power
    files["launch.py"] = (HERE / "launch.py").read_bytes()
    # 仅限制首次调度长度，保留完整计划、签名、预检和原断点事务。
    scan = files[F + "experiment_4bit_full_curve_scan.py"].decode().splitlines(keepends=True)
    loop = '            for index, target in enumerate(targets):'
    index, = [i for i, line in enumerate(scan) if line.rstrip() == loop]
    scan.insert(index + 1, '                if index == 256:\n'
                           '                    status = "prefix_finished"\n'
                           '                    break\n')
    files[F + "rebuild_prefix.py"] = "".join(scan).encode()
    for name, data in files.items():
        if name.endswith(".py"):
            compile(data, name, "exec")
        elif name.endswith(".json"):
            json.loads(data)
    check_shards(files)
    return files


def check_shards(files):
    base = files[F + "experiment_4bit_full_curve_scan.py"]
    driver = files[F + "_4bit_full_curve_scan_shard_driver.py"].decode()
    combined = sha(base + driver.replace("\r\n", "\n").replace("\r", "\n").encode())
    plan = json.loads(files[F + "4bit_full_curve_shard_plan.json"])
    bounds = [(1, 835), (836, 1414), (1415, 1992)]
    if [(p["start"], p["end"]) for p in plan["parts"]] != bounds:
        raise ValueError("分片区间错误")
    for i, part in enumerate(plan["parts"], 1):
        values = {"SHARD_NUMBER": i, "BASE_FILE_SHA256": sha(base),
                  "SHARD_DRIVER_SHA256": combined, "DEFAULT_ORDER_SHA256": plan["order_sha256"],
                  "CODE_BUILD_SHA256": plan["source_code_build"]}
        tree = ast.parse(files[F + part["file"]])
        actual = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
                  if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
                  and n.targets[0].id in values}
        if values != actual or sha(base) != plan["source_file_sha256"]:
            raise ValueError(f"第 {i} 片构建标识错误")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", nargs="?", type=Path, help="不存在的工作目录；省略只校验")
    dest = parser.parse_args().destination
    files = load_sources()
    print(f"校验通过，含 {sum(p.endswith('.py') for p in files)} 份 Python 源码。")
    if dest is not None:
        dest.mkdir(parents=True, exist_ok=False)
        (dest / "inputs").mkdir()
        for name, data in files.items():
            path = dest / name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as output:
                output.write(data)
        print(f"已展开：{dest}")


if __name__ == "__main__":
    main()
