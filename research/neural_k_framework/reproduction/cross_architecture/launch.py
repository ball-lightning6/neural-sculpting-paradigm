"""在 prepare.py 生成的独立工作目录运行；一次只启动指定阶段。"""

import argparse
from dataclasses import asdict
import hashlib
from importlib import import_module
import io
import json
import os
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
R = ROOT / "research"
F = R / "function_information_conservation"
C = R / "ca_phase_transition"
V3 = R / "architecture_bias_theory_20260915/neural_k_residual_v3"
INPUTS = ROOT / "inputs"
SCAN = "results_4bit_full_curve_scan"


def load(folder, module):
    sys.path.insert(0, str(folder))
    return import_module(module)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def split():
    """宽度扫描只取原切分，不把它标成已完成的宽度训练。"""
    m = load(C, "experiment_capacity_pressure_width_scan")
    cfg = m.build_runtime_config()
    m.validate_config(cfg)
    data = m.make_dataset(cfg, m.build_conditions(cfg))
    ids = {key: data[key] for key in ("train_ids", "monitor_ids", "probe_ids")}
    packed = m.np.concatenate(list(ids.values())).astype("<i8").tobytes()
    if hashlib.sha256(packed).hexdigest() != "8a23bdcb9e9b8912f2f0d4bfb7aa84551aea99c21dda00512092b09238fbee8e":
        raise RuntimeError("切分与原扫描不一致，检查 Python、NumPy 版本。")
    buf = io.BytesIO()
    m.np.savez_compressed(buf, **ids)
    config = {**asdict(cfg), "result_dir": "results_capacity_pressure_width_scan", "split_only": True}
    with zipfile.ZipFile(INPUTS / "results_capacity_pressure_width_scan_package.zip", "x") as z:
        z.writestr("config.json", json.dumps(config))
        z.writestr("dataset_split_ids.npz", buf.getvalue())


def scan(stage):
    prefix = stage == "prefix"
    plan = read(F / "4bit_full_curve_shard_plan.json")
    parent = INPUTS / SCAN
    if prefix:
        if (parent / "shard_manifest.json").exists():
            raise RuntimeError("已经分片，不能退回前缀程序。")
        m = load(F, "rebuild_prefix")
        m.Config.RESULT_DIR = parent
        full = m.make_plan(*m.build_orbits())
        if m.digest([t["function_id"] for t in full["targets"]]) != plan["order_sha256"]:
            raise RuntimeError("全局顺序不符。")
        if m.main()["status"] != "prefix_finished":
            raise RuntimeError("前缀尚未跑完，检查预检、预算和日志后再续跑。")
    cfg = parent / "config.json"
    saved = read(cfg)
    source = ROOT / "4bit_source_config.json"
    if not prefix:
        part = plan["parts"][int(stage[-1]) - 1]
        m = load(F, Path(part["file"]).stem)
        m.Config.RESULT_DIR = parent if stage == "part1" else INPUTS / f"{SCAN}_{stage}"
    targets = saved["plan"]["targets"]
    if (m.digest([t["function_id"] for t in targets]) != plan["order_sha256"]
            or m.digest({k: saved[k] for k in ("config", "plan", "environment")}) != saved["signature"]
            or read(parent / "preflight_gate.json")["reasons"]):
        raise RuntimeError("原扫描顺序、签名或预检不符。")
    for item in targets[:256]:
        folder = parent / "targets" / item["function_hex"] / "first"
        if m.read_completed(folder, saved["signature"]) is None:
            raise RuntimeError(f"前缀未完成：{item['function_hex']}，检查原因后续跑 prefix。")
    if prefix and not source.exists():
        with source.open("xb") as f:
            f.write(cfg.read_bytes())
    if read(source) != saved:
        raise RuntimeError("工作目录的来源配置与第一片不符。")
    if not prefix:
        result = m.main()
        if result["status"] not in ("shard_finished_with_explicit_quality_labels",
                                     "first_pass_finished_recheck_budget_exhausted"):
            raise RuntimeError(f"分片尚未结束：{result['status']}")
        print("首轮完整轨道数（不含部分曲线）：", result["completed_first_pass"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices="e13 e13-open power split pilot60 pilot300 speed smc resume prefix part1 part2 part3 extended e36".split())
    stage = parser.parse_args().stage
    if not (F / "e13_long.json").is_file():
        parser.error("请先用 prepare.py 展开，在新目录中使用展开后的 launch.py。")
    if os.getenv("NSP_SMOKE_TEST") == "1" or not __debug__:
        parser.error("正式重建禁用冒烟模式和 -O。")
    os.chdir(ROOT)
    if stage == "split":
        return split()
    if stage == "e36":
        path = ROOT / "e36/upstream/utils/datasets_utils.py"
        if hashlib.sha256(path.read_bytes()).hexdigest() != "b12903676f9fcb47e43ef5cdce48c46ddbc21ffc042fd90be8714ad5efd3ecab":
            raise RuntimeError("E36 上游文件 SHA-256 不符。")
        for split_name in ("train", "t10k"):
            for kind in ("images-idx3", "labels-idx1"):
                name = f"{split_name}-{kind}-ubyte"
                if not (INPUTS / "MNIST/raw" / name).is_file():
                    raise RuntimeError(f"请先准备 MNIST：{name}")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA，不回退到 CPU 训练。")
    if stage.startswith("e13"):
        m = load(ROOT / "e13", "experiment_and_shortcut_sgd_dynamics")
        for key, value in read(F / "e13_long.json").items():
            if isinstance(value, list):
                value = tuple(value)
            setattr(m.Config, key, value)
        m.Config.RESULT_DIR = ROOT / m.Config.RESULT_DIR
        if stage == "e13":
            m.Config.MAX_STEPS = 127458
            m.Config.RESULT_DIR = ROOT / "results_and_shortcut_sgd_127458"
    elif stage == "power":
        m = load(C, "experiment_power_mod97_grokking_mechanism")
        m.Config.RESULT_DIR = ROOT / "results_power_mod97_grokking_mechanism_n70"
    elif stage.startswith("pilot"):
        suffix = "_60s" if stage == "pilot60" else ""
        m = load(F, "experiment_8bit_random_memory_sampling_pilot" + suffix)
        m.Config.RESULT_DIR = ROOT / "results_8bit_random_memory_sampling_pilot"
        if not suffix and not all((m.Config.RESULT_DIR / f"n{n:03d}/checkpoint.pt").is_file()
                                  for n in m.Config.COUNTS):
            raise RuntimeError("缺少首轮断点，先完成 pilot60。")
    elif stage in ("speed", "smc", "resume"):
        name = {"speed": "output_volume", "smc": "rule_volume", "resume": "mean_mse_resume"}[stage]
        m = load(F, "experiment_cross_architecture_" + name)
        m.Config.OUTPUT_ROOT = ROOT / "tmp"
    elif stage == "extended":
        config = read(V3 / "extended_config.json")
        config["selected"] = {int(k): set(v) for k, v in config["selected"].items()}
        return load(V3, "run").main(config)
    elif stage == "e36":
        m = load(ROOT / "e36", "experiment")
        m.CONFIG["mnist_root"] = str(INPUTS)
    else:
        return scan(stage)
    m.main()


if __name__ == "__main__":
    main()
