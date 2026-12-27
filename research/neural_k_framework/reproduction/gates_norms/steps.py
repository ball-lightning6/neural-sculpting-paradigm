"""列出或按阶段运行解压后的原始实验。无参数只校验源码，不做计算。"""
import argparse
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
A = "atg_mechanism_20261221"
G = "dlgn_bias_20261221"
S = "sgd_hitting_time_proxy_20261026"
F = "fourbit_representation_20261214"
N = "optimizer_norm_20261214"
C = "global_sigma_20261214"
R = "ratio_to_radius_20261214"
M = "forward_measure_20261214"


def jobs(folder, *commands):
    return [(folder, *cmd.split()) for cmd in commands]


fresh = [f"{tag}{i}" for tag in ("freshfree", "fresh") for i in range(4)]
STAGES = {
    "pairs": jobs(A, "blocking check", "partners test", "partners binary",
                  "cycle_lock test", "cycle_lock run", "review_pairs"),
    "coord": jobs(A, "matrix_geometry", "tie_forecast run", "cross_tie", "verify_prior",
                  "angle_check", *("run_matrix " + m for m in ("A", "B", "unfold", "sphere", "direct", "narrow")),
                  *(f"tie_test {j} {mode}" for j in (1, 2) for mode in ("A", "B")),
                  "run_strength 0", "run_strength 1", "run_strength 2", "review_coord",
                  "cross_full A", "cross_full B", "review_match"),
    "mix": jobs(A, "support_check", "support_measure A", "support_measure B",
                "support_target first", "support_target switch", "run_support_alt D",
                "run_support_alt tail14", "run_support_alt other", "address_space base",
                "address_space tail", "repair_tail", "weight_audit run", "joint_audit a",
                "joint_audit b", "switch_replay", "review_support"),
    "edge": jobs(A, "fixed_budget ang", "fixed_budget coef", "radius_box run",
                 "radius_review", "radius_edge run", "edge_gain run", "review_replays"),
    "swap": jobs(A, "sensor_check", "run_sensor first", "run_sensor second", "run_free share",
                 "run_free separate", "free_cover share", "free_cover separate",
                 "cover_complement", "review_free", "raw_sensor run", "swap_scales run",
                 "balance_replay", "review_swaps", "unit_swap run", "review_unit"),
    "gates": jobs(G, "hard", "five_bound", "integral gauss", "integral exp", "integral panel",
                  "revisit", "votes share", "votes split", "vote_results"),
    "cpu_windows": jobs(G, "summarize --cpu"),
    "full_windows": jobs(G, "raw_gate run", "summarize"),
    "orbits": jobs("inputs", "audit"),
    "retest": jobs(F, "history", "sample main --parts 256 --pools 4 --sweeps 16 --extra 64 --size 40 --seed 2026129500",
                   "features main", "freeze main", "analysis main"),
    "rules": jobs(G, "systems"),
    "sgd": jobs(S, "prepare", "train"),
    "optimizers": jobs(N, *("train_compare " + m for m in ("gd", "adam", "small", "stp", "alt", "shape")),
                       "analyse"),
    "factors": jobs("optimizer_factors_20261214", "factors depth", "factors rates"),
    "sigma": jobs(C, "plan", "uniform calibration", "fit", "uniform test", "heldout"),
    "init": jobs("init_retention_20261214", "retention", "check"),
    "layers": jobs("direct_layer_ratio_20261214", "train_pair") + jobs(
        M, "forward_smc original candidate", "repeat", "evaluate", "audit"),
    "external": jobs("axis_path_20261214", "random_panel"),
    "radius": jobs(R, "design",
                   *("sample " + tag for tag in ["calibration", "free", "locked", "repeat",
                                                 "same", "wide", "uncond", "low", "base", "high", *fresh]),
                   *("supplement " + tag for tag in ["specific", "samewide", "slices", "slices0", "small", "small0"]),
                   "transfer", "audit", "analysis"),
}
GPU = {"full_windows", "retest", "sgd", "optimizers", "factors", "sigma", "init", "layers", "external", "radius"}


def check():
    with (HERE / "sources.tsv").open(encoding="utf8") as stream:
        entries = list(csv.reader(stream, delimiter="\t"))[1:]
    with zipfile.ZipFile(HERE / "source.zip") as archive:
        if sorted(archive.namelist()) != sorted(row[0] for row in entries):
            raise ValueError("源码清单不一致")
        for name, size, digest in entries:
            data = archive.read(name)
            if len(data) != int(size) or sha256(data).hexdigest() != digest:
                raise ValueError(name)
            if name.endswith(".py"):
                compile(data, name, "exec")
        for steps in STAGES.values():
            for folder, script, *_ in steps:
                archive.getinfo(f"{folder}/{script}.py")
    print(f"源码验证通过：{len(entries)} 个文件，{len(STAGES)} 个阶段。")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", nargs="?", choices=STAGES)
    cli.add_argument("--work", type=Path, help="解压后的根目录；不传则只列命令")
    cli.add_argument("--gpu", action="store_true", help="已核对显卡、总线与温控，允许在本阶段使用 CUDA")
    args = cli.parse_args()
    check()
    if not args.stage:
        print("阶段：", *STAGES)
        return
    if args.work and args.stage in GPU and not args.gpu:
        cli.error("此阶段包含 GPU 实验，执行需要 --gpu")
    for folder, script, *opts in STAGES[args.stage]:
        cmd = ["-B", "-E", "-s", "-X", "utf8", f"{folder}/{script}.py", *opts]
        print("python", *cmd, flush=True)
        if args.work:
            if any((d / flag).exists() for d in (args.work, args.work / folder)
                   for flag in ("STOP", "RUNNING.lock")):
                raise RuntimeError("存在 STOP 或 RUNNING.lock")
            subprocess.run([sys.executable, *cmd], cwd=args.work, check=True)


if __name__ == "__main__":
    main()
