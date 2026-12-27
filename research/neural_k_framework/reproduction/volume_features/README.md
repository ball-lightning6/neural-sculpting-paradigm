# 体积曲线与静态特征：54 张公开表的生成程序

对应 `cd64c78`（12 月 17 日，13 张）与 `7f65e17`（12 月 20 日，22 张体积、19 张特征）。表名相对 [static_volume](../../assets/static_volume/) 和 [static_features](../../assets/static_features/)，省略 `.csv`。两个目录各有一张 `geometry`，计算不同。

[源码包](source.zip) 保留各实验的相对目录、CPU 数值积分、整网采样、训练、干预、检验与导出。含 Python、CUDA、C++、头文件、PowerShell 入口和小配置，不含数据集、权重、旧结果、编译产物或运行缓存。[逐文件清单](manifest.csv) 给出路径、字节数、包内 SHA-256 及来源 SHA-256。提取函数时末列指原文件；新整理的 `graph_jobs.json` 两列相同。原本仅参与封存散列的研究笔记替换为 `*.md.sha256` 指纹输入，保留运行前后检查，**新签名不等于历史签名**。没有据此重建盲测时间顺序。

## 准备

在仓库根目录用 PowerShell，解压到框架下**全新的同级目录**，保证 `parents` 引用能找到公开实验。不要把它解压在本 README 旁或覆盖旧工作区。

```powershell
$base = 'research/neural_k_framework'
$src = "$base/reproduction/volume_features"
$run = "$base/volume_run"
python -B -X utf8 "$src/verify.py"
if ($LASTEXITCODE -ne 0 -or (Test-Path $run)) { throw '请检查清单或改用空的新目录' }
python -B -m zipfile -e "$src/source.zip" $run
Set-Location $run
```

下文每个目录中按箭头顺序**分别启动新进程**，例如进入 `shared_geometry_20261217` 后 `python -B -E -s -X utf8 toy_cancellation.py`，再到 `equilibrium_end_20261217` 执行 `python -B -E -s -X utf8 cap.py`。不要把所有目录同时加入 PYTHONPATH（有同名 `common`、`lab`、`score`），不要用 `-O`。若未注明，入口名带 `.py`；有些无参命令也会运行长实验。写出通常用独占创建、锁或跳过已有分片，重来请另开目录。

- 历史环境：Windows、CPython 3.13、NumPy 2.4.1、SciPy 1.17.1、threadpoolctl，部分 CPU 实验也用 PyTorch。原 C++ 动态编译需要 setuptools 和 MSVC/Windows SDK。在实验目录运行，按需预建 `build`。不随包分发库。
- GPU：原 PyTorch 2.11.0+cu130，部分依赖 `torch.cuda._compile_kernel`。沿用仓库 `research/gpu_startup_diagnostic_20261114` 的启动器、只读温度接口及其环境准备，不能假定另一台机器有相同的已校验缓存。GPU1 组用 `run_gpu.ps1` 加脚本路径及参数；GPU0 组用所列 PS1 或同等受保护启动器。原机器 UUID 改为从进程环境 `VOLUME_GPU1_UUID`、`VOLUME_GPU0_UUID` 读取完整 `GPU-…`，相关评分时也需保留。GPU0 入口还要使 `CUDA_VISIBLE_DEVICES` 与该值一致。原设备序号、PCI、功率、温控和 STOP 等限制仍适用；须先按 [研究约定](../../../AGENTS.md) 核对并适配本机，不能直接跨机照跑或跳过守护。不要同时开多个队列。原 float32 移动核、float64 积分和双精度对照分开保留。
- 只用了 `optimizer_norm_20261214/train_compare.py` 的守护部分、`overnight_20261216/device.py` 的设备工具、`bridge_queries_20261216/geometry.py` 的 `convex` 求解器，以及历史四位审计的 `audit()` 段；未附这些目录的其他研究。

## 上游输入

1. 四位全表：用 `research/function_information_conservation/` 下的 `experiment_4bit_full_curve_scan.py` 和 `build_4bit_full_curve_scan_shards.py` 及其分片驱动生成三份分片（第 1 片是接续版本，需首段运行状态）。将 `results_4bit_full_curve_scan_part{1,2,3}_package.zip` 放入解压根的 `inputs/`，执行 `python -B -X utf8 inputs/audit.py` 生成 `inputs/data.npz`。需 1992 类、16 档、8 池和原轨道、先验、签名、逐任务 summary、`first/levels.csv` 与 `replica_volume_curve.csv`。旧档不含 .pt；原有未完成末档、警告与 `0x1AA3` 特例保留。单份汇总 CSV 不够，新扫描若终止条件、缺尾或分片结构不同，旧断言可能拒绝。
2. 三位旧锚点：用 [E33](../../experiments/experiment_33_cross_architecture/) 的 `cross_architecture_rule_volume_runner.py` 与 `reproduction/cross_architecture` 的历史全轨道入口生成旧架构记录。按 `cross_head_transfer_20261215/score.py:older` 放到 `inputs/results_3bit_cross_architecture_complexity_order/architectures/{tanh_w16_d1,relu_w16_d1}/`，各含 `representative_volume_curves.csv` 和 `targets/*/replica_volume_curve.csv`，8 池。需同一代表规则编号、输入编码和阈值；本包不重复附早期扫描器。
3. MNIST：使用原版训练和测试 IDX 四个 gzip，按 `mnist_bridge_20261216/common.py:DATA` 放在仓库 `neural_processor/neural_cpu_v3/assets/mnist_dataset/`。用 `research/mnist1000_threshold_calibration_20261118/train_calibration.py:load_data` 生成该实验 `results/frozen_train_validation.npz`、`data_manifest.json`。`common.py` 校验冻结文件散列、分层和归一化；请勿换成随机子集。
4. 宽度和半径读取[已公开几何表](../../supplementary/updates_20261106/geometry/)：`dec13_width.csv` 对应 [E38](../../experiments/experiment_38_width_depth_volume/) 的 `experiment_4bit_smc_width_depth.py`；`radial_curves.csv` 和 `dec13_gain.csv` 上游为 `research/radial_mixture_diagnostic_20261101/experiment.py` 的 R72 记录及另组 `reproduction/analysis` 重打分。这里直接消费公开表。

## 12 月 17 日：体积

| 公开表 | 目录、实际入口与依赖 |
|---|---|
| freeze | `fourbit_representation_20261214`：`history.py` 生成 `old.npz` → GPU1 `sample.py` 两批（见下）→ `features.py check main` → `freeze.py check main` → `analysis.py check main`。`core.py` 调 `move.cu`，保存父索引，按祖先计算 CKA；导出从 `by_class.csv` 恢复整数并截有效数字。 |
| geometry、depth | `cross_head_transfer_20261215`：GPU1 `geometry.py pilot base` → `geometry.py repeat` → CPU `symmetry.py`、`seal.py` → GPU1 `direct.py`、`stress.py` → CPU `score.py`（旧两架构取上游 2）→ GPU1 `cell_check.py`、`cell_panel.py`、`deep_test.py` → CPU `deep_score.py` → GPU1 `shared_test.py` → CPU `shared_score.py`。含 `bce.cu`、`one_cell.cu` 及相邻 `tanh2_tilt_20261215/hard.cu`。 |
| balance、interventions、reciprocal | `pressure_graph_20261216`：GPU1 `engine.py base 32 0` → `engine.py base 96 32 fork_leaky fork_tanh skip_leaky skip_tanh loop_leaky loop_tanh` → CPU `metrics.py` 封存 → GPU1 `engine.py direct 128 0` → CPU `score.py` → GPU1 `control.py`、`reverse.py`。 |
| directions、forecast | `pressure_spectrum_20261216`：先跑下述 `datasets.py`，再 `study.py` → GPU1 `sampler.py` A 批、`lift.py` → CPU `forecast.py` 封存 → GPU1 B、C 批和 `sgd.py` → CPU `score.py`。用四位和 `width_budget_20261216` 的两个 `move.cu`。方向表二次筛选 `one` 前六题。 |
| caps、window | `shared_geometry_20261217/toy_cancellation.py` → `equilibrium_end_20261217/cap.py`，后者调用 `mixture.py` 求积并核对 `toy_split.csv`。 |
| reuse | 先生成下述四位和五位权重、Gram，再在 `feature_reuse_20261216` 跑 `predict.py` → `score.py` → `bit_probe.py`，导出 `src=xor`。 |
| digit_pairs、mnist | 下述 MNIST 链。`details.py` 生成 `deltas.npz`；按 10 类每类 50 行计算成对块均值。`mnist` 合并 `geometry.csv`、`increments.csv` 和追加的 `motion.csv`。 |

四位两批参数与包内 `main/plan.json`、`check/plan.json` 一致，不能使用默认值：

```text
sample.py main --parts 256 --pools 4 --sweeps 16 --extra 64 --size 40 --seed 2026129500
sample.py check --parts 512 --pools 4 --sweeps 16 --extra 64 --size 32 --seed 2026123800
```

`sampler.py` 的每个作业是单个 `面板:阶段:架构` 参数。A 批如下，B 批把 `:a:` 换为 `:b:`，C 批仅 `full:c:one full:c:fan-16 partial:c:one partial:c:fan-16`。

```text
sampler.py full:a:one full:a:fan-12 full:a:fan-16 full:a:fan-25 partial:a:one partial:a:fan-16 dup:a:one dup:a:repeat
```

复用的四位输入：`train_filter_20261215/datasets.py` → GPU1 `filter_smc.py pilot case repeat`、`probe.py` → `conditional_coordination_20261215/collect.py archive n1`。五位输入：`fivebit_falsification_20261215/forecast5.py`、`seal.py` → GPU1 `smc5.py pilot base repeat check`（`joint.cu`）→ `legacy_formula_comparison_20261215/cgf5.py 17` → `trevisan_20261216/check_gram.py`。

MNIST 主链在 `mnist_bridge_20261216`：`common.py` → GPU1 `gpu.py`、`hmc.py`、`static_run.py`、`bridge.py` → CPU `prior.py` → GPU1 `response.py` → CPU `seal.py` → GPU1 `train.py`、`measure.py` → CPU `compare.py`、`details.py`、`increment.py`。置乱对照另跑 GPU1 `control.py pilot`、`control.py hmc 154000 .0155`、`control.py train`，再 `control_eval.py`。`mnist_norm_20261216` 依次 GPU1 `motion.py normal nomom fullmom full`、`motion.py gentle large`、`validation.py`，CPU `score_motion.py`。后面的特征实验还会读取这些链、初始化、置乱索引和动量分支。

## 12 月 20 日：体积

| 公开表 | 生成顺序（代码目录相对解压根） |
|---|---|
| duels、pairing | `duel_depth_20261217`：`duel.py` → `volume.py --out static --workers 4 --n 128 --pilot 80 --pools 4 --moves 2 --extra 5` → `bridge.py` → `bridge.py --out bridge_early --jobs par21,maj21,par31,maj31,par11,maj11 --seed 24835100 --attach .1 --pools 2 --ramp 20 --workers 3` → `train.py` → `full.py` → `verify.py` → `compare.py`。保留直达、桥接与整表不一致的记录。 |
| order、completions | `rank_stability_20261218/four.py`，读四位 `inputs/data.npz` 与冻结复采的 `all_nodes.csv`。 |
| reserves | `four_bit_check_20261219`：四位冻结主批与复核批后，`anchor.py`、`anchor.py 7`、`lock_main.py`、`paired.py 7`、`score.py` → 下述 GPU0 校准与留出 → `pooled.py`。 |
| cnn、cnn_steps、cnn_integral | `cnn1d_close_20261220`：`predict.py --record` → `sample.py A 4`、`sample.py B 4` → `mechanism.py --record` → `sample.py direct 4`、`sample.py strong 5` → `check.py --record`。`cnn.cpp` 直接包含相邻组的 `graph.hpp`、`partial_sample.cpp`。 |
| groups | `cross_mechanism_20261220`：`tanh_field.py` → `smooth_plan.py` → `smooth_mc.py base`。 |
| response | 同目录，`ledger_all.py 5 10:0:0 14:10:0 18:14:0` → `ledger_score.py`，需四位旧全表。 |
| sharing、sharing_nodes | 同目录，`cell_grid.py main` → `cell_extra.py` → `cell_sample.py pilot` → `cell_batch.py main 6` → `cell_score.py main`，底层 `cell_sampler.cpp`。 |
| budgets | 同目录，`budget_plan.py main 4` → `intervene_pred.py` → `intervene_run.py main 5 2 3 4` → `intervene_score.py main 2 3 4`。需要 `overnight_exponent_20261220/thermal.py` 的 `heat/*t_*_2_A.npz` 热链起点；三个干预核均附。 |
| transport | 同目录，`partial_field.py` → `probe_pred.py` → `probe_fresh.py 3` → `probe_score.py`。`probe_fresh.cpp` 独立生成表征测量。 |
| five | `overnight_exponent_20261220`：`five_predict.py A 8 4` 封存 77 项 → `five_verify.py A 8 4`。预报和测量分别用 `five_body.cpp`、`five_full.cpp`，共享 `five_core.hpp`。 |
| stress、normalization | `exponent_stress_20261220`：`archive.py --record` 依赖下述跨图批、five、response 及四位局部响应；`rms.py --record` 单独求归一化对照。 |
| resources、margins | `resource_shape_20261220`：取得下述 `fee_local_data.csv` 和 `tpaths` 后，`shape.py` → `score.py --record`、`account.py --record`。 |
| radii、width、equivalent | 同目录，上游输入 4 → `radius.py --record`；`prior.py --record` → `moment.py --record` → `repeat.py --record`。 |

**留出实验。** 对 `s=100,125`，`fresh_first.py 1,s,0x8000,0,1,3000` 取批号 0，`fresh.py 1,s,0x8000,1,7,3000` 取 1 至 7（把 s 换成数值）。`calibrate.py 1`、`curvature.py pre 1` 后 `fresh.py 1,s,0x8000,8,8,3000`，再 `validate.py 1`、`point_compare.py 1`、`curvature.py post 1`、`gate.py`。通过门槛后分别对 `d=2,3`，每个尺度先 `block_gpu.py d,s,pilot`、`block_gpu.py d,s,cal`，汇合后 `blocks_check.py cal d`、`curvature.py pre d`；再各尺度 `block_gpu.py d,s,test`，汇合后 `blocks_check.py test d`、`point_compare.py d`、`curvature.py post d`。深度 3 改用 `curvature_v2.py`。含 `sphere.cu`、`block_screen.cu` 与 CPU 角度积分。仅 `fresh*`、`block_gpu` 使用 GPU0。

**跨图批。** 在 `overnight_exponent_20261220` 内，`graph_jobs.json` 按历史分片文件名还原架构、规则和预算，链数按样本头抽核设置，工作线程数可改。PowerShell 顺序如下；两种球面实现有重复项，`meter_score.py` 按原逻辑后者优先。

```powershell
$q = Get-Content -Raw graph_jobs.json | ConvertFrom-Json
python graph_min.py A 4 $q.'graph_min.py'
python gauge.py A
python graph_lab.py 4 $q.'graph_lab.py'
python graph_score.py A
python graph_meter.py 4 $q.'graph_meter.py'
python graph_rot.py 4 $q.'graph_rot.py'
python meter_score.py S S
```

**四位局部响应的额外档案。** `overnight_exponent_20261220` 的 `optimize.py`、`atom_pure.py`、`atom_round.py`、`integer_make.py`、`integer_proof.py`、`replica.py` 提供起点构造和核验；`tanh_path.py A 6 4` → `tanh_score.py A` 生成 `tpaths/*_A.npz` 和 `tanh_trajectory_A.csv`。`hidden_hmc.py` → `hidden_head.py` → `head_score.py A main` 生成 `head_rows_A_main.csv` 等，另有 B/extra 组。`xor_exchange_20261215/exchange.py main check dense` 提供旧对照。再回到 `cross_mechanism_20261220`，`account.py`、`ledger_all.py 3 20:14:2`、`ledger_score.py 20 2`、`fee_all.py 5 14:0 18:0 20:2`、`fee_arch.py 3 18:0 20:2`、`fee_arch_score.py`、`fee_local.py`。

## 12 月 20 日：特征

| 公开表 | 目录与入口 |
|---|---|
| tasks、heads、ablation、routes、drift | `static_feature_pilot_20261220`：`five.py`、`measure5.py` → GPU0 `.\gpu.ps1 check`、`.\gpu.ps1 sample pool 0 12`、`.\gpu.ps1 sample chain 0 12` → `forecast5.py freeze`、`effects5.py`、`routes5.py static`、`stationary5.py`、`head_sets.py static`、`score5.py plan` → `.\gpu.ps1 fit` → `score5.py score`、`routes5.py training`、`head_sets.py training`。`run0.py` 调用 `engine0.py`、`sample0.py`、`fit0.py` 和 `compute.cu`。 |
| swap、exact、twins、twins_flip | 同目录：`phase5.py static` → `phase5.py real` → `twins.py`、`switch.py forecast` → GPU0 `.\gpu7.ps1`（`hold_gpu.py`）→ `switch.py score`、`swap_audit.py`。 |
| geometry、counts、offsets、permutation、usefulness | 先按上文完成 MNIST 主链与置乱对照，在 `static_feature_pilot_20261220` 执行 `digits.py static`、`digits.py train`、`digit_control.py`、`digit_score.py`、`digit_joint.py`。转 `mnist_feature_stats_20261220`：`forecast.py` → GPU0 `.\gpu.ps1 train`（`train0.py`）→ `maps.py old`、`comparison.py old`、`tests.py old` → `maps.py fresh`、`comparison.py fresh`、`tests.py fresh` → `quality.py`、`utility.py`。 |
| branches、effects、breakdown、votes、pressure | `mnist_feature_path_20261220`：GPU0 `.\gpu.ps1 run`、`.\momentum.ps1 run`（`forks.py`、`momentum.py`）→ `observe.py`、`replay.py`、`actual.py`、`summary.py main`、`axes.py static`、`movement.py`、`pressure_axes.py`、`moment_metrics.py`、`summary.py all`、`precision.py`、`axes.py fit`、`vote.py`、`scatter.py`。 |

## 导出与限制

从解压根运行 `python -B -X utf8 export_volume_site.py` 和 `python -B -X utf8 site_qa_20261220/export.py`，分别投出 13、41 张表。只写 `rebuilt/assets/static_volume/`、`rebuilt/assets/static_features/` 和 `rebuilt/sources.json`，不写网站。导出程序中的筛选、列名、合并和断言是最终口径，新实验若不满足历史行数或计数，不应为通过断言改写数据。

已用旧中间文件在内存核对 54 张公开 CSV 的行序、列名与各字段，第二批 44 个输入 SHA-256 一致。`verify.py` 仅做完整性、Python 编译及本地 include 核对。未重跑训练、采样或 MSVC 构建。上面是源码和历史执行顺序，不是一键复现实验：尤其是四位首片续跑状态、三位全轨道档案、旧优化起点 `min3.npz`、`four_refined_solutions.npz`、`finished/`、`extra_witness/`、`heat/` 及隐藏积分补批，未逐项从空目录还原。部分脚本还有历史质量门槛、命名、哈希与跨机数值限制；新生成的观测不能冒充原始档案。

