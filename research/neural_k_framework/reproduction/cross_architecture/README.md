# 跨架构实验源码补件

范围：`a288875`、`3834fb3` 中 E31、E32、E33、E36、架构估计器，另含 E13 长训切换。只补生成程序、构建片段、协议和小配置。没有历史数据、模型、检查点或实验结果。所有重建均使用新目录，不要把新配置混入旧结果。

## 展开与检查

从仓库根执行（以下为 PowerShell，工作目录可换成任一**不存在**的路径）：

```powershell
$pkg = "research/neural_k_framework/reproduction/cross_architecture"
python -B "$pkg/prepare.py"
python -B "$pkg/prepare.py" ../nk-cross-work
cd ../nk-cross-work
$C = "research/ca_phase_transition"
$F = "research/function_information_conservation"
$A = "research/architecture_bias_theory_20260915"
$V1 = "$A/neural_k_backtest_v1"
$V2 = "$A/neural_k_precision_v2"
$V3 = "$A/neural_k_residual_v3"
$V4 = "$A/neural_k_large_benchmark_v4"
```

第一条 Python 命令只用标准库，核对 [逐文件清单](SHA256SUMS)、公开依赖、还原源码、编译及分片标识，不导入 Torch。第二条展开 [source.zip](source.zip)，同时接回仓库已有的 E13、E36、E37 和 E31 公共代码，并放入 [launch.py](launch.py)。只解压 ZIP 不会完成这些步骤。路径读取已从原下载盘改为工作目录的 `inputs/`。原目录层级用于相对导入及 `__file__` 定位，不要把四代估计器混放。

下文均在新工作目录执行。**除检查、拼接和切分外，命令可能启动长任务**，按需逐条执行，先核对输出、显存、设备和预算。依赖 Python 3.11+、NumPy、SciPy、CUDA 版 PyTorch、匹配的 torchvision、Matplotlib、Pillow；建议 Python 3.13，使用 UTF-8（Windows 可用 `python -X utf8`）。历史配置有 `cuda:0`、`cuda:1` 及默认 CUDA，单卡需在工作副本同步调整设备及设备查询序号，开始后不要换环境。勿启用 `-O`、`NSP_SMOKE_TEST=1` 或覆盖参数。不同实验分开进程，同一断点目录只允许一个写入者。

## E31：训练与幅度

```powershell
python launch.py power
python launch.py split
python "$C/experiment_rule30_bce_raw_mse_local.py"
python "$C/experiment_rule30_bce_raw_mse_polish_local.py"
python "$C/experiment_rule30_mse_half_target_local.py"
python "$C/experiment_rule30_centered_mse_amplitudes_local.py"
python "$C/experiment_rule30_mse_pm01_local.py"
```

- Power 独立运行。包内 `experiment_power_mod97_grokking_mechanism.delta.json` 保存相对 [已交 raw_mse01](../../experiments/experiment_31_loss_amplitude_grokking/experiment_power_mod97_raw_mse01.py) 的项目差异。沿用其模型及许可，不另打包上游库。展开还原完整同名 Python 原稿，SHA-256 为 `eec3631ebd9a6db2799257fdc92c6e70e80369cebffc3cb4402272485929cf7c`。训练比例 70%，种子 0/1/2，稳定 CE 及答案位置方差系数 0.1、1；首次观测测试答案全对即停，不代表后续稳定。另两轮直接使用 E31 已交的 `raw_mse01`、`raw_mse15`。
- Rule30 的 `split` 调用原宽度扫描器建数据，按 train、monitor、probe 顺序校验全部 ID（小端 int64），只写基线所需的 `inputs/results_capacity_pressure_width_scan_package.zip` 两个成员，不跑宽度训练。已有相容原包则放在该处，跳过此步。完整扫描入口是 `$C/experiment_capacity_pressure_width_scan.py`，运行前改工作副本的 `RESULT_DIR`。
- 基线先完成 20,000 步，polish 再保存 5,000 步续训批次。后续复用 `tmp/` 下同一切分、初始权重和两段调度；half 是半幅对照及公共辅助模块，centered 为 ±0.5、±0.25，pm01 为 ±0.1。不要仅拷贝最后一个脚本。

## E32：两轮 pilot

```powershell
python launch.py pilot60
python launch.py pilot300
```

两版分别为 `$F/experiment_8bit_random_memory_sampling_pilot_60s.py`（首轮仅改文件名）与无后缀的原脚本，共用 `experiment_8bit_neural_k_empirical_complexity.py`。每个 n=64、128、192、256 先运行 60 秒，再从同目录各自的 `checkpoint.pt` 续到**累计** 300 秒或 BCE 0.05。续跑更新汇总和包；要保留首轮快照请在两步间另存副本。这是同一嵌套随机数据集的测速，不代替已交的 scaling 矩阵。

## E32：minimax 的完整目录

```powershell
python "$F/experiment_3bit_cross_architecture_complexity_order.py" --device cuda --result-dir inputs/results_3bit_cross_architecture_complexity_order
python launch.py prefix
python launch.py part1
python launch.py part2
python launch.py part3
```

1. 三位使用 [E37 原生成器](../../experiments/experiment_37_measure_robustness/experiment_3bit_cross_architecture_complexity_order.py)，四架构各 40 轨道。它不是下节估计器用的单架构包。
2. 四位历史第一片是**续跑**，不能直接从空目录启动。新增的 `rebuild_prefix.py` 由展开器在原扫描首轮循环中插入第 257 项前停止的条件，保留 1,992 项完整计划、先验、前 17 项预检、断点和签名，不提前做复测。这是重建调度，并非找到了历史一键入口。中断可重跑 `prefix`；若预检或预算失败，先检查日志，不伪造完成标志。
3. `prefix` 核对前 256 项的完成标记、文件哈希和阈值，复制完整配置为工作目录的 `4bit_source_config.json`。第一片在同一 Python、GPU 和原结果目录续跑；二、三片读取该来源配置。已有相容前缀时保留整个 `inputs/results_4bit_full_curve_scan/`，将其中原 `config.json` 同样复制到工作根为 `4bit_source_config.json`，可直接从 `part1` 开始。单有结果 ZIP 不等于有续跑断点。
4. 包中已含主扫描器、`build_4bit_full_curve_scan_shards.py`、`_4bit_full_curve_scan_shard_driver.py`、`4bit_full_curve_shard_plan.json` 及三个独立程序。需要重建源码时，在另一个新工作副本运行 `python "$F/build_4bit_full_curve_scan_shards.py"`。保留主文件原字节；驱动标识按 **SHA256(主源码原始 UTF-8 字节 + 驱动文本归一 LF 后的 UTF-8 字节)** 计算，不是驱动文件单独的哈希。跨平台写出时换行可能不同。

| 入口（均在 $F） | 全局序号，含首尾 | 轨道数 | inputs 下结果目录 |
| --- | ---: | ---: | --- |
| experiment_4bit_full_curve_scan_part1_resume.py | 1 至 835 | 835 | results_4bit_full_curve_scan |
| experiment_4bit_full_curve_scan_part2.py | 836 至 1414 | 579 | results_4bit_full_curve_scan_part2 |
| experiment_4bit_full_curve_scan_part3.py | 1415 至 1992 | 578 | results_4bit_full_curve_scan_part3 |

检查三片 `owned_tasks.csv` 无重叠且并集 1,992 项；顺序哈希 `057b3ecc74ec93b046770ab28b27c4eae961604c7913a9874ce3cf58439d1523`。第一片负责全局先验和校准，检查 `prior_completed.json`、`calibration.json`、`preflight_gate.json`。历史首轮十进制轨道 6819（`0x1AA3`，第 419 项）只有到 0.004 的观测，**0.0025、0.0016、0.001 缺测**。保留缺失上下界，不用复测或重跑值回填历史。重跑不得假定缺失模式相同。

[已交 minimax](../../experiments/experiment_32_random_memory/extension_20261027/README.md) 读取解包目录。将该扩展复制到独立工作区，在其 `config.py` 设 `CATALOGUE_ROOT` 为上述 `inputs` 的绝对路径、`TASK="minimax"`、`ALLOW_FULL_ENUMERATION=True`，再从扩展目录运行 `python run.py`。完整枚举超过 4,300 万状态。若使用历史输入，解开 `results_3bit_cross_architecture_complexity_order_package.zip` 及 `results_4bit_full_curve_scan_part{1,2,3}_package.zip` 到同一根，保留包内目录，不要再套一层或把第一片改名。

## E33：测速、拼接和续跑

```powershell
python launch.py speed
python "$F/build_cross_architecture_rule_volume.py"
python "$F/build_cross_architecture_mean_mse_resume.py"
python launch.py smc
python launch.py resume
```

- `speed` 运行 `experiment_cross_architecture_output_volume.py` 的 benchmark；另有本地浅层测速 `benchmark_cross_architecture_smc_feasibility.py`。5090 测速归档没有源码，不能确认同一字节版本。
- 两条 build 命令可跳过，包内已含完整产物。第一条抽取模型、数据与 Evaluator，拼入 `_cross_architecture_rule_volume_runner.py`；第二条加入 `_cross_architecture_max_bce_quarantine.py`。两份产物去除首尾空白后的 SHA-256 前缀分别为 `e6bafa25adf02194`、`a3fd677e17e68219`。
- `smc` 启动 `experiment_cross_architecture_rule_volume.py`，默认十架构、规则 204/90、16 个训练点、128 粒子、4 副本。原运行器包含 max-BCE，出现包含关系报警；先停原进程并保留 `tmp/` 中完整检查点，再用 `resume` 运行 `experiment_cross_architecture_mean_mse_resume.py`，只续平均 BCE 和原生图像 MSE，保留旧轨迹供审计。历史中断时刻未自动复刻。后续独立逻辑综合仍需 CaDiCaL。

## 架构估计器

保留各代独立目录和原验证闸门。下列是依赖顺序，非批处理队列；只有前一步验证通过且输出齐全才进入下一步。原始参考输入还需上文三份四位分片 ZIP，放在 `inputs/`，使用 `part1_package.zip` 而非前缀扫描的未分片包。

```powershell
python "$F/experiment_3bit_all_function_neural_k_smc.py" --device cuda --result-dir inputs/results_3bit_all_function_neural_k_smc
python "$F/analyze_3bit_gaussian_output_volume.py"
python "$F/analyze_3bit_gaussian_complexity_calibration.py"
python "$F/fit_3bit_formula_for_4bit_transfer.py"
python "$V1/validate_cgf.py"
python "$V1/run_three_bit.py"
python "$V1/analyze_three_bit.py"
python "$V1/run_four_bit.py"
python "$V1/refine_four_bit.py"
python "$F/evaluate_3bit_formula_on_4bit.py"
python "$V1/analyze_four_bit.py"
```

单架构三位扫描产出 `inputs/results_3bit_all_function_neural_k_smc_package.zip`。Gaussian 积分、特征和旧公式拟合生成 `tmp/` 下的 `features.csv`、`three_bit_cross_validation.npz` 和冻结模型。v1 用 `finite_cgf.py`、`memory_safe_cgf.py` 生成预测；三位须 200 个稳定节点且已写 `frozen_three_bit_calibration.json`，再做四位 64 轨道预测与细化。旧迁移程序产生 `external_4bit_predictions_and_reference.csv`，v1 分析产生两张 comparison 表。旧数据为回测参考，不称为盲测。

```powershell
python "$V2/validate.py"
python "$V2/run_pilot.py"
python "$V2/run_full_three.py"
python "$V2/analyze.py"
python "$V3/validate.py"
python "$V3/run.py"
python launch.py extended
python "$V3/analyze.py"
python "$V4/validate.py"
python "$V4/run_benchmark.py"
python "$V4/analyze_benchmark.py"
```

- v2 的高阶积分生成 v4 分析所读 `neural_k_precision_v2/comparison.csv`，不参与方法选择。
- v3 的 `conditional_integral.py` 必须先通过验证。输入为 v1 的 `three_bit_v1/predictions_frozen.json` 与 `four_bit_v1/refined_predictions_frozen.json`。pilot 为 21 节点；extended 是按冻结配置恢复的 `run.main(config)` 调用，未确认历史独立启动文件。三位 105、四位 15555/27030，各取 0.5、0.08、0.001，4 副本各 262144 样本。单次预算 900 秒，到时重复同一条命令，直至两目录各有 `predictions_frozen.json` 和 `manifest.json`。
- v4 先核对 520 个唯一节点和 21 个复用节点，重叠时固定采用 extended。预测阶段不读 SMC 参考；冻结后独立对比。内部筛查失败保留未确认回退，不能当作误差认证。耗时、路径、硬件会影响新产物哈希，不承诺复原旧预测文件字节。

## E36：上游预检

从 [AmitPeleg/generalization 固定版本](https://github.com/AmitPeleg/generalization/blob/74c221cec9ae288534312aa837fa9fe9f44db117/utils/datasets_utils.py) 获取提交 `74c221cec9ae288534312aa837fa9fe9f44db117` 的原始 `utils/datasets_utils.py`，保持原始换行，放到新工作目录的 `e36/upstream/utils/datasets_utils.py`。不随包分发第三方源码。

```powershell
Get-FileHash e36/upstream/utils/datasets_utils.py -Algorithm SHA256
python launch.py e36
```

要求 SHA-256 为 `b12903676f9fcb47e43ef5cdce48c46ddbc21ffc042fd90be8714ad5efd3ecab`。事先按 torchvision 布局准备 `inputs/MNIST/raw/` 的训练、测试图像和标签四个解压文件；原脚本有 `download=True`。入口先验哈希，再调用已交 `experiment.py` 的作者数据选择预检、训练及 SMC。扩展版另按原说明准备 MNIST。

## E13：原始缺口长训

`python launch.py e13` 对已交 [训练脚本](../../experiments/experiment_13_and_shortcut_sgd_intervention/experiment_and_shortcut_sgd_dynamics.py) 应用 `$F/e13_long.json`，只跑 `original_gap_n10`，2048 个种子，初始种子 94000001，宽 64、三层、学习率 0.001、零权衰减、禁用 TF32。固定终点 127458，原程序在 finally 做末次评估并保存，即使不是 500 的倍数。

历史配置实际为 `MAX_STEPS=None`，127458 是停止时记录的步数。要还原无限运行开关，用 `python launch.py e13-open`，手动中断；两种模式输出目录分开，不接入双条件 50000 步或 balanced 单组断点。限定步数是重建便利设置，不是声称历史事先规定了终点。
