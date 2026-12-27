# 11 月生成程序补遗

对应 `74e4044` 和 `a5c9feb`。本目录补训练、采样、划分及实际使用的依赖，不替换旧证据包、表、权重或网页。先区分**重跑**和**复核旧数字**：只有原始轨迹、断点、数据指纹和统计口径一致时，才能做后一种判断。这里没有重跑长实验。

- [source.zip](source.zip)：白名单，解包后保留 `research/项目名/...`。跨架构用 `source_snapshot_v2`，径向用独立 `frozen/`，两者的采样器不同。旧 duel 脚本只取实际调用的训练内核，去掉内嵌成本表；未附第三方源码、数据集、结果、权重、缓存或运行日志。
- [MANIFEST.tsv](MANIFEST.tsv)：每个成员的字节数、发布 SHA256、来源及原文件 SHA256；两列哈希不同表示提取或适配过。空原哈希表示由多个来源摘取配置或新增辅助脚本。原文件哈希不是对历史运行的认证。不要把新源码混入旧断点目录。

## 使用约定

用 Python 3.11+（历史部分环境为 3.13、PyTorch 2.11）、NumPy、PyTorch、对应的 torchvision、Matplotlib；E31 另见包内 requirements.txt，交互显示可用 IPython。部分脚本依赖 Windows 的 msvcrt、WinDLL、CUDA Graph 和第二张 CUDA 卡。以下为重建说明，长任务须另行确认设备和预算，不会随解包启动。

```powershell
python -m zipfile -t source.zip
python -m zipfile -e source.zip november-new
cd november-new
```

始终选**新的空目录**。下文 `R` 表示解包后的 `research`，`inputs` 与它平级；脚本写法 `目录/脚本.py 参数` 表示从解包根执行 `python research/目录/脚本.py 参数`。同一行后续省略目录的脚本均属该目录，依次单独执行。原仓库路径另以“仓库”标明。数据校验失败应检查输入与库版本，不能用其他划分冒充原实验。仅加载自己生成或可信的权重与断点。

**本机保护**：原本受守护的 E37、E39、E40 默认仍需本机检查。由操作者核实物理 GPU1、PCI 06、220 W 及空闲情况，设置 `NOVEMBER_GPU_UUID` 为其含 GPU- 前缀的实际 UUID；只读 NVAPI 限已核验的 Windows RTX 3080。长队列从下列守护入口启动，子进程使用当前解释器。绝不自动删除 STOP 或锁，不要求预建 STOP，已有 STOP 表示暂停。未设守护的旧训练器不要用来绕开本机运行限制。

**其他设备**：仅在另有独立保护的外部机器上，可显式设置 `$env:NOVEMBER_EXTERNAL_GPU="1"`，直接运行下列 paced_entry / extend_001，或运行错标与伪标签脚本，跳过专用传感器及本机身份检查；无温度历史不作为测量结果。仍保留冷却、停止和断点逻辑。这不改变卡号，单卡机需自行统一调整 cuda:1、设备序号及双卡断言；E31、E36 及 E39 的 5090 队列默认 cuda:0，后者另有 required_gpu_name。可单独设 `NOVEMBER_NO_TIMEOUT=1` 放宽跨架构正式运行、径向与范数对、宽 CNN、Copy SGD、两档惩罚程序、E36 静态队列、MNIST 长队列的墙钟预算；保护超时、层数、步数和校验仍保留。不要对现有队列改开关或自动续跑。

## 11 月 7 日

1. **XOR 与四样本**。先按仓库 [cross_architecture](../cross_architecture/) 的 E32 三个完整分片入口重建全曲线包，放到 `inputs/results_4bit_full_curve_scan_part{1,2,3}_package.zip`。第一包内根名为 `results_4bit_full_curve_scan/`，后两包分别加 `_part2`、`_part3`。须有完整轨道映射、先验计数和各池表。运行 `xor_face_agreement_20261104/catalogue.py`、`train.py`、`zero_face/run.py`、`review.py`、`compare_faces.py`；再运行 `four_sample_shortcuts_20261104/census.py`、`optimizer_probe.py`、`audit.py`。读取器只走四位分支。无旧 SOURCE_AUDIT 时在新 CATALOGUE.json 记录实际来源，普查仍与之核对。部分历史断言依赖完整度和候选排序。
2. **宽 CNN 时间系综**。按下文准备 MNIST。运行 `wide_cnn_time_ensemble_20261101/prepare_data.py`，用原模型的 prepare_case 重建两个 32 样本条件并核对数组哈希。运行 `launch.py experiment --steps 8192 --seeds 16`，完成后 `launch.py extend`。历史自适应测速入口为 `launch.py run_suite`，另用新目录；若自动选择的步数不是 8192，不能接上述续训。PLAN 只保留所需配置、数组与初值指纹及包内模型来源。
3. **跨架构与末层**。运行 `cross_architecture_contraction_20261101/run_suite.py validate --out research/cross_architecture_contraction_20261101/checks_v3`，通过后 `run_suite.py run`，必要时同命令续跑，附加预算用 `refine_remaining.py`。保留 results_v2 的 manifest 和 main_x1 断点。运行 `slt_local_probe_20261101/readout_identity.py`。局部探针另需从 PyPI 获取官方 `devinterp-1.3.2-py3-none-any.whl`，运行 `prepare_runtime.py <本地wheel路径>` 离线校验 SHA256 后解包，再运行 `experiment_v2_snapshot.py run --out research/slt_local_probe_20261101/results_v2`。v1 另用独立输出路径。
4. **径向 SMC**。运行 `radial_mixture_diagnostic_20261101/experiment.py verify`、`experiment.py run`。增强复核：`experiment.py run --out research/radial_mixture_diagnostic_20261101/results_v2_enhanced --particles 1536 --sweeps 32 --seed 2026110199 --rules parity2 parity4 --methods gaussian annulus_0_72 annulus_72_80 annulus_80_88 annulus_88_inf sphere72`。使用各条件的 node 文件。重加权算法见仓库 [radial_reweighting.py](../../supplementary/updates_20261106/geometry/radial_reweighting.py)；原来的一次性命令未确认。其公开模式复核旧表，源模式另受原始文件哈希及目录布局限制。旧 9 月比较数据未打包，不要直接跑含 historical 的 all 模式。
5. **Copy 幅度**。先运行 `neural_k_framework/experiments/experiment_31_loss_amplitude_grokking/experiment_4bit_copy_small_target_local.py`（原 CPU float64 Adam，非小样），在解包根 tmp 生成 results.npz。再运行 `copy_mse_amplitude_sgd_20261103/run.py --stage verify`、`run.py --stage all`、`analyze.py`。
6. **Rule30 四档**。运行 `ca_phase_transition/prepare_width_input.py` 只重建旧配置和划分；也可将完整宽度扫描产出的同名包放到 inputs，二选一。运行 `ca_phase_transition/experiment_rule30_bce_raw_mse_local.py` 得到 layout 和初末权重，然后分别执行 `rule30_high_norm_penalty_20261103/run.py` 和 `rule30_low_norm_penalty_20261103/run.py`，各自完成后执行各自的 `analyze.py`，最后高范数目录 `compare.py`。600、750、900、1200 档的预测在 PREDICTIONS.npz。另有仓库原 [Mod3 包](../../assets/mod3_reproduction/original_sources.zip) 和 [宽度扫描](../../assets/rule30_width/train_width_scan.py)。

## 11 月 23 日

- **E16、E33**：`rule110_intermediate_hint_20261112/experiment.py --final-steps 6 --hint-steps 3`；`architecture_bias_bits_demo_20261111/worker.py` 读取 runs/queue.json 的验证、搜索及确认网格，完成后 `addition_layouts.py --mode all`。worker 相对路径以解包根为准，空闲后自行退出。
- **E31**：`mod97_same_quotient_20261119/experiment.py --device cuda:0`，含 viewer、混合题生成、训练和导出。旧 Power 对照可在该目录运行 `python legacy_power.py`。历史比较 `analyze_results_20261119.py` 要求同目录两个旧 ZIP、匹配轨迹和第 23327 步暂停状态；新跑完整训练不会满足它。原历史基线若用于旧分析，可从仓库 [11 月原快照](../../supplementary/updates_20261123/sources.zip) 单独取同路径 historical_baseline.json，不要整包覆盖。
- **E36**：`smc_scale_suite_20261023/static_prediction.py` 在 results_static 产生 SMC、SGD 预测，预算中断时续跑同一入口。确认三种等分各三个数据种子均到 BCE 0.003，各有四池及一组 SGD。运行 `smc_dual_5090_20261024/notebook_export_review.py` 导出含 cv/original_static 的轻量 ZIP，再运行仓库 [recompute_seed_baseline.py](../../supplementary/updates_20261123/recompute_seed_baseline.py) `<生成的ZIP> --output <新目录>`。该脚本含原数字断言，不保证新采样通过。
- **E37**：全表使用上面的 E32 三包和跨架构 results_v2，依次运行 `norm_response_reanalysis_20261115/analyze.py`、`refine.py`。无旧审计元数据时使用各包 orbit_status 和 first/summary 恢复轨道大小、首轮质量；原统计要求 1992 个代表中 1991 个完整。独立范数对用 `norm_pair_smc_20261115/guard_resilient.py`（外部模式直接 `paced_entry.py`），含 runs/followup_plan.json 的增强批次，之后 `analyze.py`、`diagnose_mixture.py`。
- **E40**：`rule30_pseudolabel_20261120/experiment.py` 粗扫，`run_refined.py` 细扫与正式训练；再跑 `rule30_pseudolabel_filter_20261120/experiment.py` 四分支筛除。两目录各有 analyze.py。宽度、CUDA Graph、训练与只读温控模块保持导入相对路径。

## MNIST 与 E39

从官方 MNIST 准备四个未压缩 IDX：train-images-idx3-ubyte、train-labels-idx1-ubyte、t10k-images-idx3-ubyte、t10k-labels-idx1-ubyte。宽 CNN 和 E36 放在 `R/smc_scale_suite_20261023/data/MNIST/raw/`；E39 放在 `R/overfitting_related_research/_smoke_mnist_dataset/MNIST/raw/`。可指向同一只读数据。不得重排样本。

1. **干净组**：`mnist10_tiny_smc_20261114/prepare_ids.py` 按原种子生成 500 张和 2000 张的嵌套划分及 data.json，不训练。长队列用 `guarded_queue.py`（外部为 `paced_entry.py`），生成 SGD、Adam 和双池 CE 0.03。两池停止并有有效断点后运行 `extend_001.py --prepare` 再启动守护，它将选择扩展入口（外部直接 `extend_001.py`），到 0.01 后运行 `summarize_2000.py`、`compare_loss_shells.py`。
2. **错标训练**：只需上一步 prepare_ids。运行 `mnist_counterlabel_volume_20261116/prepare.py` 生成 2000+500，默认不取父池；只有需要导出已完成的 0.03 父池才加 `--parent`。同目录运行 `fit_check/compare_labels.py`（Adam 8000 步）、`fit_check/compare_sgd.py`（batch 250、3000 epoch）和独立 `fit_check/train_fit.py`。训练实现已找回，未逐字节认证当年运行版。
3. **四组静态体积**：接 prepare.py，运行 `mnist1000_threshold_calibration_20261118/prepare_split.py` 和 `mnist_counterlabel_volume_20261116/smc1000_eps01_overnight_20261118/prepare_assets.py`。保留原冻结文件哈希检查；若压缩库不同导致 NPZ 字节变化，要先独立核对数组，不能直接跳过断言。随后从解包根执行：

```powershell
python -c "from research.mnist_counterlabel_volume_20261116.smc1000_eps01_overnight_20261118 import run; run({'max_rounds': 1})"
```

这是限制轮数的真实队列，仍是大任务。完整计划默认 `run()`，没有硬截止，需主动监控。四组为 1000 真、追加 50 真、追加 50 错、删 50 真再加 50 错。逐样本 CE 见各池 per_sample.csv。未验证长跑、所有断点可续性、数值重现或跨硬件一致性。
