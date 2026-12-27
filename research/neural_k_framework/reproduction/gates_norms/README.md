# 逻辑门、协同积分、范数与测度

对应 2026-12-21 的 `9a0cb10`（13 张表）及 12-24 的 `e538e44`（7 张表）。[源包](source.zip) 是挑出的本项目 Python 与 CUDA 程序，不含结果、模型或环境。[逐文件清单](sources.tsv) 给出解压路径、字节数和 SHA-256；[阶段命令](steps.py) 固定先后顺序和参数；[字段核对](check_tables.py) 只读比较仓库中的公开表。公开数值不参与训练、积分或选参。

## 启动

在本目录使用 Python 3.13，解到一个**不存在**的新目录。CPU 计算需要 NumPy、SciPy、threadpoolctl，历史积分环境为 3.13.5 / 2.4.1 / 1.17.1，float64，单线程。保持脚本目录相邻，勿加 `-O` 跳过断言。

```powershell
python -B steps.py
if (Test-Path work) { throw "请换空目录" }
python -B -m zipfile -e source.zip work
python -B -X utf8 work/dlgn_bias_20261221/integral.py demo
python -B steps.py pairs
```

无参数仅检查清单、语法与入口。给阶段名只打印可在解压根目录逐条执行的命令；加 `--work work` 才执行该阶段，含 CUDA 的阶段还须 `--gpu`。例如 `python -B steps.py coord --work work`，或完成下述前置步骤后 `python -B steps.py sigma --work work --gpu`。阶段不会自动补前置或清理已有输出。长任务请逐条调度，遇 STOP、运行锁、超时、丢池或断言失败先排查，勿把被截断的训练视为完成。多处排他写入；另起复算用新的解压目录。

GPU 代码保留历史 Windows、RTX 3080、NVAPI 显存结温与冷却保护，需 NVIDIA 驱动、nvidia-smi、PyTorch（历史 2.11.0+cu130），重采样和球面还需要可用的 `torch.cuda._compile_kernel` 与 NVRTC。范数及 MLP 用物理卡 1、PCI 总线 6、功率上限不高于 220.1 W；可选原始门对照用物理卡 0、总线 1。现从实际设备获取 UUID，与温控总线核对。其他硬件须先适配并核验只读传感器、卡号、功率和预算；不自动改机器配置，不回退 CPU。不要在已有任务上启动。计时和浮点结果受版本、设备影响。

## 上游输入

独立门树和协同实验无需旧数据。下列 ZIP 都是**外部计算产生的输入**，放到解压根的 `inputs/`，保留包内顶层文件夹。

1. 54 规则：用仓库 [实验 24](../../experiments/experiment_24_deep_neural_k_crossing/experiment_4bit_deep_volume_flow.py) 正式配置，设置 `Config.RESULT_DIR` 到独立新位置下的 `results_4bit_deep_volume_flow_gaussian`，开启打包，不用 smoke；确认 CUDA 及外部保护后运行该脚本。产物 `results_4bit_deep_volume_flow_gaussian_package.zip` 要含 config、target_definitions 和各 targets 下的 replica_volume_curve。阶段 `sgd` 的 prepare.py 重建 REFERENCE.json（54 规则、25 门槛、8 副本），train.py 产生两档 trajectories.npz 和 RESULT.json。不需要历史权重。
2. 全轨道：依照同级 `../cross_architecture/` 专题的 4-bit 全曲线三分片入口另行生成 `results_4bit_full_curve_scan_part{1,2,3}_package.zip`（分别替换数字）。本包不重复该采样入口。需完整分片格式，包括 config、manifest、归属表、先验与轨道映射、校验标记、目标 summary、first 的 levels 和 replica_volume_curve，不能用公开摘要 CSV 代替。`orbits` 运行 inputs/audit.py 校验并生成 data.npz（1992 类、16 门槛、8 副本）。没有兼容分片时，依赖它的阶段不能直接跑通。
3. `retest` 接 `orbits`，由 fourbit_representation 的 history.py 读旧日程，sample.py 用 core.py、move.cu 重采样，features.py、freeze.py、analysis.py 生成 all_nodes.csv。每池 256、4 池、16 次更新、额外 64、组宽 40、种子 2026129500。历史 0x1AA3 缺末段时仅借 0x03DC 的末段日程，完整新输入不借；不补造旧 K。新轨迹不保证重现原警告、类划分或小数。

## 门与协同

以下阶段名对应 `steps.py`。逻辑门目录 `dlgn_bias_20261221`，其余为 `atg_mechanism_20261221`。先独立运行 `pairs`、`coord`、`edge`、`swap`、`gates`；`mix` 依赖 `coord`。门窗口在 `gates` 后二选一：`cpu_windows` 不做 GPU 直抽，或 `full_windows` 加跑 raw_gate.py 和直方图。两者均保留 revisit 加密积分与告警替换。`rules` 再接窗口与 `retest`；全版可随后运行 dlgn_bias_20261221/verify.py。

表名省略 .csv。前五张在 assets/static_features，其余在 assets/static_volume。表中间文件也省略 .csv，字段选择见检查器。

| 公开表 | 阶段与原始计算 | 中间文件与口径 |
|---|---|---|
| complements | pairs：partners.py binary，8 次 × 2^16 | review_pairs → binary_selection，q=.8、g=2、t<7 |
| ring | pairs：cycle_lock.py run，8 次 × 2^16 | cycle_hist 与 cycle 批次 → cycle_summary，同上 |
| ring_subsets | pairs：cycle_lock.py test 枚举 | cycle_subsets 全部 15 个非空子集 |
| reconnections | swap：run_sensor、run_free、free_cover、cover_complement、raw_sensor、swap_scales、balance_replay | review_free → free_summary；review_swaps → swaps，8/8/6 批 |
| unit_swap | swap：unit_swap.py，两条坐标路径各 8 批 | review_unit → unit_pairs |
| coverage | pairs：blocking.py check 的约束与梯度核验 | blocking_game |
| coordination | coord：matrix_integral、matrix_mix、run_matrix、tie_forecast、tie_test、cross_tie、verify_prior、cross_full | review_coord、review_match → cost_turns；0 为校准，1 至 3 为留出 |
| adoption | coord：run_strength 分箱与 A/B 两组积分 | 0 取 coord_profile.over2，1 至 3 取 charge_curves.use，t≤32；3 排除 −ln(.004) 和 7.5 |
| mixing | mix：support_measure、support_target、地址与备用提议、joint_audit、switch_replay | review_support → support_use，端点 10×2^19、中间 6×2^18；地址尾批前四组原算，后四组 repair_tail 同种子二分保护 |
| edge_powers | edge：fixed_budget ang/coef、radius_box、radius_edge、edge_gain | radius_detail 与 8/6 批边缘积分 → review_replays.edge → edge_checked |
| gate_rules | rules：hard 枚举、systems 跨系统比较 | systems_named 的 8 条；mlp、retest 是两次 .01 至 .001 的 K 差 |
| gate_windows | gates + 窗口：integral gauss/exp/panel 各 8 批，revisit 6 批 | summarize → summary，6 规则、两先验、前三档，K 改名 Kbits |
| gate_votes | gates：votes share/split，6 批 × 2^15 | vote_results → voting，取 parity 和 AND13，K 改名 Kbits |

积分按事件概率合并，不是训练成功率。保留事前表 SHA 校验；不同数值库可能使 tie_forecast 或 cross_forecast 的 CSV 字节不同而停止，应先核验差异。整理时去掉未发布笔记的哈希依赖，只抽取本组所需的配对、边缘和汇总函数。

## 范数与测度

先完成 `sgd`；除 `layers` 外还需 `orbits`。网络 4→16→1 tanh，0/1 输入，97 参数，标准化半径平方为 4H²+16O²（H、O 为原始层范数）。基线 SGD 用 float32，32 个初始化、batch 8、初始种子 202610260013、批次种子 202610260014，学习率 .1/.03，上限 30000/100000 步，按全表 BCE 首次穿越。保留未命中计数。

| 公开表 | 阶段与依赖 | 生成程序与字段 |
|---|---|---|
| norm_optimizers | optimizers | optimizer_norm 的 train_compare 六个模式（GD、Adam、四组 STP），analyse 和 inverse 的散度、零空间与椭球拟合；summary 合并 paired 对 SGD_0.1 的 above |
| norm_calibration | factors → sigma | optimizer_factors/factors.py depth、rates 生成 depth.npz、rates.npz；global_sigma/plan 按单位先验排序取 11 类偶数初始化，uniform calibration 对 1.4/1.75/2.1 做 float64 pCN-SMC，fit 合并 calibration_targets 和 calibration_verified 的 main.r，冻结插值尺度 |
| norm_holdout | sigma | uniform test、heldout → heldout，另 22 类奇数初始化，.04/.01；校准与留出分别每池 160/256、8/12 次更新，独立先导加 4 池，额外 64 |
| norm_init | sigma → init | init_retention 的 retention.py 追踪 .5 至 8 的十档同方向初始化，check.py → summary 的 .01 档 |
| norm_layers | layers | direct_layer_ratio/train_pair 的 SGD；forward_measure/forward_smc 的 original 和 candidate，repeat 复采，evaluate、audit → comparison 与 direct_results；两规则三门槛，float64、4×512、12/24 次更新，排除 _long。省去不入表的旧档 old_delta 比较 |
| norm_spheres | sigma + external → radius | ratio_to_radius/design、sample、supplement，调用 conditional.cu 和 move.cu；audit、analysis → spheres，.01 的 48/56/72/96，free 比例留空，40 只测 .04 |
| norm_transfer | 同上 | axis_path/random_panel 重训 64 个未见轨道，种子 2026121477；sample 与 transfer 各跑自由、固定比的四个分块。estimates 主组用 free/locked/repeat/wide；外部用 freshfree/fresh/oldscalefreshfree/oldscalefresh |

径向 SMC 是 float32 更新、双精度复核，独立先导加 4×384，16 次更新再加 128，repeat 改为 512/24/240。执行整个 radius 阶段，包括学习率对照，才能运行原 analysis.py。固定比来自校准组，不用留出目标调半径。

所有中间表齐全后，在本目录运行 `python -B check_tables.py work`。严格比对键、行数、空值及数值（相对容差 1e-10），用于追溯历史字段，不是随机重跑的统计验收标准。本次用已有中间表核对 20 表 429 行，另做源码检查和 CPU 小样；未重跑全链、CUDA 或长积分。
