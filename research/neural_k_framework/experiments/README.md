# 研究实验代码与证据索引

本目录按短论文证据出现顺序冻结可上传脚本。每个 `experiment_XX_*` 文件夹对应正文中的一个明确实验单元，并包含：

- 冻结脚本或明确说明与历史版本差异的发布脚本；
- 运行顺序和输出说明；
- 源文件位置与 SHA256；
- 该实验能支持和不能支持的主张。

## 论文中的编号与阅读方法

正文统一使用 `E01`--`E30` 指向本页，不在每次引用时重复配置和数值。阅读某个实验时按以下顺序进入对应目录：

1. `README.md`：实验目的、入口脚本、文件来源与哈希；
2. `MOTIVATION_AND_PREREGISTRATION.md`：实验前问题、竞争解释和判决标准；
3. `RESULTS_AND_CONCLUSION.md`：完整数值、可靠性审计、支持与不能支持的主张；
4. 冻结 Python 脚本：复现实验的实际入口。

正文负责说明实验做了什么、观察到什么以及它怎样修正理论。精确超参数、逐阶段数字、停止条件、负结果和后续修正均以相应实验目录为准。原始大体积结果包不进入仓库；关键数值和 SHA256 已写入文档，脚本可重新生成结果。

开发版脚本仍位于 `research/`。论文目录副本用于复现与归档，不应在没有同步源码哈希、正文方法和结果说明的情况下单独修改。

当前进度：

| ID | 实验 | 入口 |
|---|---|---|
| E01a | 静态条件先验 vs Adam逐函数分布 | [`experiment_01_static_conditioning_failure`](experiment_01_static_conditioning_failure/README.md) |
| E01b | 1024×3单样本函数质量运输 | [`experiment_01_static_conditioning_failure`](experiment_01_static_conditioning_failure/README.md) |
| E02 | Rule-bit反事实不变性与训练loss中心原则 | [`experiment_02_rule_bit_invariance`](experiment_02_rule_bit_invariance/README.md) |
| E03a | Prior-consistent函数系综动力学 | [`experiment_03_function_posterior_dynamics`](experiment_03_function_posterior_dynamics/README.md) |
| E03b | tanh宽度扫描与网络参考语言 | [`experiment_03_function_posterior_dynamics`](experiment_03_function_posterior_dynamics/README.md) |
| E04 | [Mingard 等（2025）](https://www.nature.com/articles/s41467-024-54813-x)协议的 post-fit 函数漂移 | [`experiment_04_mingard_postfit_drift`](experiment_04_mingard_postfit_drift/README.md) |
| E05 | 固定NTK足够时的特征学习 | [`experiment_05_ntk_sufficient_feature_learning`](experiment_05_ntk_sufficient_feature_learning/README.md) |
| E06 | 连续loss条件下的静态函数质量 | [`experiment_06_loss_conditioned_prior_annealing`](experiment_06_loss_conditioned_prior_annealing/README.md) |
| E07 | Function-ID迁移与matched-loss静态对照 | [`experiment_07_function_wandering_matched_loss`](experiment_07_function_wandering_matched_loss/README.md) |
| E08 | 共享中间表示与有限容量压力 | [`experiment_08_shared_intermediate_pressure`](experiment_08_shared_intermediate_pressure/README.md) |
| E09 | MNIST 80%隐藏标签噪声长训 | [`experiment_09_mnist_hidden_noise_long_training`](experiment_09_mnist_hidden_noise_long_training/README.md) |
| E10 | 4-bit raw-BCE简单/复杂规则竞争 | [`experiment_10_raw_bce_rule_pair_competition`](experiment_10_raw_bce_rule_pair_competition/README.md) |
| E11 | Rule30数据量与训练/验证梯度对齐 | [`experiment_11_rule30_gradient_alignment`](experiment_11_rule30_gradient_alignment/README.md) |
| E12 | AND shortcut静态loss几何 | [`experiment_12_and_shortcut_static_geometry`](experiment_12_and_shortcut_static_geometry/README.md) |
| E13 | AND shortcut的SGD运输与单样本干预 | [`experiment_13_and_shortcut_sgd_intervention`](experiment_13_and_shortcut_sgd_intervention/README.md) |
| E14 | 加权Rule-bit的loss阶段函数换序 | [`experiment_14_weighted_rulebit_function_switch`](experiment_14_weighted_rulebit_function_switch/README.md) |
| E15 | Mod97 grokking的完整函数与边缘凝聚 | [`experiment_15_mod97_function_distribution`](experiment_15_mod97_function_distribution/README.md) |
| E16 | Parity终点偏好、全局入口与局部恢复 | [`experiment_16_parity_reachability`](experiment_16_parity_reachability/README.md) |
| E17 | 静态低-loss质量与optimizer运输 | [`experiment_17_static_vs_optimizer`](experiment_17_static_vs_optimizer/README.md) |
| E18 | 高函数共识与符号可读性 | [`experiment_18_consensus_symbolicity`](experiment_18_consensus_symbolicity/README.md) |
| E19 | 完整真值表规则的loss-resolved体积 | [`experiment_19_full_truth_rule_volume`](experiment_19_full_truth_rule_volume/README.md) |
| E20 | Full-rule、固定D与hard-margin测度闭环 | [`experiment_20_measure_closure`](experiment_20_measure_closure/README.md) |
| E21 | Agreement控制与共识复杂度前沿 | [`experiment_21_agreement_complexity_frontier`](experiment_21_agreement_complexity_frontier/README.md) |
| E22 | 逐样本自由能与信息不变量 | [`experiment_22_static_free_energy_information`](experiment_22_static_free_energy_information/README.md) |
| E23 | 完整目标体积前瞻预测数据相变 | [`experiment_23_volume_to_data_transition`](experiment_23_volume_to_data_transition/README.md) |
| E24 | 深尾Neural K-profile与排序交叉 | [`experiment_24_deep_neural_k_crossing`](experiment_24_deep_neural_k_crossing/README.md) |
| E25 | MNIST样本复杂度与静态体积分支预测 | [`experiment_25_mnist_static_prediction`](experiment_25_mnist_static_prediction/README.md) |
| E26 | MNIST平衡无标签划分的静态体积 | [`experiment_26_mnist_balanced_label_volume`](experiment_26_mnist_balanced_label_volume/README.md) |
| E27 | Grokking前后的未见函数Agreement | [`experiment_27_grokking_agreement`](experiment_27_grokking_agreement/README.md) |
| E28 | MNIST 50k likelihood加权后验HMC与同协议Adam | [`experiment_28_mnist50k_hmc_adam`](experiment_28_mnist50k_hmc_adam/README.md) |
| E29 | Dead bit的loss-resolved静态预测 | [`experiment_29_dead_bit_loss_resolved`](experiment_29_dead_bit_loss_resolved/README.md) |
| E30 | Weight decay重塑完整静态函数地形 | [`experiment_30_weight_decay_static_landscape`](experiment_30_weight_decay_static_landscape/README.md) |

## 网站增量实验

| ID | 实验 | 入口 |
|---|---|---|
| E31 | Loss与幅度对齐 | [实验目录](experiment_31_loss_amplitude_grokking/README.md) |
| E32 | 随机记忆与跨层标定 | [原实验报告](experiment_32_random_memory/RANDOM_MEMORY_SCALING_REPORT.md) / [2026-10扩展](experiment_32_random_memory/MEMORY_EXTENSION_20261027.md) |
| E33 | 跨架构联合输出与复杂度校准 | [原实验](experiment_33_cross_architecture/README_CROSS_ARCHITECTURE_RULE_VOLUME.md) / [外部校准](experiment_33_cross_architecture/COMPLEXITY_CALIBRATION_20261027.md) |
| E34 | 条件规则决斗 | [实验目录](experiment_34_conditional_rule_duel/README.md) |
| E35 | Mod97冻结函数决斗 | [实验目录](experiment_35_mod97_frozen_function_duels/README.md) |
| E36 | Peleg/G&C与跨方法训练对照 | [原实验](experiment_36_peleg_g_and_c_validation/README.md) / [2026-10扩展](experiment_36_peleg_g_and_c_validation/VALIDATION_EXTENSION_20261027.md) |
| E37 | 测度鲁棒性与固定半径 | [原实验](experiment_37_measure_robustness/README.md) / [固定半径增补](experiment_37_measure_robustness/FIXED_RADIUS_20261027.md) |
| E38 | 宽深扫描与相对目标质量 | [实验目录](experiment_38_width_depth_volume/README.md) |
| E39 | MNIST十分类、错标与逐样本loss | [中文说明](../supplementary/updates_20261123/mnist/README_zh.md) / [English](../supplementary/updates_20261123/mnist/README_en.md) |
| E40 | 伪标签自训练与loss筛噪 | [中文说明](../supplementary/updates_20261123/pseudolabel/README_zh.md) / [English](../supplementary/updates_20261123/pseudolabel/README_en.md) |

E01--E30保留历史选择性整理范围；后续网站编号延续至E40，不意味着每项增量都已
进入正式短论文。事后整理的协议必须标明日期和性质，文件名不构成预注册证明。
其它开发目录中的探索不自动进入本证据包。

## 2026年11月6日专题增补

本轮不新增E编号。[工作总览](../research_updates_20261106_zh.md)汇总2026-10-27之后的工作，以下专题分别接回既有实验；报告区分已完成、部分完成、未收敛与未执行的部分：

| 原入口 | 专题 | 公开材料 |
|---|---|---|
| E33、E37 | 跨架构收缩、径向重加权、局部几何 | [报告与汇总核验](../supplementary/updates_20261106/geometry/README_zh.md) |
| E08、E16 | 解耦辅助监督、模3样本需求、parity采样边界 | [报告与汇总核验](../supplementary/updates_20261106/scaffolding/README_zh.md) |
| E18、E21、E29、E32、E36 | 四点延拓、agreement、宽CNN时间系综 | [报告与汇总核验](../supplementary/updates_20261106/consensus/README_zh.md) |
| E30、E31 | MSE幅度和高低范数惩罚训练 | [报告与汇总核验](../supplementary/updates_20261106/training_controls/README_zh.md) |

公开包的`--public-only`模式验证小型结果表和文字汇总的一致性，并不声称仅凭这些材料即可重跑训练或SMC。完整原始结果审计需要各报告列出的本地来源。历史冻结脚本与结果不因本轮解释修订而改写。

## 2026年11月23日增补

[中文总览](../site/research-updates-latest.html) / [English overview](../site/en/research-updates-latest.html)。E16加入Rule110中间监督，E31加入同商混合，E33加入输入排列与架构对照，E36加入SGD自身分歧基线，E37加入范数响应；新问题使用E39--E40。

双语源稿、图表与数值位于[本轮补充目录](../supplementary/updates_20261123/INDEX_zh.md)。不发布失稳的深尾MNIST绝对体积估计，不把尚未分辨的删样本效应写成定论。源码快照不是完整一键复现环境，具体依赖与原始数据限制见[材料说明](../supplementary/updates_20261123/SOURCES_zh.md)。
