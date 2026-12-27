# 从实验输出重做六项分析

这些程序整理自当时运行的命令和计算脚本，改为显式接收输入目录。它们做 CPU 后处理，不替代各实验自己的训练和 SMC。Python 3.10 以上，NumPy、SciPy、pandas；E21 还要安装与实验一致的 PyTorch。下例从本目录运行；把示例路径换成对应程序的输出，新 CSV 和新目录不能已存在。

## E18、E21、E23、E30

- [E18](../../experiments/experiment_18_consensus_symbolicity/)：分别运行 `experiment_8bit_consensus_symbolicity.py`、`experiment_8bit_consensus_large_scale.py`。前者生成 `modal_complexity.csv`，后者提供训练集、初筛与确认记录。命令对同时控制样本数和正例数秩后的残差做 Pearson 相关；对全表做线性可分 LP，另枚举等权阈值族，不根据 LP 碰巧返回的权重判断等权可表示性。
- [E21](../../experiments/experiment_21_agreement_complexity_frontier/)：运行 `experiment_consensus_complexity_frontier.py`，取同一批的 `fresh_audit_summary.csv` 和 `fresh_audit_consensus_functions.npz`。调用仓库中该模块补算指标，对窄终点解含截距的二次 L1 阈值问题；随机平衡表对照只判可行性。支持项数量按系数绝对值不小于 1e-8 计，不保证全局最少项。
- [E23](../../experiments/experiment_23_volume_to_data_transition/)：运行 `experiment_parity2_mux3_fixed_d_static_smc.py`。取 0.02 档未见输入，按目标、协议和语义格汇总。MUX3 仅在 1、2、5、6 格标为选择冲突。
- [E30](../../experiments/experiment_30_weight_decay_static_landscape/)：依次用 `no_wd_static_matched_bce_n40`、`l2_static_half_lambda_n40` 和 `l2_static_reliable_n40` 三种模式。可传原 ZIP、解包目录或直接传 NPZ。必须保持同一 replica 顺序，三次 bootstrap 共用一个种子为 20260901 的随机流，不逐对重置。

```bash
python e18.py results_8bit_consensus_symbolicity results_8bit_consensus_large_scale
python e21.py results_consensus_complexity_frontier audit_e21
python e23.py results_parity2_mux3_fixed_d_static_smc/posterior_predictions.csv cells.csv
python e30.py results_8bit_n40_no_wd_static_bce2p68e3/no_wd_static_observables.npz results_8bit_n40_explicit_l2_5e5_static_j1p60e2/l2_static_observables.npz results_8bit_n40_explicit_l2_static_j2p11e2/l2_static_observables.npz
```

## 12 月 13 日的两项补充

- [Rule30 宽度训练](../../assets/rule30_width/train_width_scan.py) 保留完整 `trajectory_models.csv`，不要只取原有的三个截面。需要宽度 128、2048 和训练集大小 512 到 1152 的轨迹。提取 6 档首次向下穿越的两侧记录；两侧训练准确率都必须为 1。
- [径向 SMC](../november/) 的第一版和增强版分别放在 `radial/results_v1` 和 `radial/results_v2_enhanced`。需要 `copy__sphere72`（仅第一版）、`parity2__sphere72`、`parity4__sphere72` 下的 `node_0.016.npz` 和 `node_0.0063.npz`。只缩放原读出，不重采样。两个输出可同[已发布的统计表](../../supplementary/updates_20261106/geometry/)对照，进一步计算见该目录的 `recheck_dec13.py`。

```bash
python dec13.py rule30 trajectory_models.csv dec13_rule30.csv
python dec13.py gain radial dec13_gain.csv
```

本次用历史实验输出核验了上述六项。E18 的 120 个候选中有 119 个在等权族内，ROBDD 偏相关约为 -0.526。E21 的 80 行审计表以及 Rule30 的 324 行、增益的 40 行表与原件字节一致，E23 的 36 行只差换行。E30 三对区间与报告一致。重新训练的随机数、设备及数值库不同，不能期待这些结果逐位一致。
