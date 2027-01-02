# MNIST CNN 特征与干预：结果复核

在本目录运行 `python check.py`（NumPy）复算关键统计，运行 `python figures.py`（另需 Matplotlib 和中文字体）重绘中英文图。不要禁用断言。若要从头重新采样和训练，使用同一网页的 source.zip，按 README.md 执行。表格均为 UTF-8 CSV，比例 0 到 1，除非列名另有注明。NPZ 不使用 pickle。

## 预设的两个留出检验

- `prediction.csv`：A/B 是常规/加倍预算，每档 12 个独立池，P 是未训练网络。先求群体均值再比较。gram 去像素与类别模板；residual3 再扣先验模板；occlusion 去同类均值与局部墨量；occlusion_raw 仅逐图中心化并归一。random 是未训练基准，wrong_image 是同数字内错移一张，train_half 是训练起点奇偶分半。区间是对所标基准的余弦差，1500 次逐项重抽。先前做过探索，不宣称首次盲测。
- `responses.npz`：按组保存归一化的均值方向。Gram 为首面板 200 图对称矩阵的上三角（含对角），需还原两半；遮挡为另一面板 200 图 × 25 位置，行按数字排列，每类 20 张。ids、labels 对应遮挡面板在原始训练文件中的零起序号和标签；examples 是前四个 8，prototype 为像素类中心基准。图像来自 MNIST（Y. LeCun、C. Cortes、C. J. C. Burges）。

## 追加分析与采样诊断

- `extra_retrieval.csv` 和 `pixel_control.csv`：同数字内按余弦单独检索，top1、hit1 是命中数，不是分类准确率。extra_cosine 还扣除了原型模型的方向。
- `mean_pairs.csv`、`contrasts.csv`、`ab_check.csv`：先逐对比较，再平均。_ 分隔双方，Adam_SGD 不含共享起点。low/high 为逐项区间，low_simul/high_simul 是 9 项指标 × 15 个差值的同时区间。change 为 comparison 减 baseline，p_max 用最大标准化绝对差校正。固定面板下分层重抽 20000 次，静态按池，训练按配对起点。A/B 另列预算敏感性。
- `channel_similarity.csv`、`channel_contrasts.csv`、`channel_validity.csv`：通道指标及独立一组 20 × 15 个校正差值，same_start 单列。fit 是匹配面板，response 是换图复查，strong 为最强 1% 位置重合，mean_ablation 是替换为均值后的逐图效应相关。gradcam_active 只统计双方热图有变化的图，cam_zero 报告全零比例。
- `summary.csv`：probe 为冻结主干后训练的新头，avg_drop 为置零降幅，mean_drop 为按位置替换均值的降幅，乘 100 得百分点。accuracy 是留出面板成绩，不是官方测试集。features.npz 保存固定示例的核、激活、最大化局部、真实局部和三种归因图；与主检验的分差不同，归因示例使用真类 logit。
- `pool_audit.csv`、`budget.csv`：24 池各自的种子、祖先、CE、测试表现和 K，按池算 B 减 A。每池 256 个槽全用于测试准确率、答案一致率和范数，每池固定 32 个用于内部特征。初始家系 ESS 不是独立模型数。
- `rms.csv`、`balance.csv`、`balance_intervals.csv`：各层范数为均方根。raw 与 white 分别为原始和先验白化坐标。s12、s23 来自两个必要矩关系，不是拟合出的最优先验。at01 是训练检查点之间插值，只作对照。
- `training.csv`、`comparisons.csv`、`intervals.csv`、`reuse_checks.csv`：orig 为原随机带倍率扫描，new 为新方向与独立洗牌，reuse 为共享初值。within 在复用设计中指同族不同批序，cross 是对独立 SMC，different_families 为异族异序，shared_order 为异族同序。区间按配对起点或母起点与批序分别重抽 10000 次，未作全局校正。

这些小文件支持直接重算群体方向、同类检索、各组差值和范数相容性，不足以重做逐模型匹配或重抽。完整复算需要源码包生成的模型和中间矩阵。

## 四档 CE 追加分析

文件名前缀 `sweep_` 区分原末档和本次探索。以下省略前缀。运行 `python check_sweep.py` 或原入口 `python check.py`，重绘用 `python sweep_figures.py` 或 `python figures.py`。从模型生成这些数据要用源码包的 `evaluate.py sweep`，并额外保留采样机的 `results/soft/`。ce30、ce10、ce03、ce01 依次指 0.30、0.10、0.03、0.01。

1. trace.csv 来自主日志的前三次指定过线，pools.csv 和 means.csv 汇总各池和各组。smc 用每池全部 256 槽，slots 用每隔 8 个取一份的 32 槽。前三档的目标是原先验乘以 exp(−β max(CE−0.01,0))；hard 在池内另乘目标阈值的指示函数和逆指数因子再归一化。末档直接用硬门。hard_ess 仅为权重有效数，不是独立家系数。changes.csv 按列名给出变化方向与逐项区间。
2. matched.csv 在每档标称 CE 的 80% 至 100% 内划分 20 个左开右闭的等宽箱，每箱两档预算各至少 6 池有数据。按原权重在池内求均值，再在每档预算内等权平均有效池，两档预算取平均，最后按有共同覆盖的训练端点频率配平。seeds 是保留的起点数。此校准仅用于逐槽标量。
3. population.csv、retrieval.csv、motion.csv 用 32 槽与原面板，combined 是两种预算的等权群体合并后再比较。geometry.csv 为全部槽的二层残差复查。跨档向量差是群体截面之差，非单个粒子路径。vectors.npz 保存群体单位向量和七项 64 × 64 的配对矩阵；Gram 仍按上三角存储。检索用同数字内最大余弦。
4. core_pairs.csv、channel_pairs.csv、probes.csv 的字段沿用原分析。这里答案一致率也固定为 32 槽，原末档主表则为 256 槽。initialization.csv 的 same 是 SGD × Adam 对角均值，different 是非对角均值，estimate 是两者之差；核心表和通道表中的 contribution 分别针对真类相对其他类均值的分差和真类 logit，应连同 topic 一起索引。
5. endpoint_tests.csv 的 estimate 为 high 减 low，即 0.30 减 0.01。cross 为跨组相似度，delta 为平均组内减跨组，excess_over_training 再扣 SGD–Adam 的 delta。absolute_probe_gap 为标量绝对差。init_gain 包含两张配对表的全部 29 项。池按预算分层重抽，起点按同编号成对重抽，各档共用同一抽样带，5000 轮。lo/hi 为逐项 95% 区间，sim_lo/sim_hi 按 family 分别做最大标准化绝对差校正，非所有探索的统一校正。
6. projection.csv 保留答案频率内积矩阵的对角线比较经验均值。令 D 为训练减静态的逐图十类频率差，方向余弦为准确率差除以 sqrt(0.9 × 各图 D 行平方长度的平均值)。mutual 比较两种偏差向量；disjoint01/10 将同预算池与起点按索引奇偶分半再交叉。projection_full_endpoint.csv 用末档全部槽，另给出逐图正确率正负差在平均时的抵消。投影和方向相似都不能识别偏差的成因。
