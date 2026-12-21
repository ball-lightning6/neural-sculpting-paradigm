# 静态特征学习与可解释性：复核包

2026-12-21。解压后用 Python 3.10 或更新版本，安装 NumPy、SciPy、Matplotlib。`python check.py` 直接重建手工网络，并用 24 张 UTF-8 CSV 中的统计量做核对。`python figures.py` 重绘中英文图，中文需要 Microsoft YaHei、Noto Sans CJK SC 或 SimHei。空字段不按零处理。比例、能量份额、正确率以小数给出，差值乘 100 为百分点。包里没有原始图像、训练终点或链状态，不能重新运行原始训练、置换或抽样。

## 五位开关

- `pool` 是主 SMC 估计，`chain` 是不复制粒子的退火链核对；分别有 12 个池或链组。`sgd`、`white`、`adam` 为全批训练。加权对照每种训练在 0.7 编码用 256 个初值，对称编码用 64 个；后来翻号检验另用 128 个新初值。不同协议配对，不把粒子、行或重用的初值当成独立重复。
- `swap.csv` 的 swap 为交换任务正确率，random 是随机翻转等量连接，matched_rows、conflicts 区分原答案一致和冲突的行。same、rev 表示未选中组和翻号组，on、off 表示当前情境是否要求该属性。low、high 为 95% 区间。`exact.csv` 的 total_subsets 是逐网穷举组合数之和，above_mean 是超过各自等量随机均值的网络比例。
- `twins.csv` 和 `twins_flip.csv`：手工网络的两组参数及干预结果。每个乘积用两个强度值，二者平方和固定为 32。每个强度由两对 tanh 单元实现。脚本检查原始 logit、每列权重范数、共同读出、选中位置及翻号后的准确率。该构造不估算体积。
- `tasks.csv`：encoding 是第一对输入的缩放，contrast 是加权参数或 effect（+0.5 减 −0.5），eps 是 BCE 上限或初始化。used、unused、cross 为当前、另一情境和交叉属性。R 是中心化能量占比，abs 是未除以总能量的强度。D 是两项未用属性的 R 之差。`heads.csv` 的 D_probe 使用全部 1,296 种划分；`tasks.csv` 里同名列只用原 16 种划分。新头有截距，岭系数 0.1；四种属性组合各选 2 行训练，另 2 行验证。
- `routes.csv` 对比两种静态方法；p8 为偏向第一属性的单元恰有 8 个的比例，between 与 within 分解 D 的差。`drift.csv` 的固定终温记录没有重新加权到硬门槛，只检查链是否仍有漂移。`ablation.csv` 给三种权重设置的平均结果。predicted、replicate 是静态主估计和复核，actual 是当前训练协议；task 和 other 是需要和不需要的半表，select、match 是选择与匹配；signed、abs、flip 分别为平均正确裕量相对降幅、相对绝对扰动和翻错比例。

## MNIST

- `geometry.csv` 的 joint 是两个头共同看不见的 238 维，residual 再剔除三个简单模板。feature_change 是正常分类相对先验的整层变化，feature 是特征本身。static_mean 比较均值，static_one 用静态均值比较单次训练，independent 比较独立训练，halves 比较训练两半均值。cos 为方向余弦；rmse_right 按右侧范数归一化。面板固定，重复单位是 32 个区组。scaled 只改变 SGD 的隐藏步长。
- `counts.csv` 检验区组内积为正或优于负先验基准；`permutation.csv` 记录数字内图片重排 9,999 次的超越计数；`offsets.csv` 用前 16 组确定差异方向，检验后 16 组。脚本分别用正号数或超越数重算单侧概率及各表内的 Holm 校正，没有从头生成随机置换。
- `usefulness.csv` 比较小批量训练与静态抽样的原头、冻结换头及笔迹属性；sim_lo、sim_hi 是有同时区间的项目。`branches.csv` 和 `effects.csv` 是另一次全批对照及配对差异，R 为同层步长，W 将隐藏步长乘以 256/784，两个字母分别为 CE 0.30 前后；static5 和 momR5 对应 CE 0.05 的静态及动量组。
- `breakdown.csv` 用独立结果交叉配对，average_error 为平均硬预测向量的半平方误差，variance 为分歧率的一半。`votes.csv` 的 committee 是等规模 16 票，不是平均 softmax。`pressure.csv` 的 low 两行是 CE 0.05 的两份静态记录，observed 和 inferred 为 9 个类别输入方向上实测及边界导数重建的权重平方长度，不是隐藏输出能量占比。

## 12 月 21 日：联合关系和同号交换

下面五张表是另外的静态对照。`t` 是平均 BCE 门槛的负自然对数，`F` 是达标概率的负自然对数。`_se` 只计重复积分的误差。`check.py` 从组质量复算条件概率、枚举闭环、比较两种积分结果，并在具体权重上检查正缩放不变性。它不从零求取所有原始体积。

- `complements.csv`：两个开关初始各自独立等频。`F_right,F_same` 是互补与同选的条件成本，`F_joint` 将两组等权混合后再取负对数。由损失的逐参数包含关系，令错配占比为 q，强制翻转一个开关仍达标的概率为 2q，独立重抽是 0.5+q。`miBits` 是两个开关间的互信息，单位 bit。
- `ring.csv`：`F_ok,F_odd,F_split` 对应可满足的闭环、单处相反的闭环和断环；`rescue_ok,rescue_odd` 是断环相对各闭环的达标体积比。`ring_subsets.csv` 的 `mask` 是 4 位边集合，`count` 是所选组数，`same,equalAfterSplit` 比较两项任务拆开前后的冲突数直方图是否分别相同。完整环通过保留各条边而放开最后一次调用拆开。
- `reconnections.csv`：`raw_sensor` 对 16 维参数的全部方向积分并解析积半径尾部，`swap_scale` 从单元合成向量还原高斯条件读出长度，`balanced` 用第一套积分复核等长操作。`two` 是两正两负的占比估计，不作为严格等于 1 的证明。`external` 为先前对扩充区域之外质量的上界相对已积质量估计的比值。`probe` 取正为反向修正。`sign,still,accuracy` 分别是交换后全表仍正确、仍达原门槛的网络比例和逐行准确率，`balanced` 前缀是先等长化再交换。网页表格使用 `swap_scale` 行。
- `unit_swap.csv`：固定单位输入方向，交换同号有效强度。`sphere` 按原始高斯的方向积分，仍积分半径，**不是固定范数球面**；`product` 按单元合成向量积分，网页表格取这一行。两条路径各用 8 组独立打乱网格。`minEss,peak` 为最小有效量与最大单点权重。交换只在两正两负的原达标子群上测，任何重标都在这批已选权重上实施。
