# 静态体积与内部实现：复核包

2026-12-20。解压后用 Python 3.10 或更新版本，安装 NumPy、SciPy、Matplotlib，运行 `python check.py` 和 `python figures.py`。脚本按自身目录读取 35 张 UTF-8 CSV。重绘中文图需要 Microsoft YaHei、Noto Sans CJK SC 或 SimHei。表中空格代表缺失或不适用，不作零处理。比例多为 0 至 1；变为百分点须乘 100。脚本复算汇总、两点积分和已公布的预报变换，不含整网采样器、逐粒子权重或训练图像。

## 读表顺序

- `freeze`：4→16→1，按规则等价类计祖先和后代配对。按 `orbit` 加权才对应全部 65,536 条四位规则。`directions`：两端二阶矩方向的参与数、平均费用及单独测得的整体斜率。
- `window`、`caps`：两点积分。q 是同幅参考裕量，t 是负自然对数 BCE，F 是负自然对数达标概率，k 是 F 对 t 的导数，fixed 和 selection 是导数变化率的两项。`depth` 的 early、late 是两段平均斜率，不是局部导数。
- `geometry`、`forecast`：早晚 K 以 bit 计；均价为 K 增量除以门槛比的二进制对数。`interventions` 记录改变模块尺度的局部预报与独立实测；`balance`、`reciprocal` 给出接线约束修正和交叉响应。`reuse` 是新任务的可用概率，`mnist`、`digit_pairs` 是先前整层检验和类别热图，不是新专题的 238 维差分。
- `groups`：m 为组内单元数、G 为组数、M 为总数；tau 是 t 除以 M 的平方根，K 是同样缩放的局部斜率，不是累计成本。active 是强组比例。
- `response`：f 的第 i 个二进制低位标记第 i 行，size 为轨道大小。all_ok 为旧八池数值完整，clean 为无警报；二者取交集。以 0.004 为中心，alpha、fix 是重选、固定的弹性；rate、truth 是整窗预报与实测均价。joint、frozen、obs 为后段与前段均价比的自然对数，half0/half1 为拆池复算。平均斜率误差转成剩余体积比的误差倍数为 `10**abs(rate-truth)`，因为 BCE 相差 10 倍。
- `resources`：old、new 为平均平方增益，growth 为其比值，r_full 为 30 个相对需求探针的平均绝对移动。`margins`：四位单例外的裕量、相对 ln(10) 的增量偏差和损失份额。`reserves`：s 为球面白化均方根，g=0、1、2 依次为窄、原始、两端。cal0 是校准起点，bend 是独立样本的 first 减 k0。

## 先验响应与分摊

在可拆为独立模块、末层为标准高斯的模型里，记各模块的带标签特征为 B_j，含真实缩放，偏置列为 d。给每行一个非负权重 η，把高斯读出积掉，可得先验对数矩母函数：

$$
\Psi(\eta)=\frac12(d^\top\eta)^2+\sum_j\ln\mathbb E\exp\!\left(\frac{\lVert B_j^\top\eta\rVert^2}{2}\right).
$$

对符合平均 BCE 门槛的裕量 m，先最小化 η 与 m 的内积，再减去上式，对 η 取上确界。所得成本是对负对数体积的下界，用它的导数估计实际斜率是近似，不是恒等式。一个模块对多行的响应必须联合积分。不能把重复调用的参数当作独立模块。这里提供已求得的弹性和预报值，不包含重建这些高维先验积分所需的全部节点。

- `sharing` 和 `sharing_nodes`：3 位七图，16 个独立模块。T 为 tanh，S 为正弦；C1、C2 为一次、两次共享的环形更新，R3 为三次带残差更新，N2 为 C2 后归一化，MX 各半用 C2 和 N2。C1 的全奇偶不可达，不计入 48 组。prior_ok 和 ok 分别标记求积稳定与整网测量过检；both 是交集。局部误差在 35 组的 105 个节点取中位，K 为局部斜率，B 为条件读出费用。pred 和 reader 比较整窗新增读出份额，整窗总费用原用五节点积分，不由这里三个节点重新拟合。
- `budgets`：G、S、P 分别是高斯、锁总范数和锁分层范数的有限窗弹性。Splus、Pplus 为后两者减 G，l、p 是预报；Serr 和 Perr 用预报增幅作分母。两种过检标记共同筛选。`transport`：未见输入的传递关系。matrix 先平均核，per_net 先逐网求映射，gram 是隐藏核本身。合计相对平方误差为 diff 平方和除以 frob 平方和。

## 反例、卷积和两条支线

- `five`：五位全表的起点预报。R 是平均最短读出能量，U 是损失对读出放大的平均响应，Q 对应正文的离散程度 $D_R$。pred、truth 是预报和实测端点比，K0、K1 是起止局部斜率，good、tighter 为双侧筛查和加严筛查，minAcc 是预测侧的最小接受率。
- `stress`：三位和四位旧面板，budget 为 −1 表示高斯，1.15、2、5 表示三种球面能量倍率，保留未过检行；ok=1 后分别比较 halves、ratio、span 的绝对自然对数是否不高于 0.10。依次为以 0.004 分段的后段与前段均价比、末价与首价比、六点最高与最低价比。`normalization` 仅列宽 512 的固定 RMS 对照，gain=1 添加可调共享增益，G/S 为高斯与球面。
- `cnn`：A、B 为两批，combined 用于图表。prior_ratio、frozen_ratio 是预报，ratio 为实测；H、O 是有效隐藏强度与读出强度的倍数，M 为共同幅度倍数。frozen_min 比较最短读出平方长度与末档实际平均。`cnn_steps` 保留合并后的 9 档；`cnn_integral` 另列整网 SMC，strong 为强化批，half 为后半与前半的均价比。
- `order`、`completions`：比较 0.04 到 0.01 与 0.004 到 0.001 的平均斜率。primary、original 为原扫描，repeat、new 为独立复测。pairs_5、gap05 限制为前段至少差 5%。changed 为最慢收缩类换人，K_changed 为最大质量类换人，两者不等价。相容完整补全的比较不是固定训练集的投票。
- `duels`、`pairing`：par、maj、mux 依次为奇偶对异或、异或对多数、异或对选择器。标签后两位是左、右支路深度。adam、direct、bridge 分别来自训练、直达采样、改变中间路径后回到原条件的采样。full_c、full_s 为两张完整表的 bit 成本。脚本故意报告一致集与完整表包含关系被估计违反的例子，不作自动修补。
- `radii`：平均 BCE 0.004 到 0.001，按等幅裕量计 bit 斜率。scaled 只放大输出，measured 改总半径。`width`：E38 两批合并，cv 为条件方差的相对标准差，reach 为盒内最大平均裕量的均值。`equivalent`：参照宽 64、BCE 0.30，actual_e 和 pred_e 是等成本门槛，actual 和 pred 是其余 17 题的十进制对数成本差中位数，不是正确率。
