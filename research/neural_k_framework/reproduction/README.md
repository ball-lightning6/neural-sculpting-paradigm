# Neural K 实验复现入口

想核对论文或网站上的数字，先看相应专题的 `assets/<专题>/check.py`。想从数据、初始化和模型开始做实验，使用下面的运行入口。两者需要的资源不同。以下路径按本仓库布局给出，每个目录的说明会标明是从仓库根目录还是脚本所在目录启动。

PyTorch 小样需要完整的运行依赖，包括 SymPy（部分轻量安装没有附带，优化器会在首次使用时导入）。可先用 `python -c "import torch, numpy, sympy"` 检查。脚本本身不自动安装依赖。

## 最近的示范

| 研究问题 | 源码与运行说明 | 无需正式长训的检查 |
|---|---|---|
| MNIST CNN：静态采样能预测未见笔迹的表征与干预响应吗？ | [训练集划分、V9 采样、SGD/Adam、初始化、四档 CE 回放及统计](mnist_cnn_features/README.md) | 从本目录运行 `python ../assets/mnist_cnn_features/check.py`；准备 MNIST 后另有 CPU 自检 |
| TinyStories：在相同训练交叉熵附近比较静态采样与优化 | [准备语料、V9 采样、V10 分叉、AdamW/SGD、评估与续写](tinystories/README.md) | 在该目录运行 `python -B smoke.py` |
| 同一任务固定若干位或叠加变换，泛化怎样变化 | [生成变体、配对训练和 Lights Out 复查](rule_restrictions/README.md) | 在该目录运行 `python -B reproduce.py smoke` |
| 分布式表示是否依赖矩阵乘法 | [双参照单元、MNIST 与元胞训练、初始化抽样](../assets/interpretability/guide_zh.md) | 在 `../assets/interpretability` 运行 `python -B check.py`，再用 `python -B run.py smoke --device cpu --out smoke` |

双参照网络只做示范，不为提高效率或超越常用网络。训练结果与训练前的规则偏好是两项独立观测。参见[分布式计算与可解释性](../interpretability_zh.md)。另补早期 Neural CPU 演示的 [MNIST 量化 CNN 训练程序](../../../neural_processor/README.md)，与双参照模型不是同一实验。

## 历史研究按来源查找

| 来源提交 | 该去哪找 | 交付范围 |
|---|---|---|
| `acafc97`、`4fd478b`、`9c0b22c`、`1cd43f3` | [后处理](analysis/README.md) | E18、E21、E23、E30、Rule30 更低阈值和读出增益六项，使用主程序生成的轨迹、预测或粒子记录 |
| `acafc97`、`a288875`、`3834fb3` | [跨架构与历史分片](cross_architecture/README.md) | E13 长训、E31、E32、E33、E36 的依赖和启动、架构估计器、全轨道输入重建 |
| `74e4044`、`a5c9feb` | [11 月专题](november/README.md) | 几何、共识、训练控制、延伸实验及 E39、E40；与旧快照按来源对应 |
| `cd64c78`、`7f65e17` | [体积曲线和特征学习](volume_features/README.md) | 54 张公开表对应的采样、积分、训练、干预和分析 |
| `9a0cb10`、`e538e44` | [逻辑门与范数](gates_norms/README.md) | 20 张公开表对应的枚举、连续积分、优化器、尺度与测度实验 |
| `85db790` | [TinyStories](tinystories/README.md) 与 [合成任务](rule_restrictions/README.md) | 见上方两个独立运行目录 |

四份历史源码包均保留目录间引用关系，附逐文件清单。**请分别按各自说明展开到新目录**，不要混合解压覆盖已有实验。若依赖 4-bit 全轨道分片，先看跨架构一节；12 月几何和体积部分还会用到 11 月的径向采样输出。历史实验有些需要编译器、公开外部数据或指定显卡，不能仅靠系统默认 Python 运行。原运行的设备编号不代表本机空闲设备。

## 验收范围

- 核对时固定 Git 中的表和原报告，不用新结果替换它们。保留历史预注册、事后分析、算法近似及未达标情况的区别。对少数无法逐字节确认的版本及重建入口，见各组说明。
- 本次用历史输入复算六项后处理，核对 74 张静态研究表、规则实验指纹和已发布的续写；另做了部分 CPU 小样、源码及打包检查。没有把这些检查当成从头重跑所有 GPU 实验。
- 不随仓库复制大数据集、全部历史断点、外部模型或会话。重新采样可能得到不同轨迹；外部评分需要独立输入。请记录软件版本、数据划分、随机种子、设备、精度、计算预算和运行偏差。
