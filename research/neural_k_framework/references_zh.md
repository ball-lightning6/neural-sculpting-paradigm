# 参考文献与本站引用关系

> 本页只收录当前网页明确提及或直接依赖的方法与理论工作。论文地址优先使用期刊、会议、PMLR、JMLR、OpenReview、ML Anthology 或 arXiv 原始页面。

## 2026-11-06 定向复核入口 {#related-work-update-20261106}

[相关工作增补](update-related-work.html)按对象、条件和与本研究的关系整理17项工作，并记录主来源、作者、版本日期、实际核对范围及访问限制；核查日期为2026-11-06至2026-11-07。它是定向正文核对，不是穷尽综述、实验复现或全部定理的证明审计。该报告的 R01--R17 是独立编号，不替代本页 R01--R42。

| 比较轴 | 已核实的工作 | 本站采用的边界 |
|---|---|---|
| loss-aware 函数质量与局部体积 | Mingard（2021、2025）、Yang、Zhang、Scherlis/Belrose | 已有 CE/MSE、连续 loss 联合态密度和行为 cutoff 比较，不能声称此前无人考虑 loss。薄层、累计质量、局部邻域与完整函数质量不是同一对象。 |
| 随机相容解与优化器差异 | Buzaglo、Peleg/Hein、Alexander、Pakman | 随机相容预测器的泛化有条件保证；Peleg 分析归一化 loss/margin，Alexander 已使用连续 MSE 接受事件。不能把所有反例都归因于未控制 loss，也不能把特定二值网络的数据量趋势当作普遍静态等价。 |
| 预测共识、校准与数据划分 | Jordan、Jiang、Tian 等的 anti-grokking | 区分逐点频率、联合预测和单模型准确率；校准与独立性有适用条件。anti-grokking 的干预是让对称输入对同属训练或验证分区，不是简单调低 loss。 |
| AIT 方法定位 | Shaw、QuBD、Approximate Solomonoff、DeMoss、LMN | 编码目标、量化权重代理、序列预测近似、loss 容差压缩和局部线性计算计数分别定位；最短表示、某组权重的码长、函数总质量和收缩斜率不能直接互换。 |

本研究可比较的内容是有限协议下的函数质量 profile、fixed-D 竞争、幅度与测度干预及真实训练预测，不是“首次把 loss 或 AIT 引入神经泛化”。增补保留核对不到的范围，不以引用量或标题中的强措辞替代证据。

## 一、函数先验、参数到函数映射与简单性偏置

### R01 · Dingle、Camargo 与 Louis（2018）

Kamaludin Dingle, Chico Q. Camargo, Ard A. Louis. **Input–Output Maps Are Strongly Biased Towards Simple Outputs.** *Nature Communications* 9, 761 (2018). DOI: 10.1038/s41467-018-03101-6.

- [Nature Communications 原文](https://www.nature.com/articles/s41467-018-03101-6)
- **本站引用关系**：一般 input-output map 的简单输出偏置前史；同时提醒这种关系主要给出概率上界，简单输出不保证一定高概率。

### R02 · Valle-Pérez、Camargo 与 Louis（2019）

Guillermo Valle-Pérez, Chico Q. Camargo, Ard A. Louis. **Deep Learning Generalizes Because the Parameter-Function Map Is Biased Towards Simple Functions.** *ICLR 2019*.

- [arXiv:1805.08522](https://arxiv.org/abs/1805.08522)
- **本站引用关系**：神经网络参数到函数映射产生非均匀函数先验的直接前作；也是函数空间 PAC-Bayes 解释的重要来源。

### R03 · Mingard 等（2019）

Chris Mingard, Joar Skalse, Guillermo Valle-Pérez, David Martínez-Rubio, Vladimir Mikulik, Ard A. Louis. **Neural Networks Are a Priori Biased Towards Boolean Functions with Low Entropy.** arXiv (2019).

- [arXiv:1909.11522](https://arxiv.org/abs/1909.11522)
- **本站引用关系**：说明 Boolean 函数先验的低熵偏置，并在固定输出熵后继续观察结构复杂度偏好。

### R04 · Mingard 等（2021）

Chris Mingard, Guillermo Valle-Pérez, Joar Skalse, Ard A. Louis. **Is SGD a Bayesian Sampler? Well, Almost.** *Journal of Machine Learning Research* 22(79):1–64 (2021).

- [JMLR 正式页面](https://www.jmlr.org/papers/v22/20-676.html)
- **本站引用关系**：与本站多 seed 函数分布最直接的前作；已区分 MSE/CE 对应的 posterior 估计，支持静态 Bayesian function posterior 的一阶预测力，同时明确保留 optimizer 和超参数造成的二阶偏差。

### R05 · Mingard 等（2025）

Chris Mingard, Henry Rees, Guillermo Valle-Pérez, Ard A. Louis. **Deep Neural Networks Have an Inbuilt Occam’s Razor.** *Nature Communications* 16, 220 (2025).

- [Nature Communications 原文](https://www.nature.com/articles/s41467-024-54813-x)
- **本站引用关系**：E04 复用其 7-bit Boolean、深层 tanh 与 advSGD 核心协议，并延长首次零训练错误后的观察时间。该文已分析候选数量、单函数概率与数据过滤的竞争，补充材料也比较 CE/MSE 和尺度；不能将它概括为未考虑 loss。

### R06 · Mingard 等（2025）

Chris Mingard, Lukas Seier, Niclas Göring, Andrei-Vlad Badelita, Charles London, Ard A. Louis. **Characterising the Inductive Biases of Neural Networks on Boolean Data.** arXiv (2025).

- [arXiv:2505.24060](https://arxiv.org/abs/2505.24060)
- **本站引用关系**：最接近“架构是一种程序语言”的近期布尔函数工作；其离散网络与 DNF 对应为 Neural K 的架构相对性提供直接对照。

## 二、Grokking、核极限与特征学习

### R07 · Power 等（2022）

Alethea Power, Yuri Burda, Harri Edwards, Igor Babuschkin, Vedant Misra. **Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.** arXiv (2022).

- [arXiv:2201.02177](https://arxiv.org/abs/2201.02177)
- **本站引用关系**：确立小型算法数据上“先记忆、后延迟泛化”的原始现象和数据量轴。

### R08 · Nanda 等（2023）

Neel Nanda, Lawrence Chan, Tom Lieberum, Jess Smith, Jacob Steinhardt. **Progress Measures for Grokking via Mechanistic Interpretability.** arXiv (2023).

- [arXiv:2301.05217](https://arxiv.org/abs/2301.05217)
- **本站引用关系**：把模加法 grokking 分解为记忆、Fourier 电路形成和 cleanup 的连续过程；是本站“表面突变可以有连续内部坐标”的重要对照。

### R09 · Jacot、Gabriel 与 Hongler（2018）

Arthur Jacot, Franck Gabriel, Clément Hongler. **Neural Tangent Kernel: Convergence and Generalization in Neural Networks.** *NeurIPS 2018*.

- [arXiv:1806.07572](https://arxiv.org/abs/1806.07572)
- **本站引用关系**：E05 的解析无限宽固定核基线；用于判断固定 kernel 已足够时，真实有限网络是否仍会重组特征。

### R10 · Soudry 等（2018）

Daniel Soudry, Elad Hoffer, Mor Shpigel Nacson, Suriya Gunasekar, Nathan Srebro. **The Implicit Bias of Gradient Descent on Separable Data.** *Journal of Machine Learning Research* 19(70):1–57 (2018).

- [JMLR 正式页面](https://www.jmlr.org/papers/v19/18-188.html)
- **本站引用关系**：说明零分类错误以后 logistic/cross-entropy 仍会推动 margin 方向；它是“post-fit loss 继续下降”必须区分的窄机制。

### R11 · Göring 等（2025）

Niclas Alexander Göring, Charles London, Abdurrahman Hadi Erturk, Chris Mingard, Yoonsoo Nam, Ard A. Louis. **Feature Learning Is Decoupled from Generalization in High Capacity Neural Networks.** arXiv (2025).

- [arXiv:2507.19680](https://arxiv.org/abs/2507.19680)
- **本站引用关系**：直接触发 E05 对 feature-learning strength 与泛化收益的拆分；提醒表示变化大不等于变化对目标有用。

### R12 · Kornblith 等（2019）

Simon Kornblith, Mohammad Norouzi, Honglak Lee, Geoffrey Hinton. **Similarity of Neural Network Representations Revisited.** *ICML 2019*, PMLR 97:3519–3529.

- [PMLR 正式页面](https://proceedings.mlr.press/v97/kornblith19a.html)
- **本站引用关系**：E05 使用 centered kernel alignment（CKA）比较隐藏表示和经验 NTK；CKA 只是相似性仪器，不自动等于压缩或任务相关性。

## 三、算法信息、MDL、PAC-Bayes 与自由能

### R13 · Solomonoff（1964）

Ray J. Solomonoff. **A Formal Theory of Inductive Inference, Part I and Part II.** *Information and Control* 7 (1964).

- [ML Anthology 原文入口](https://mlanthology.org/misc/1964/solomonoff1964misc-formal/)
- **本站引用关系**：为“有限证据下偏好短程序”提供理想化算法概率参照；本站不主张有限神经网络或SGD精确实现通用Solomonoff mixture。单次采样与deep ensemble的混合预测对应见[相关讨论](ait-connections.html#deep-ensemble-prediction)。

### R14 · Kolmogorov（1965）

A. N. Kolmogorov. **Three Approaches to the Quantitative Definition of Information.** *Problems of Information Transmission* 1(1):1–7 (1965; Russian original 3–11).

- [MathNet 原文页面](https://www.mathnet.ru/eng/ppi68)
- **本站引用关系**：提供参考机相对的描述复杂度与不变性定理背景；Neural K 只被称为协议相对候选量。

### R15 · Grünwald（2004）

Peter Grünwald. **A Tutorial Introduction to the Minimum Description Length Principle.** arXiv (2004).

- [arXiv:math/0406077](https://arxiv.org/abs/math/0406077)
- **本站引用关系**：用于区分 two-part code、NML、prequential coding 与 Bayesian 方法，避免把 MDL 当成“SGD 自动最小化程序长度”的口号。

### R16 · Blier 与 Ollivier（2018）

Léonard Blier, Yann Ollivier. **The Description Length of Deep Learning Models.** *NeurIPS 2018*.

- [NeurIPS 正式页面](https://proceedings.neurips.cc/paper_files/paper/2018/hash/3b712de48137572f3849aabd5666a4e3-Abstract.html)
- **本站引用关系**：用 variational 与 prequential code 实测深网描述长度；是 E22 把逐样本 surprise 与端点成本连接时的重要方法参照。

### R17 · McAllester（1999）

David A. McAllester. **PAC-Bayesian Model Averaging.** *COLT 1999*.

- [ACM DOI 页面](https://doi.org/10.1145/307400.307435)
- **本站引用关系**：函数先验路线用 PAC-Bayes 把先验/后验质量与泛化界连接起来；本站没有从该界推出 loss-profile 排名。

### R18 · Levin、Tishby 与 Solla（1989）

Esther Levin, Naftali Tishby, Sara A. Solla. **A Statistical Approach to Learning and Generalization in Layered Neural Networks.** *COLT 1989*, pp. 245–260. DOI: 10.1016/B978-0-08-094829-4.50020-9.

- [ML Anthology 正式条目与原文](https://mlanthology.org/colt/1989/levin1989colt-statistical/)
- **本站引用关系**：早已把固定架构网络写成 Gibbs ensemble，并连接预测、自由能和 predictive MDL；本站不把“神经网络自由能”作为首创。

## 四、平坦性、局部熵与奇异学习理论

### R19 · Hochreiter 与 Schmidhuber（1997）

Sepp Hochreiter, Jürgen Schmidhuber. **Flat Minima.** *Neural Computation* 9(1):1–42 (1997). DOI: 10.1162/neco.1997.9.1.1.

- [DOI / MIT Press 页面](https://doi.org/10.1162/neco.1997.9.1.1)
- **本站引用关系**：把宽低误差权重区域与 MDL/泛化联系起来；本站强调参数平坦度具有坐标依赖性，不能直接替代函数体积。

### R20 · Chaudhari 等（2017）

Pratik Chaudhari, Anna Choromanska, Stefano Soatto, Yann LeCun, Carlo Baldassi, Christian Borgs, Jennifer Chayes, Levent Sagun, Riccardo Zecchina. **Entropy-SGD: Biasing Gradient Descent Into Wide Valleys.** *ICLR 2017*.

- [arXiv:1611.01838](https://arxiv.org/abs/1611.01838)
- **本站引用关系**：以 local entropy 偏好宽谷；与本站静态参数质量相邻，但测量对象和优化协议不同。

### R21 · Watanabe（2009）

Sumio Watanabe. **Algebraic Geometry and Statistical Learning Theory.** Cambridge University Press (2009). DOI: 10.1017/CBO9780511800474.

- [Cambridge DOI 页面](https://doi.org/10.1017/CBO9780511800474)
- **本站引用关系**：Singular Learning Theory / RLCT 的基础来源；用于比较奇异模型证据和自由能渐近，不被等同为函数 Kolmogorov complexity。

### R22 · Lau 等（2025）

Edmund Lau, Zach Furman, George Wang, Daniel Murfet, Susan Wei. **The Local Learning Coefficient: A Singularity-Aware Complexity Measure.** *AISTATS 2025*, PMLR 258:244–252.

- [PMLR 正式页面](https://proceedings.mlr.press/v258/lau25a.html)
- **本站引用关系**：提供可扩展估计的局部学习系数；是未来比较 Neural K-profile 局部斜率、RLCT/LLC 与 margin core 的直接方法邻居。

## 五、主动学习的经典来源

### R23 · Seung、Opper 与 Sompolinsky（1992）

H. Sebastian Seung, Manfred Opper, Haim Sompolinsky. **Query by Committee.** *COLT 1992*. DOI: 10.1145/130385.130417.

- [ACM DOI 页面](https://doi.org/10.1145/130385.130417)
- **本站引用关系**：E21 以多 seed 分歧选择信息量高的未见输入，是版本空间 committee 查询思想的神经函数分布版本。

## 六、有限宽神经网络的现代统计力学

### R24 · Pacelli 等（2023）

R. Pacelli, S. Ariosto, M. Pastore, F. Ginelli, M. Gherardi, P. Rotondo. **A Statistical Mechanics Framework for Bayesian Deep Neural Networks Beyond the Infinite-Width Limit.** *Nature Machine Intelligence* 5 (2023).

- [Nature Machine Intelligence 原文](https://www.nature.com/articles/s42256-023-00767-6)
- **本站引用关系**：给出有限宽 Bayesian 深网超越 NNGP/无限宽极限的统计力学修正；用于说明现代定量理论可以解析特定模型，但不能自动替代本站对普通优化器和完整函数分布的实验测量。

## 七、AGI、自由能与认知理论

### R25 · Hutter（2007）

Marcus Hutter. **Universal Algorithmic Intelligence: A Mathematical Top-Down Approach.** In *Artificial General Intelligence*, Springer, pp. 227–290 (2007).

- [arXiv:cs/0701125](https://arxiv.org/abs/cs/0701125)
- **本站引用关系**：AIXI 把 Solomonoff 通用归纳与序贯行动、奖励最大化结合；用于说明本站目前只有归纳层，没有完整智能体闭环。

### R26 · Schmidhuber（2008）

Jürgen Schmidhuber. **Driven by Compression Progress: A Simple Principle Explains Essential Aspects of Subjective Beauty, Novelty, Surprise, Interestingness, Attention, Curiosity, Creativity, Art, Science, Music, Jokes.** arXiv preprint (2008).

- [作者提供的原始 PDF](https://people.idsia.ch/~juergen/driven2008.pdf)
- **本站引用关系**：把好奇心奖励定义为压缩能力的进步，而非静态可压缩度；与本站的逐样本自由能增量和主动 disagreement 查询相邻。

### R27 · Friston 与 Kiebel（2009）

Karl Friston, Stefan Kiebel. **Predictive Coding under the Free-Energy Principle.** *Philosophical Transactions of the Royal Society B* 364:1211–1221 (2009). DOI: 10.1098/rstb.2008.0300.

- [PubMed Central 原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC2666703/)
- **本站引用关系**：Free Energy Principle / predictive coding 的代表性入口；与本站共享 variational free-energy 数学，但隐藏变量、感知与行动对象不同。

### R28 · Catoni（2007）

Olivier Catoni. **PAC-Bayesian Supervised Classification: The Thermodynamics of Statistical Learning.** IMS Lecture Notes–Monograph Series 56 (2007).

- [arXiv:0712.0248](https://arxiv.org/abs/0712.0248)
- **本站引用关系**：用 Gibbs posterior、温度和 KL 复杂度连接经验风险与泛化；本站进一步做完整函数分解，但不由 PAC-Bayes 自动推出 profile。

### R29 · Watanabe（2013）

Sumio Watanabe. **A Widely Applicable Bayesian Information Criterion.** *Journal of Machine Learning Research* 14:867–897 (2013).

- [JMLR 原文 PDF](https://jmlr.csail.mit.edu/papers/volume14/watanabe13a/watanabe13a.pdf)
- **本站引用关系**：WBIC/RLCT 是奇异模型自由能渐近的可计算入口；可能用于未来推导低-loss 体积收缩指数。

### R30 · Seung、Sompolinsky 与 Tishby（1992）

H. Sebastian Seung, Haim Sompolinsky, Naftali Tishby. **Statistical Mechanics of Learning from Examples.** *Physical Review A* 45:6056–6091 (1992). DOI: 10.1103/PhysRevA.45.6056.

- [Physical Review A 原文页面](https://journals.aps.org/pra/abstract/10.1103/PhysRevA.45.6056)
- **本站引用关系**：经典 teacher–student 学习统计力学；用于界定“温度、样本数与泛化相变”早已有严格先例。

### R31 · Voita 与 Titov（2020）

Elena Voita, Ivan Titov. **Information-Theoretic Probing with Minimum Description Length.** *EMNLP 2020*.

- [ACL Anthology 原文](https://aclanthology.org/2020.emnlp-main.14/)
- **本站引用关系**：用 online codelength 代替单点 probe accuracy；与未来按隐藏层测条件自由能/计算压力的路线相邻。

### R32 · Tishby、Pereira 与 Bialek（2000）

Naftali Tishby, Fernando C. Pereira, William Bialek. **The Information Bottleneck Method.** Allerton Conference / arXiv (2000).

- [arXiv:physics/0004057](https://arxiv.org/abs/physics/0004057)
- **本站引用关系**：定义输入信息压缩与目标相关信息保留的互信息权衡；压缩对象不同于完整函数参数体积。

### R33 · Saxe 等（2018）

Andrew M. Saxe et al. **On the Information Bottleneck Theory of Deep Learning.** *ICLR 2018*.

- [OpenReview 原文](https://openreview.net/forum?id=ry_WPG-A-)
- **本站引用关系**：说明所谓逐层“压缩阶段”依赖激活和测量条件，不是所有深网训练的普适现象。

### R34 · Kolchinsky、Tracey 与 Van Kuyk（2018）

Artemy Kolchinsky, Brendan D. Tracey, Steven Van Kuyk. **Caveats for Information Bottleneck in Deterministic Scenarios.** arXiv (2018).

- [arXiv:1808.07593](https://arxiv.org/abs/1808.07593)
- **本站引用关系**：指出确定性连续映射和确定性标签下 Information Bottleneck 可退化；本项目的精确规则任务正需要这一边界。

## 八、Bayesian Surprise 与主动信息增益

### R35 · Itti 与 Baldi（2009）

Laurent Itti, Pierre Baldi. **Bayesian Surprise Attracts Human Attention.** *Vision Research* 49(10):1295–1306 (2009). DOI: 10.1016/j.visres.2008.09.007.

- [PubMed Central 原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC2782645/)
- **本站引用关系**：用更新前后模型分布的 KL 定义 Bayesian surprise；理论核心第6节把它具体化为完整 hard-function 分布，并证明实际标签 surprisal 等于 hard posterior 信息增益。

### R36 · Houlsby 等（2011）

Neil Houlsby, Ferenc Huszár, Zoubin Ghahramani, Máté Lengyel. **Bayesian Active Learning for Classification and Preference Learning.** arXiv (2011).

- [arXiv:1112.5745](https://arxiv.org/abs/1112.5745)
- **本站引用关系**：BALD 用标签与参数/假设之间的互信息选择查询；本站在确定性函数极限下把它连接到 predictive entropy、低 agreement 与 E21 的 disagreement 选样。

## 九、Grokking熵地形补充

### R37 · Zhang 等（2025）

Xiaotian Zhang, Yue Shang, Entao Yang, Ge Zhang. **Is Grokking a Computational Glass Relaxation?** *NeurIPS 2025*.

- [NeurIPS正式论文](https://proceedings.neurips.cc/paper_files/paper/2025/file/92f67b9047fa7a43d7506054b5f0ec6a-Paper-Conference.pdf)
- [arXiv:2505.11411](https://arxiv.org/abs/2505.11411)
- **本站引用关系**：用Wang--Landau方法观测模运算Transformer的训练loss--测试准确率熵图，并在所测任务中用无显式正则的WanD找到高范数泛化解，作为静态熵优势与动力学干预的外部对照。已核对的 arXiv v5 须区分正文训练-loss驱动的 WanD 与附录按测试准确率设混合权重的方案，不能一概称为无测试反馈。E30只在更小系统中澄清显式L2如何改变同一静态函数竞争；版本与范围见[相关工作增补](update-related-work.html)。

## 十、算法信息论主线与预测统计

### R38 · Leonid Levin（1984）

Leonid A. Levin. **Randomness Conservation Inequalities; Information and Independence in Mathematical Theories.** *Information and Control* 61(1):15–37 (1984).

- [作者原文](https://www.cs.bu.edu/fac/lnd/pdf/inf.pdf)
- **本站引用关系**：为算法概率、编码与信息不增提供背景；[算法信息论主线](ait-connections.html)据此连接描述经济性与生成质量，不宣称任意神经测度满足通用编码定理。

### R39 · Gács、Tromp 与 Vitányi（2001）

Péter Gács, John Tromp, Paul M. B. Vitányi. **Algorithmic Statistics.** *IEEE Transactions on Information Theory* 47(6):2443–2463 (2001).

- [arXiv:math/0006233](https://arxiv.org/abs/math/0006233)
- **本站引用关系**：用模型描述与模型到数据的残差描述，连接共享结构、规则与记忆；不把有限随机训练集自动认定为不可压缩。

### R40 · Tadaki（2008）

Kohtaro Tadaki. **A statistical mechanical interpretation of algorithmic information theory.** arXiv:0801.4194 (2008).

- [arXiv原文](https://arxiv.org/abs/0801.4194)
- **本站引用关系**：提供调节程序长度惩罚的明确加权模型，作为偏置强度的概念参照；不将BCE或神经幅度直接等同其温度。

### R41 · Jordan（2023）

Keller Jordan. **On the Variance of Neural Network Training with respect to Test Sets and Distributions.** arXiv:2304.01910 (2023; revised 2024).

- [arXiv原文](https://arxiv.org/abs/2304.01910)
- **本站引用关系**：帮助区分系综平均准确率与单次训练表现，说明预测平均值还需考虑测试点错误相关性和训练间方差；不据此保证任意任务都集中。

### R42 · Jiang 等（2021）

Yiding Jiang, Vaishnavh Nagarajan, Christina Baek, J. Zico Kolter. **Assessing Generalization of SGD via Disagreement.** arXiv:2106.13799 (2021; revised 2022).

- [arXiv原文](https://arxiv.org/abs/2106.13799)
- **本站引用关系**：将无标签分歧与外部测试错误联系到系综校准条件；高agreement本身不自动保证正确泛化。

## 十一、联合压缩与条件描述成本

### R43 · Benedetto、Caglioti与Loreto（2002） {#language-trees-zipping}

Dario Benedetto, Emanuele Caglioti, Vittorio Loreto. **Language Trees and Zipping.** *Physical Review Letters* 88(4):048702 (2002). DOI: 10.1103/PhysRevLett.88.048702.

- [原论文](https://arxiv.org/abs/cond-mat/0108530)
- **本站引用关系**：[E39相关讨论](experiments/e39.html#conditional-code-cost)借用追加数据的编码成本作为背景依赖的参照。实际gzip增量、相对熵估计与Neural K差值不是同一个测量，文本相似性也不独立证明历史亲缘。
- 导读：[3Blue1Brown系列第二期](https://www.youtube.com/watch?v=GlYgs6v2YfU)；数学方法引用以上原论文。

### R44 · Grünwald与Vitányi（2004） {#shannon-kolmogorov}

Peter Grünwald, Paul Vitányi. **Shannon Information and Kolmogorov Complexity.** arXiv:cs/0410002 (2004).

- [原论文](https://arxiv.org/abs/cs/0410002)
- **本站引用关系**：E39使用其条件前缀复杂度链式关系与算法互信息定义，区分具体对象的描述成本和分布平均量；不把任意神经先验当作通用算法概率。

## 十二、分布距离与架构比较方法

### R45 · Endres与Schindelin（2003） {#js-distance}

Dominik M. Endres, Johannes E. Schindelin. **A New Metric for Probability Distributions.** *IEEE Transactions on Information Theory* 49(7):1858–1860 (2003). DOI: 10.1109/TIT.2003.813506.

- [作者机构原文入口](https://research-repository.st-andrews.ac.uk/handle/10023/1591)
- **本站引用关系**：[E33架构距离讨论](experiments/e33.html#architecture-distance)采用JS散度平方根的度量性质；没有把JS散度本身或非对称KL直接称为度量。

### R46 · UC Berkeley STAT260讲义 {#tv-wasserstein}

**Lectures 15–16: Resilience Beyond TV Distance.** UC Berkeley STAT260课程讲义，文件未标年份。

- [课程原文](https://www.stat.berkeley.edu/~jsteinhardt/stat260/notes/lect15.pdf)
- **本站引用关系**：E33区分TV的事件概率差与Wasserstein的最优运输成本，说明后者必须先指定函数或联合输出之间的基础距离。

## 十三、范数、Grokking与宏观训练规律

### R47 · Liu、Michaud与Tegmark（2023） {#omnigrok}

Ziming Liu, Eric J. Michaud, Max Tegmark. **Omnigrok: Grokking Beyond Algorithmic Data.** ICLR 2023；arXiv:2210.01117v2。

- [原论文](https://arxiv.org/html/2210.01117v2)
- **本站引用关系**：固定范数下优化得到的降维LU地形，是范数影响grokking及过低范数欠拟合的重要先例；代表解不等于整组实现的静态体积。[相关工作比较](update-related-work.html#omnigrok)

### R48 · Bu、Xu与Mao（2026） {#convex-dominance}

Zhiqi Bu, Shiyun Xu, Jialin Mao. **Convex Dominance in Deep Learning I: A Scaling Law of Loss and Learning Rate.** arXiv:2602.07145v1。

- [原论文](https://arxiv.org/abs/2602.07145)
- **本站引用关系**：启发“非凸微观地形与简洁宏观训练曲线能否共存”的问题；本网站的径向模型是独立构造的兼容性例子，不是该论文的定理或真实网络的体积推导。[数学模型](interpretation-update.html#radial-toy-model)

### R49 · Bu等（2026） {#universal-scaling}

Zhiqi Bu, Junlin Han, Zeyuan Allen-Zhu, Ashok Cutkosky, Aaron Defazio, Mike Lewis, Lin Xiao. **Universal scaling law.** arXiv:2611.35517v1，2026年11月26日。

- [原论文](https://arxiv.org/abs/2611.35517)
- **本站引用关系**：提供训练轨迹宏观规律及凸优化理论作为模型的研究背景；不据此宣称参数地形严格凸，或静态条件函数分布已经被验证。

## 十四、Deep Ensemble与预测边缘化

### R50 · Lakshminarayanan、Pritzel与Blundell（2017） {#deep-ensembles}

Balaji Lakshminarayanan, Alexander Pritzel, Charles Blundell. **Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles.** *Advances in Neural Information Processing Systems* 30 (2017).

- [原论文](https://proceedings.neurips.cc/paper_files/paper/2017/file/9ef2ed4b7fd2c810847ffa5fa85bce38-Paper.pdf)
- **本站引用关系**：[Deep ensemble与混合预测](ait-connections.html#deep-ensemble-prediction)引用其分类预测概率平均，解释等权训练样本如何通过出现频率形成函数质量权重；不将其方法直接等同Solomonoff通用先验。

### R51 · Wilson与Izmailov（2020） {#bayesian-model-averaging}

Andrew Gordon Wilson, Pavel Izmailov. **Bayesian Deep Learning and a Probabilistic Perspective of Generalization.** *Advances in Neural Information Processing Systems* 33 (2020).

- [原论文](https://arxiv.org/abs/2002.08791)
- **本站引用关系**：提供将deep ensemble理解为近似贝叶斯边缘化的文献背景。本站另行检验训练函数分布与loss条件静态质量的对应，不据此宣称训练终点是精确贝叶斯后验样本。[对应讨论](ait-connections.html#deep-ensemble-prediction)
