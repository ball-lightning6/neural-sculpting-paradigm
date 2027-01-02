# Neural K 静态网页

## 直接阅读

双击打开：

```text
site/index.html
```

页面组成：

- `site/index.html`：研究主文；
- `site/theory-core.html`：只保留最终命题与必要公式的独立理论核心；
- `site/static-volume.html`：静态体积与内部实现，含四位回测、卷积、连通器、排序与规则对决；
- `site/static-features.html`：特征学习与可解释性，含五位干预、复用机制与 MNIST 对照；
- `site/mnist-cnn-features.html`：独立实验，24 个 SMC 池与 SGD、Adam 的笔迹响应、通道干预和初始化对照；

- `site/tinystories.html`：SMC、SGD 与 AdamW 的同损失语言模型展示，含可切换的原文对照；
- `site/rule-restrictions.html`：E23 的同题变体补充，固定输入、叠加规则与反例；
- `site/interpretability.html`：分布式计算、简单性偏置、可解释性与表达长度的关系，含 `#dual-reference` 双参照网络示范。
- `site/experiments/index.html`：E01–E40 实验索引；
- `site/experiments/e01.html` 至 `e40.html`：实验详情；
- `site/references.html`：明确引用、完整书目信息与论文原文入口；
- `site/evidence-ledger.html`：完整证据总账。
- `site/post-upload-*.html`：严格概率语言、MDL、架构估计和增量材料；
- `site/width-double-descent.html`：容量轴、时间轴双下降解释与E38证据；
- `site/complexity-methods.html`：给定规则与训练快照的两种复杂度测量方案，尚未新增验证实验；
- `site/ait-connections.html`：神经网络泛化与算法信息论主线，连接复杂度、共享结构、信息增益和数据量相变；
- `site/research-updates.html`：2026-10-27之后的工作总览，连接五组新证据报告；
- `site/interpretation-update.html`：测度、末层缩放、幅度正则、复杂度与预测之间的概念修订；
- `site/update-*.html`：几何、辅助监督、共识、训练控制与相关工作五个专题；
- `site/epilogue.html`：从神经网络的压缩能力到大语言模型的智能，标为机制假说；
- `site/en/`：对应英文版本；当前共152个中英文HTML页面，每页可切换语言并保持当前页面。

2027-01-02：MNIST CNN 实验另设双语页，与 E39 和静态特征专题互链，不改变历史编号。页内 `#loss-sweep` 为四档训练 CE、`#sweep-init` 为同初值对照。完整程序和软快照保留方式见 [复现说明](reproduction/mnist_cnn_features/README.md)。运行 `python assets/mnist_cnn_features/check.py` 复算公开统计，`python assets/mnist_cnn_features/figures.py` 重绘十组图。构建分别生成源码与结果 ZIP。

2026-12-27：三个独立双语专题从首页、研究进展、实验索引和总账进入，不占用新的实验编号。语言模型结语连到 TinyStories；E23、复杂度测量方法和 MDL 推导连到样本量实验；静态特征与算法信息论连到可解释性讨论。三页分别有可独立运行的 `assets/<专题目录>/check.py` 和下载包。续写控件使用本地静态数据，无需服务器。5,850 条续写包括事后选出的温度展示，不能据此替换原始评估。

2026-12-21 收尾：`epilogue_{zh,en}.md` 是双语结语，对应 `site/epilogue.html` 与 `site/en/epilogue.html`，不新增实验编号。算法信息论页 `#neural-dialects` 与 `#parity-construction` 补充了神经表示与规模例子。首页、理论核心和静态体积页 `#derivations` 标明数学形式化与作者审阅范围。

2026-12-24 补入 12 月 14 日的范数检验。中英文 `static-volume.html#sgd-norm` 从球面成本解释条件半径，再比较 SGD 首次达标的排序与绝对值。E37 和双下降 2.3 均有入口。`norm_*.csv` 七张表区分总体标定、分层先验、优化器和实际初始化。复核包的 `check.py` 从 11 类校准表重算尺度与倍率，检查 22 类和另 64 类结果，不需要本地训练文件。

静态体积与静态特征学习两个专题现分别有 50 和 24 张表。`static-volume.html#shared-feasibility` 区分外部相关性界、项目推导与小网络测量；`static-features.html#complements` 和 `#same-sign` 给出联合关系和读出控制。更新资料从原始研究表中选列，包含事后对照与告警说明，不包含内部聊天或工作目录。

`static-volume.html#logic-gates` 补充可微逻辑门（DLGN）对照和一组双语图，`ait-connections.html#useful-bias` 讨论偏好的适用范围。复核包中的 `gate_rules.csv`、`gate_windows.csv`、`gate_votes.csv` 对应同题对照、精度和投票读出。`check.py` 可独立枚举三门树与五门网络，连续部分只核验公开汇总。

2026-12-20 的两个独立专题由 `static_volume_{zh,en}.md`、`static_features_{zh,en}.md` 生成，不占实验编号。首页、最新进展和理论核心均有入口。E34 链接到等预算换边的规则对决，E38 链接到双下降页的半径与宽度补充。

两个专题各有一套公开材料，目录为 `assets/static_volume/`、`assets/static_features/`。各目录中的 `guide_zh.md` 与 `guide_en.md` 说明表的单位、筛查和证据边界。普通构建使用已生成的图片，按 `build_site.py` 中的白名单生成各自的 `evidence.zip`，不读取内部研究目录。复算使用 NumPy 和 SciPy，重绘另需 Matplotlib 和中文字体：

```bash
python assets/static_volume/check.py
python assets/static_features/check.py
python assets/static_volume/figures.py
python assets/static_features/figures.py
```

在任一解压目录也可运行 `python check.py` 或 `python figures.py`。检查针对公开汇总、解析例子和构造，不会重新训练或执行整网 SMC。

这两份10月理论增补仅接入网站，不加入正式论文或PDF。E38单列在实验索引中；MNIST探索性对照没有被标成已完成的严格文献复现。

2026-10-27更新沿用原编号：E36追加CV/SGD/Adam/STP/G&C对照，E31追加f/g幅度干预，E33追加独立复杂度校准，E37追加固定半径测度，E32追加跨层记忆与诊断。各页保留旧正文并提供`#update-20261027`直达链接；实验索引仍为38项。理论核心新增六个开放问题，主文、增量总览与证据总账同步中英文摘要。新增英文须逐段对应中文，不能只保留摘要。

2026-10-30的AIT主线页以`ait_connections_zh.md`和`ait_connections_en.md`为源，从研究主文、理论核心、增量总览和参考文献进入。两种语言的段落、标题、表格数值和公式纳入校验；该页不并入正式论文，也不新增实验编号。

2026-11-07整理截至11月6日的工作，按作者最新范围保留7对新增页面，回接已有实验编号和主干理论。新增源稿为两个根目录主题稿与`supplementary/updates_20261106/`内五组报告；构建器只复制各组顶层白名单小文件与双语README，生成稳定元数据的ZIP下载包，不递归复制缓存、checkpoint或私有原始结果。相关实验页带`#update-20261106`入口。尚未实施的新设想、近期含噪时间双下降及5bit条件SMC探索暂不公开，原始记录保留本地；入选证据的必要边界仍保留。本轮不更改正式论文或恢复实验。

正文、图片、导航和实验搜索均为本地静态资源。公式使用 MathJax CDN，首次渲染公式时需要联网。

## 从头重做实验

[复现目录](reproduction/README.md) 按实验列出生成程序、依赖、参数和复核边界。TinyStories 与规则变体各有独立的 `source.zip`（生成程序）及 `evidence.zip`（已发布结果和复核）；双参照网络把两者放在同一份 `assets/interpretability/evidence.zip`。网站构建只读取白名单文件，不启动实验、不发布本机运行目录。改动源文件后要同步重建页面及下载包。

## 重新生成

```bash
pip install -r web_requirements.txt
python format_evidence_ledger.py
python build_site.py
python validate_site.py
python validate_recent_site.py --public-only
```

请先构建再验证，避免不同系统的文本换行与旧 ZIP 不一致。最后一步用公开指纹核对 11 月的源码包，报告中的 `unchanged_reports` 为 `null`。不带 `--public-only` 时仍需作者保留的报告和工作目录，另外做逐字节核验。

`build_site.py`以 Markdown 文档为唯一内容源，重新构建 `site/`。不要直接编辑生成的 HTML；内容修改应写回 `short_paper_zh.md` 或对应实验目录中的 Markdown。

`format_evidence_ledger.py`只在完整句子之间增加空行，并在写入前验证去除空白后的全部字符与原文一致；它不会改写总账内容。

`validate_site.py`检查：

- 当前中英文 HTML 页面是否齐全；
- 结语的双语源稿、语言切换、清单、理论入口和数学推导分工说明是否齐全；
- 本地链接、图片、脚本和页内锚点是否存在；
- 实验索引是否包含 40 张卡片；
- 静态体积与静态特征学习两个专题的入口与互链、章节、图表语言与顺序、双语源稿、公开复核包内容，以及 E34、E38 支线锚点是否一致；
- 主文是否链接 E01–E38，并包含关键结果图；
- 历史 E01–E30 页是否包含概览、动机和结果分区，E31–E38 是否有完整报告；
- 中英文标题编号、表格、图片、公式和代码块结构是否对应。
- 正式短论文中英文源稿是否有整段缺失、公式不对应，以及行内LaTeX分隔符是否被正确保护。
- 本轮五份增补源稿的中英文段落、标题、表格数值、公式、代码块和图片是否对应，以及旧实验页是否确实包含更新锚点。
- AIT主线双语源稿是否逐段结构对应，三个主要入口是否连到对应语言的新页，以及公开Markdown源稿是否已生成。
- 11月7对主题源稿与页面是否对应、主题资产是否可访问、manifest是否保留38个实验编号，以及相关旧实验是否接入新证据。
