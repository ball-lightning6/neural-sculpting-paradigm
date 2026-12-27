# TinyStories 同训练 CE 配对复现（85db790）

这里补的是生成实验数据的程序。采样来自原 V9 的 `01_Run` 和 V10 的 `06_Resume_V10` 代码单元，共有内核合并，去掉交互面板；配对来自 1260 轮档的 AdamW、SGD 和读出程序。只需本目录源码、下述依赖和公开语料，不需要原私有 ZIP、旧权重或 notebook。已有结果的离线复核另见 [原数据说明](../../assets/tinystories/guide_zh.md)。

先验判断只用训练 CE：按预抽粒子挑训练步，然后才看测试集。若超差，则该对不能支持同训练 CE 的比较；即便测试 CE 接近，也要独立检查首选一致率、JS 和前文错配，不能据此推出相同分布、独立采样或充分混合。

## 运行边界

若使用网页的“从头运行源码”压缩包，直接进入解压后的目录。上面的相对链接按仓库布局提供；已发布的对照数字、评分与图片在网页另一份复核包中，不是训练输入。

从本目录逐条运行，Python 3.10 以上，不用 `-O`。依赖 NumPy、PyTorch、tokenizers **0.22.2** 和 SciPy（词频分组）。原采样配置记录 Python 3.13.11、PyTorch 2.8.0+cu128、NumPy 2.5.5；原配对记录 PyTorch 2.11.0+cu130、NumPy 2.4.1。版本为历史记录，不保证任意组合都能安装。先用 `python -B smoke.py` 在 CPU 核验合成短序列，无需下载、训练或断点。

- `paths.py` 固定使用脚本旁的新 `work/`。独立重做请用另一份干净目录，勿指向已有结果。采样仅在自身运行目录滚动更新断点和状态；保留锁文件。配对、表格用独占新文件，未实现任意步恢复，中断后不要混用不同运行的中间文件。
- 以下 `--run` 是明确启动正式长任务的开关。使用支持 CUDA 的 PyTorch、可读的 `nvidia-smi`、单独暴露的空闲 GPU（逻辑 `cuda:0`）。原采样限定 RTX 5090、CUDA Graph，V10 建图前至少需 16 GiB 空闲显存；建议磁盘留出 10 GiB 以上。不回退 CPU。原配对用 RTX 3080，移植的 `runtime.py` 保留互斥、核心温度保护、显存检查和等时冷却，不含特定机器的热点及显存结温接口。须另行确保设备监控和功率限制符合本机要求。
- 采样中断一次或在该轮目录创建 `STOP`，等 `status.json` 为 `paused` 且进程退出。续跑前自行移走标记。配对可用 `work/matched/STOP` 停止。不要并行写同一份实验。程序不自动关机、上传、安装或删除文件。

## 1. 准备

公开来源：[TinyStories V2 GPT4 固定版本](https://huggingface.co/datasets/roneneldan/TinyStories/tree/f54c09fd23315a6f9c86f9dc80f725de7d8f9c64)。选以下一种方式：

- 离线：`python prepare.py --raw-dir raw`，在 `raw/` 放 `TinyStoriesV2-GPT4-train.txt` 和 `TinyStoriesV2-GPT4-valid.txt`，至少保留原始前 12 MiB 和 4 MiB，不转换换行。
- 显式联网读取同样的前缀：`python prepare.py --download`。不需要账号或密钥。

校验原字节后跳过两端片段，跨集合去重，种子 20261224 依序洗牌。仅用前 1000 篇训练 ByteLevel BPE（1408 词元），整篇补齐 100 万训练目标（4188 篇，含 EOS）；验证、测试分别用洗牌后 valid 的前、后各 512 篇，共 119050、122549 个目标。写 `work/data/{stories.npz,manifest.json,tokenizer.json,million.json}`，打包前比对原 SHA-256。容器、分词器序列化或版本差异也可能使校验失败，不要直接跳过。

## 2. 采样与分叉

```sh
python sample.py v9 --fork-stage 1109 --run
```

`engine.py` 实现串行与并行前向、梯度和解码。128 宽、4 层、2 头、共享嵌入，1,001,728 参数；模型 FP32，白化位置、动量和归约 FP64，关闭 TF32。V9 种子 2026122417，16 粒子、8 路、64 组，动量保留系数 0.90，CESS 0.80，重采样阈值 0.75。首次从独立标准高斯开始，提前中断才给同一命令加 `--resume`。

检查 `work/run_fresh01/`：原第 1109 轮是 `paused/select`，池均值 3.4575118204、β 约 613856.41。须已留 7.00 至 3.60 十档，仍高于 3.45，所有粒子尚未进 3.35 旧门，β 至少 200000。若设备漂移改变进度，应在新运行用 `--fork-stage` 选择满足这些条件的整轮并记录偏差。V10 只接受完整 `checkpoint.pt`，继承位置、动量、梯度、权重、步长及 RNG；`ce_360.npz` 不是等价起点。保留 V9 整个目录和锁。

```sh
python sample.py v10 --policy base --run
```

原命令配置为目标 **3.00**、`auto`、短测每臂 210 秒，实选 **base**。上面固定该结果，原始全量路径推进，仍做正反核验。要复做计时选核，首次改用 `--policy auto`，可能选出不同方案；检查 `pilot_*/selection.json` 和 `status.json`。短测不带入试验权重。V10 再次执行同一命令自动恢复，不能切换策略。输出 `work/run_v10_300/`，从分叉处平移 logZ，记录 3.45、3.40、3.35 后暂停，不必跑到 3.00。配置的内核标识沿用历史协议，不是移植后源文件的哈希。

两端的 `milestones.json` 指向 `snapshots/ce_NNN.npz`。软阶段首次加权平均训练 CE 不高于档位就保存，按 `SEED + 300007 * NNN` 对当时权重抽一个槽（从 0 计），串行核验全部粒子。以下为历史核对值，不用作重跑选择条件：

```text
档位码  700 650 600 550 500 460 420 400 380 360 | 345  340  335
阶段     20  56 135 194 267 396 581 681 793 955 |1120 1183 1260
槽位      3   7   2   2  11   8  10  10  13   0 |   4    4    6
```

原 13 档的 16 粒子均只剩一个初始祖先；不能当作 16 个或 13 次独立重复。原末档池均值 3.34969305，6 号粒子实测 3.35099020。**不是 CE ≤ 3.35 的硬条件样本**。合并两端时保留各自的 `config.json`、`status.json`、里程碑、快照及 V10 的 `origin.json`；按上述目录生成即可，不需要重新压缩。

## 3. 真实更新、评估与表格

```sh
python fit.py --run
python sgd.py --run
python evaluate.py --run
python sgd_eval.py --run
python weight_analysis.py
python summarize.py
python export.py
```

- `model.py` 每篇首窗 256，续窗保留 64 上下文，不重复计分。每批 10 窗，每遍 554 步，梯度裁剪 1。先由 `fit.py` 校验两份清单、数据和来源并生成 `work/matched/plan.json`。AdamW 用 20261224、25、26 三个连续日期种子，最多 3 遍，步距 64；普通 SGD 用主种子同初始化同批序，四个峰值各试 192 步，按完整训练 CE 选峰值，从头跑至越线或 10 遍，步距先 64 后 128。
- 对夹住目标的区间二分。在所有实测**完整训练集** CE 的真实更新中选距预抽粒子最近者，同差取早步，不插值。差不超过 0.02 才匹配，保留超差。保存候选、选步和白化权重后，`evaluate.py`、`sgd_eval.py` 用 `metrics.py` 计算验证与测试、逐篇损失、Top-1、JS、首选一致率及替换前 64 个词元后对第 65 至 96 个词元的 CE 增量。结果在 `panel_*.json`、`sgd_panel_*.json`、相应 `stories_*.npz` 和 `completions.json`。
- 最后三项用 CPU 算层谱、共享嵌入长度、按篇重抽和词频控制。只读预抽粒子可单独运行 `python weight_analysis.py --smc-only`。完整链在 `work/matched/tables/` 生成 `performance.csv`、`stories_335.csv`、`token_ranks.csv`、`token_bands.csv`，不写网站。数字模型名为 AdamW 种子；图中取三种子指标均值，不是预测集成。

## 4. 可选续写与外部评分

```sh
python sweep.py --run
python export.py --samples
```

在两种评估之后运行。温度 0.4 至 0.8，top-k 40，最多 128 词元，种子 11、22、33，六提示。13 档 × 5 实例共 5850 条，导出 `tables/samples.json`。0.8 必须和单温度评估一致。末档在 `work/matched/temperature/` 生成三份 `blind_*.txt` 和解盲键 `key.json`。只给评阅者分卷，收齐后将 54 组排序写入同目录 `ballots.txt`，每行如 `X01 BDEAC`（从好到差），再运行 `python export.py --ratings` 生成 `ratings.csv` 和 `temperature.csv`。前 60 个空白分隔词的三词组合重复率可计算，盲评排序是外部输入，不能从训练器恢复或直接套用旧票。

本移植做过 CPU 小样和历史清单核对，未重新联网取数或重跑正式 GPU 实验。不同设备、版本、并行舍入和墙钟短测可能改变退火轨迹、过线轮、配对步与续写，不保证逐位复现历史数值。
