# 固定输入、规则叠加与 Lights Out 复查

对应 `85db790` 的[实验说明](../../rule_restrictions_zh.md)、[主表](../../assets/rule_restrictions/runs.csv)和[复查表](../../assets/rule_restrictions/lights.csv)。这里补的是从随机输入、标签生成、从头训练到逐题配对的程序。训练不读取公开分数，也不需要数据下载、旧权重、历史运行目录或网站。

## 依赖与小样

若从网页下载独立源码 ZIP，解压后在其中运行。相对链接以仓库布局为准。第一条小样命令不需要参考数据；另外两条命令使用另一份复核包，把下文的 `../../assets/rule_restrictions` 换成该包的解压目录。

在本目录运行。需要 Python 3.10+、NumPy 和支持 fused AdamW 的 PyTorch。CPU 小样核验环境为 Python 3.13.5、NumPy 2.4.1、PyTorch 2.11.0+cu130。使用已备好的依赖；不要用 `-O` 关闭断言。下列命令都不写实验结果、不选用 GPU：

```console
python -B reproduce.py smoke
python -B reproduce.py verify --reference ../../assets/rule_restrictions
python -B ../../assets/rule_restrictions/check.py
```

- `smoke`：用独立逐题算法检查 24 个版本，验证可见输入未变、翻转被固定位置不改变答案。每版用 64 条训练样本更新 2 步，验证 32 条、测试 128 条；重跑种子 659 的一对模型并续至 4 步，另换种子 1701，每对用 256 条新题。只验证流程，不估计正式准确率。
- `verify`：不更新模型，重建正式档位、共同未见集、替换表，以及训练、验证、测试、未见掩码、初始化、批次六类 SHA-256 指纹，逐行核对 216 行。独立使用本目录时，将 `--reference` 指向含公开 CSV 的目录。
- 旧 `check.py`：仅用标准库复算公开配对统计，不能代替训练。加 `--inputs` 可用 NumPy 独立重建划分。

## 正式重建

**下列是长任务，按需手动执行。** 命令示例显式选 CPU，耗时可能很长。每个输出目录必须是新目录；程序不删除、不续写已有结果。复查要用本次主实验的逐次 JSON，不能把公开 CSV 当作模型。两阶段须使用同一设备、软件与数值设置。

```console
python -B reproduce.py main --long-run --device cpu --out new/main
python -B reproduce.py lights --long-run --device cpu --main new/main --out new/lights
python -B order_tables.py --main new/main --lights new/lights --out new/tables
python -B order_tables.py --main new/main --lights new/lights --reference ../../assets/rule_restrictions
```

第三步不读取参考表，生成 `runs.csv`（216 行）、`lights.csv`（9 行）、逐次比例 `paired_runs.csv` 和等权配对统计 `summary.json`。第四步只读，逐字段比较表头、顺序、计数与指纹，差异时返回非零；也可在第三步同时指定 `--reference`。复查的双侧精确 McNemar 检验值保存在逐种子 JSON 的 `paired_p`，公开格式只列整数计数。

可选的历史选档预实验：`python -B reproduce.py cal --long-run --device cpu --out new/cal`。种子 941，仅基础规则，23 次各 4096 步，记录训练和验证曲线，不计算测试标签。原来按验证表现人工选档；正式运行直接用 [plan.json](plan.json)，不从测试结果选档或挑步数。

## 程序与口径

| 文件 | 作用 |
|---|---|
| [order_tasks.py](order_tasks.py) | 原始整数流按首次出现去重。训练取前缀，跳过前 100 万条后取验证 4096、测试 65536。只在标签副本上固定 0、1、5、10 位。共同未见集按最大训练档与测试都删去全部 10 位后筛选。 |
| [order_run.py](order_run.py) | 内含原项目 `train_mlp.py` 的 MLP：3 个宽 256 的隐藏层，GELU、LayerNorm、零 dropout。FP32，关闭 TF32，BCE 取所有位均值；fused AdamW，学习率 0.001，权重衰减 0。每批 512，连续拼接各轮置换，不丢尾批。 |
| [reproduce.py](reproduce.py) | 5 个基础任务各 4 个固定条件，另有 Rule 110 两步、三步和接雨水与 Rule 110 的两种顺序。每版 3 档、3 个种子（231、437、659）。同题同档同种子共用输入、初始化与批序，重置优化器。接雨水及组合 4096 步，其余 2048 步。 |
| [lights_exception.py](lights_exception.py) | 每对用 6144 条从头训练，固定第 4 行第 1 列为 0 或不固定。659 核对原配对曲线和末步结果，再保留模型、优化器和批次流续至 4096 步；1701 至 1705 只到 2048 步。每对去掉原训练、验证、测试输入，沿用 659 的十位掩码过滤，再按首次出现取 100 万条新题。 |
| [order_tables.py](order_tables.py) | 从每个输出位的正确率还原整数后再求和。按训练集逐位多数（平票取 1）算恒猜基线。直接影响格为 (3,1)、(4,2)、(5,1)，另计 (3,4)；同一盘可同时计入多列。 |
| [guard.py](guard.py)、[nvapi_readonly.py](nvapi_readonly.py) | 运行保护与项目原有的 Windows 只读传感器接口。每次记录设备、软件版本、精度和耗时。 |

## 设备与边界

历史训练用 RTX 3080 和 CUDA Graph。仅在已有许可且完成显存、负载和温控检查的 Windows RTX 3080 上，可将两条训练命令的设备改为显式 `cuda:N`（N 为可见设备序号）。要求可用的 NVIDIA 驱动、`nvidia-smi`、NVAPI 和至少 3000 MiB 空闲显存。按 UUID 查询总线，不写死显卡，不调整功率或时钟。图重放先与普通更新核对 8 步，最大权重差须小于 1e-6。缺少支持时停止，不切换设备。

保留分级冷却等待（3.5、4.5、10 倍工作段），核心、热点、显存结温分别达到 76、91、90 摄氏度即停止。本目录或当前输出目录的 `STOP` 可请求停止；正式运行独占本目录的 `RUNNING.lock`，不接管其他队列。中断不自动恢复，不要绕过本机已有保护。

本次只验证了 CPU 小样、正式指纹及用原始逐次记录还原两张公开表，未重新执行长训练或测试 GPU。CPU 用逐步更新；设备、库版本和浮点实现可改变预测计数。复查保留原训练全对及 659 重跑一致性检查，失败时应先检查记录与运行条件。原测试、共同未见集及续测有重叠，不能当作独立训练重复。
