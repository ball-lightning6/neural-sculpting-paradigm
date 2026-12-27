# Neural Processor / 神经处理器

## 中文

本目录包含两个阶段的神经处理器实验：

- [`neural_cpu_v3/`](./neural_cpu_v3/)：当前版本。它包含经过高精度训练的 Neural CPU v3、独立验证脚本，以及计算 Pi、解数独、搜索质数、推理 MNIST CNN 和图形渲染等演示。可直接打开[项目网页](./neural_cpu_v3/index.html)查看完整说明与结果。
- [`legacy/`](./legacy/README_zh.md)：早期概念验证与演进过程，包括基础 Neural CPU、专用 GCD 核心、通用 ALU 和早期程序执行实验。

当前版本与历史版本彼此独立。若要复现最新结果，请从 `neural_cpu_v3/` 开始。

### 重新训练演示用的 MNIST CNN

[量化训练脚本](neural_cpu_v3/scripts/benchmark_mnist_quantized_cnn.py)训练的是被执行的 CNN，不是 Neural CPU。安装配套的 PyTorch 和 torchvision，在仓库根目录运行：

```bash
python neural_processor/neural_cpu_v3/scripts/benchmark_mnist_quantized_cnn.py --data-dir ./mnist_dataset --result-dir ./qat_run
```

数据目录可直接放四个标准 MNIST IDX 压缩文件，否则由 torchvision 下载。默认 30 轮，前 20 轮浮点预热，之后开启量化。历史协议按每轮测试集准确率保存最优权重，因此 99.59% 是选模所用测试集上的结果。脚本另做整数前向核对，输出 `best_model.pt`、`summary.json` 和 `config.json`。将推理脚本中的 `Config.CNN_MODEL` 指向新的权重即可对照，无需覆盖已发布权重。直接运行演示不需要重训。

## English

This directory contains two generations of neural-processor experiments:

- [`neural_cpu_v3/`](./neural_cpu_v3/): the current release, including the high-accuracy Neural CPU v3, an independent validator, and demonstrations covering Pi calculation, Sudoku solving, prime search, MNIST CNN inference, and graphics rendering. Open the [project site](./neural_cpu_v3/index.html) for the complete explanation and results.
- [`legacy/`](./legacy/README_en.md): early proofs of concept and the development path from basic Neural CPUs to specialized GCD cores, a general ALU, and early program-execution experiments.

The current and legacy projects are kept separately. Start with `neural_cpu_v3/` to reproduce the latest results.

The [MNIST training script](neural_cpu_v3/scripts/benchmark_mnist_quantized_cnn.py) trains the CNN executed by the demo, not the processor. With PyTorch and torchvision installed, use the command above from the repository root. Supply the four MNIST IDX gzip files or let torchvision download them. The historical run selected the best epoch by test accuracy (99.59%), with 20 floating-point warmup epochs out of 30. Point `Config.CNN_MODEL` in the inference script at the new `best_model.pt` without replacing the released weights.
