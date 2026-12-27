"""训练一个适合 Neural CPU 并行推理的定点 MNIST CNN。

网络只使用 Conv2d、ReLU、MaxPool2d 和 Linear，不包含运行时归一化或
昂贵激活。输入使用 8-bit，权重与隐藏激活使用 16-bit；训练采用固定标尺的
量化感知训练（QAT），结束后再用独立整数前向验证测试集。
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import struct
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import MNIST
from torchvision.transforms import Compose, RandomAffine, ToTensor


@dataclass(frozen=True)
class Config:
    seed: int = 20260804
    conv1_channels: int = 32
    conv1b_channels: int = 32
    conv2_channels: int = 64
    conv2b_channels: int = 64
    fc_hidden: int = 256
    batch_size: int = 512
    epochs: int = 30
    float_warmup_epochs: int = 20
    learning_rate: float = 1e-3
    mid_learning_rate: float = 3e-4
    qat_learning_rate: float = 3e-5
    final_learning_rate: float = 1e-5
    weight_decay: float = 1e-4
    input_scale: int = 255
    weight_scale: int = 4096
    weight_qmax: int = 32767
    hidden_scale: int = 256
    hidden_qmax: int = 65535
    dropout: float = 0.3
    target_accuracy: float = 0.995
    num_workers: int = 4


class QuantizeSTE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: object,
        tensor: torch.Tensor,
        scale: int,
        lower: int,
        upper: int,
    ) -> torch.Tensor:
        del ctx
        return torch.clamp(torch.round(tensor * scale), lower, upper) / scale

    @staticmethod
    def backward(
        ctx: object,
        gradient: torch.Tensor,
    ) -> tuple[torch.Tensor, None, None, None]:
        del ctx
        return gradient, None, None, None


quantize_ste = QuantizeSTE.apply


class RawIdxMNIST(Dataset):
    """直接读取放在同一目录下的 MNIST IDX gzip 文件。"""

    def __init__(self, root: Path, train: bool, augment: bool) -> None:
        prefix = "train" if train else "t10k"
        image_path = root / f"{prefix}-images-idx3-ubyte.gz"
        label_path = root / f"{prefix}-labels-idx1-ubyte.gz"
        with gzip.open(image_path, "rb") as stream:
            magic, count, rows, columns = struct.unpack(">IIII", stream.read(16))
            if magic != 2051 or rows != 28 or columns != 28:
                raise ValueError(f"无效的 MNIST 图像文件：{image_path}")
            data = bytearray(stream.read())
            self.images = torch.frombuffer(data, dtype=torch.uint8).clone()
            self.images = self.images.reshape(count, 1, rows, columns)
        with gzip.open(label_path, "rb") as stream:
            magic, count = struct.unpack(">II", stream.read(8))
            if magic != 2049:
                raise ValueError(f"无效的 MNIST 标签文件：{label_path}")
            data = bytearray(stream.read())
            self.labels = torch.frombuffer(data, dtype=torch.uint8).clone().to(torch.long)
        if len(self.images) != len(self.labels):
            raise ValueError("MNIST 图像数与标签数不一致。")
        self.augmentation = (
            RandomAffine(degrees=8, translate=(0.06, 0.06), scale=(0.96, 1.04))
            if augment
            else None
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = self.images[index].to(torch.float32).div_(255.0)
        if self.augmentation is not None:
            image = self.augmentation(image)
        return image, self.labels[index]


def load_mnist(data_dir: Path, train: bool, augment: bool) -> Dataset:
    prefix = "train" if train else "t10k"
    if (data_dir / f"{prefix}-images-idx3-ubyte.gz").exists():
        return RawIdxMNIST(data_dir, train=train, augment=augment)
    transform = (
        RandomAffine(degrees=8, translate=(0.06, 0.06), scale=(0.96, 1.04))
        if augment
        else None
    )
    if transform is None:
        final_transform = ToTensor()
    else:
        final_transform = Compose([ToTensor(), transform])
    return MNIST(data_dir, train=train, download=True, transform=final_transform)


class QuantizedCNN(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config
        self.conv1 = nn.Conv2d(1, config.conv1_channels, kernel_size=3, padding=1)
        self.conv1b = nn.Conv2d(
            config.conv1_channels,
            config.conv1b_channels,
            kernel_size=3,
            padding=1,
        )
        self.conv2 = nn.Conv2d(
            config.conv1b_channels,
            config.conv2_channels,
            kernel_size=3,
            padding=1,
        )
        self.conv2b = nn.Conv2d(
            config.conv2_channels,
            config.conv2b_channels,
            kernel_size=3,
            padding=1,
        )
        self.fc1 = nn.Linear(config.conv2b_channels * 7 * 7, config.fc_hidden)
        self.fc2 = nn.Linear(config.fc_hidden, 10)
        self.quantization_enabled = False

    def _quantized_weight(self, weight: torch.Tensor) -> torch.Tensor:
        if not self.quantization_enabled:
            return weight
        return quantize_ste(
            weight,
            self.config.weight_scale,
            -self.config.weight_qmax,
            self.config.weight_qmax,
        )

    def _quantized_bias(self, bias: torch.Tensor, input_scale: int) -> torch.Tensor:
        if not self.quantization_enabled:
            return bias
        return quantize_ste(
            bias,
            input_scale * self.config.weight_scale,
            -(2**31),
            2**31 - 1,
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        cfg = self.config
        x = (
            quantize_ste(inputs, cfg.input_scale, 0, 255)
            if self.quantization_enabled
            else inputs
        )

        x = F.conv2d(
            x,
            self._quantized_weight(self.conv1.weight),
            self._quantized_bias(self.conv1.bias, cfg.input_scale),
            padding=1,
        )
        x = F.relu(x)
        if self.quantization_enabled:
            x = quantize_ste(x, cfg.hidden_scale, 0, cfg.hidden_qmax)

        x = F.conv2d(
            x,
            self._quantized_weight(self.conv1b.weight),
            self._quantized_bias(self.conv1b.bias, cfg.hidden_scale),
            padding=1,
        )
        x = F.max_pool2d(F.relu(x), kernel_size=2)
        if self.quantization_enabled:
            x = quantize_ste(x, cfg.hidden_scale, 0, cfg.hidden_qmax)

        x = F.conv2d(
            x,
            self._quantized_weight(self.conv2.weight),
            self._quantized_bias(self.conv2.bias, cfg.hidden_scale),
            padding=1,
        )
        x = F.relu(x)
        if self.quantization_enabled:
            x = quantize_ste(x, cfg.hidden_scale, 0, cfg.hidden_qmax)

        x = F.conv2d(
            x,
            self._quantized_weight(self.conv2b.weight),
            self._quantized_bias(self.conv2b.bias, cfg.hidden_scale),
            padding=1,
        )
        x = F.max_pool2d(F.relu(x), kernel_size=2)
        if self.quantization_enabled:
            x = quantize_ste(x, cfg.hidden_scale, 0, cfg.hidden_qmax)

        x = x.flatten(1)
        x = F.linear(
            x,
            self._quantized_weight(self.fc1.weight),
            self._quantized_bias(self.fc1.bias, cfg.hidden_scale),
        )
        x = F.relu(x)
        if self.quantization_enabled:
            x = quantize_ste(x, cfg.hidden_scale, 0, cfg.hidden_qmax)
        x = F.dropout(x, p=cfg.dropout, training=self.training)
        return F.linear(
            x,
            self._quantized_weight(self.fc2.weight),
            self._quantized_bias(self.fc2.bias, cfg.hidden_scale),
        )


def round_divide_ties_to_even(numerator: torch.Tensor, denominator: int) -> torch.Tensor:
    """对非负整数实现与 torch.round 一致的 bankers rounding。"""
    quotient = torch.div(numerator, denominator, rounding_mode="floor")
    remainder = numerator - quotient * denominator
    twice = remainder * 2
    increment = (twice > denominator) | ((twice == denominator) & ((quotient & 1) == 1))
    return quotient + increment.to(quotient.dtype)


def quantized_parameters(model: QuantizedCNN) -> dict[str, torch.Tensor]:
    cfg = model.config
    values: dict[str, torch.Tensor] = {}
    with torch.no_grad():
        for name, layer, input_scale in (
            ("conv1", model.conv1, cfg.input_scale),
            ("conv1b", model.conv1b, cfg.hidden_scale),
            ("conv2", model.conv2, cfg.hidden_scale),
            ("conv2b", model.conv2b, cfg.hidden_scale),
            ("fc1", model.fc1, cfg.hidden_scale),
            ("fc2", model.fc2, cfg.hidden_scale),
        ):
            values[f"{name}.weight"] = torch.clamp(
                torch.round(layer.weight * cfg.weight_scale),
                -cfg.weight_qmax,
                cfg.weight_qmax,
            ).to(torch.int64)
            values[f"{name}.bias"] = torch.round(
                layer.bias * input_scale * cfg.weight_scale
            ).to(torch.int64)
    return values


def exact_integer_conv2d(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    padding: int,
) -> tuple[torch.Tensor, int]:
    """利用 float64 的整数精确区间执行卷积，并检查是否越过 2^53。"""
    result = F.conv2d(
        inputs.to(torch.float64),
        weight.to(torch.float64),
        bias.to(torch.float64),
        padding=padding,
    )
    rounded = torch.round(result)
    maximum = int(rounded.abs().amax().item())
    if maximum >= 2**53:
        raise ArithmeticError(f"卷积累加值 {maximum:,} 超过 float64 整数精确区间。")
    return rounded.to(torch.int64), maximum


def integer_forward(
    model: QuantizedCNN,
    inputs: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, int]]:
    cfg = model.config
    params = quantized_parameters(model)
    x = torch.clamp(torch.round(inputs * cfg.input_scale), 0, 255).to(torch.int64)
    maxima: dict[str, int] = {}

    x, maxima["conv1_accumulator"] = exact_integer_conv2d(
        x,
        params["conv1.weight"],
        params["conv1.bias"],
        padding=1,
    )
    x = round_divide_ties_to_even(
        torch.clamp_min(x, 0) * cfg.hidden_scale,
        cfg.input_scale * cfg.weight_scale,
    ).clamp(0, cfg.hidden_qmax)

    x, maxima["conv1b_accumulator"] = exact_integer_conv2d(
        x,
        params["conv1b.weight"],
        params["conv1b.bias"],
        padding=1,
    )
    x = round_divide_ties_to_even(
        torch.clamp_min(x, 0) * cfg.hidden_scale,
        cfg.hidden_scale * cfg.weight_scale,
    ).clamp(0, cfg.hidden_qmax)
    x = F.max_pool2d(x.to(torch.float64), kernel_size=2).to(torch.int64)

    x, maxima["conv2_accumulator"] = exact_integer_conv2d(
        x,
        params["conv2.weight"],
        params["conv2.bias"],
        padding=1,
    )
    x = round_divide_ties_to_even(
        torch.clamp_min(x, 0) * cfg.hidden_scale,
        cfg.hidden_scale * cfg.weight_scale,
    ).clamp(0, cfg.hidden_qmax)

    x, maxima["conv2b_accumulator"] = exact_integer_conv2d(
        x,
        params["conv2b.weight"],
        params["conv2b.bias"],
        padding=1,
    )
    x = round_divide_ties_to_even(
        torch.clamp_min(x, 0) * cfg.hidden_scale,
        cfg.hidden_scale * cfg.weight_scale,
    ).clamp(0, cfg.hidden_qmax)
    x = F.max_pool2d(x.to(torch.float64), kernel_size=2).to(torch.int64)

    x = x.flatten(1)
    x = x @ params["fc1.weight"].T + params["fc1.bias"]
    maxima["fc1_accumulator"] = int(x.abs().amax().item())
    x = round_divide_ties_to_even(
        torch.clamp_min(x, 0) * cfg.hidden_scale,
        cfg.hidden_scale * cfg.weight_scale,
    ).clamp(0, cfg.hidden_qmax)
    logits = x @ params["fc2.weight"].T + params["fc2.bias"]
    maxima["fc2_accumulator"] = int(logits.abs().amax().item())
    return logits, maxima


@torch.inference_mode()
def evaluate_qat(
    model: QuantizedCNN,
    loader: DataLoader,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    model.quantization_enabled = True
    correct = 0
    total = 0
    loss_sum = 0.0
    for inputs, labels in loader:
        inputs = inputs.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(inputs)
        loss_sum += float(F.cross_entropy(logits, labels, reduction="sum").item())
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += labels.numel()
    return correct / total, loss_sum / total


@torch.inference_mode()
def evaluate_integer(
    model: QuantizedCNN,
    loader: DataLoader,
) -> tuple[float, int, dict[str, int]]:
    model.eval()
    model.quantization_enabled = True
    correct = 0
    total = 0
    disagreements = 0
    accumulator_maxima: dict[str, int] = {}
    for inputs, labels in loader:
        qat_predictions = model(inputs).argmax(dim=1)
        integer_logits, maxima = integer_forward(model, inputs)
        integer_predictions = integer_logits.argmax(dim=1)
        correct += int((integer_predictions == labels).sum().item())
        disagreements += int((integer_predictions != qat_predictions).sum().item())
        total += labels.numel()
        for name, value in maxima.items():
            accumulator_maxima[name] = max(accumulator_maxima.get(name, 0), value)
    return correct / total, disagreements, accumulator_maxima


def operation_estimate(config: Config) -> dict[str, int | float]:
    conv1_outputs = 28 * 28 * config.conv1_channels
    conv1b_outputs = 28 * 28 * config.conv1b_channels
    conv2_outputs = 14 * 14 * config.conv2_channels
    conv2b_outputs = 14 * 14 * config.conv2b_channels
    fc_inputs = 7 * 7 * config.conv2b_channels
    conv1_macs = conv1_outputs * 3 * 3
    conv1b_macs = conv1b_outputs * config.conv1_channels * 3 * 3
    conv2_macs = conv2_outputs * config.conv1b_channels * 3 * 3
    conv2b_macs = conv2b_outputs * config.conv2_channels * 3 * 3
    fc1_macs = fc_inputs * config.fc_hidden
    fc2_macs = config.fc_hidden * 10
    total_macs = (
        conv1_macs + conv1b_macs + conv2_macs + conv2b_macs + fc1_macs + fc2_macs
    )
    pool_comparisons = (
        14 * 14 * config.conv1b_channels + 7 * 7 * config.conv2b_channels
    ) * 3
    relu_comparisons = conv1_outputs + conv1b_outputs + conv2_outputs + conv2b_outputs
    return {
        "parameters": (
            config.conv1_channels * 1 * 3 * 3
            + config.conv1_channels
            + config.conv1b_channels * config.conv1_channels * 3 * 3
            + config.conv1b_channels
            + config.conv2_channels * config.conv1b_channels * 3 * 3
            + config.conv2_channels
            + config.conv2b_channels * config.conv2_channels * 3 * 3
            + config.conv2b_channels
            + config.fc_hidden * fc_inputs
            + config.fc_hidden
            + 10 * config.fc_hidden
            + 10
        ),
        "conv1_macs": conv1_macs,
        "conv1b_macs": conv1b_macs,
        "conv2_macs": conv2_macs,
        "conv2b_macs": conv2b_macs,
        "fc1_macs": fc1_macs,
        "fc2_macs": fc2_macs,
        "total_macs_per_image": total_macs,
        "relu_comparisons": relu_comparisons,
        "pool_comparisons": pool_comparisons,
        "parallel_mac_critical_path": (
            9
            + config.conv1_channels * 9
            + config.conv1b_channels * 9
            + config.conv2_channels * 9
            + fc_inputs
            + config.fc_hidden
        ),
        "input_bits": 8,
        "weight_bits": 16,
        "hidden_activation_bits": 16,
        "estimated_neural_cpu_ops_lut_low": total_macs * 16,
        "estimated_neural_cpu_ops_lut_high": total_macs * 32,
        "estimated_neural_cpu_ops_shift_add_low": total_macs * 120,
        "estimated_neural_cpu_ops_shift_add_high": total_macs * 300,
    }


def train(data_dir: Path, result_dir: Path, config: Config) -> dict[str, object]:
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(16, max(torch.get_num_threads(), 1)))
    result_dir.mkdir(parents=True, exist_ok=True)

    train_set = load_mnist(data_dir, train=True, augment=True)
    test_set = load_mnist(data_dir, train=False, augment=False)
    loader_kwargs = {
        "num_workers": config.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": config.num_workers > 0,
    }
    train_loader = DataLoader(
        train_set,
        batch_size=config.batch_size,
        shuffle=True,
        **loader_kwargs,
    )
    test_loader = DataLoader(test_set, batch_size=4096, **loader_kwargs)

    model = QuantizedCNN(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    best_accuracy = -1.0
    history: list[dict[str, float | int]] = []
    started = time.perf_counter()
    best_path = result_dir / "best_model.pt"

    print(f"设备：{device}")
    if device.type == "cuda":
        print(f"GPU：{torch.cuda.get_device_name(0)}")
    print(f"数据：{data_dir}")
    print(f"结果：{result_dir}")
    print(f"参数量：{sum(parameter.numel() for parameter in model.parameters()):,}")

    for epoch in range(1, config.epochs + 1):
        if epoch == 13:
            for group in optimizer.param_groups:
                group["lr"] = config.mid_learning_rate
        if epoch == config.float_warmup_epochs + 1:
            # 切换量化网格时清除 FP32 阶段的 Adam 动量，避免跨网格大幅振荡。
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=config.qat_learning_rate,
                weight_decay=config.weight_decay,
            )
        if epoch == 27:
            for group in optimizer.param_groups:
                group["lr"] = config.final_learning_rate

        model.train()
        training_qat = epoch > config.float_warmup_epochs
        model.quantization_enabled = training_qat
        correct = 0
        total = 0
        loss_sum = 0.0
        epoch_started = time.perf_counter()
        for inputs, labels in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * labels.numel()
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += labels.numel()

        test_accuracy, test_loss = evaluate_qat(model, test_loader, device)
        current_lr = float(optimizer.param_groups[0]["lr"])
        row = {
            "epoch": epoch,
            "quantization_enabled": int(training_qat),
            "learning_rate": current_lr,
            "train_loss": loss_sum / total,
            "train_accuracy": correct / total,
            "test_loss": test_loss,
            "test_accuracy": test_accuracy,
            "epoch_seconds": time.perf_counter() - epoch_started,
            "elapsed_seconds": time.perf_counter() - started,
        }
        history.append(row)
        print(
            f"epoch={epoch:02d}/{config.epochs} | "
            f"mode={'QAT' if training_qat else 'FP32'} | "
            f"train={row['train_accuracy']:.4%} | test={test_accuracy:.4%} | "
            f"loss={test_loss:.6f} | lr={current_lr:.3e} | "
            f"time={row['epoch_seconds']:.1f}s"
        )
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": asdict(config),
                    "epoch": epoch,
                    "qat_test_accuracy": test_accuracy,
                    "qat_test_loss": test_loss,
                },
                best_path,
            )

    checkpoint = torch.load(best_path, map_location="cpu", weights_only=True)
    model = QuantizedCNN(config)
    model.load_state_dict(checkpoint["state_dict"])
    model.quantization_enabled = True
    integer_loader = DataLoader(test_set, batch_size=256, num_workers=0)
    integer_accuracy, disagreements, accumulator_maxima = evaluate_integer(
        model,
        integer_loader,
    )
    result: dict[str, object] = {
        "config": asdict(config),
        "device": str(device),
        "best_qat_test_accuracy": best_accuracy,
        "integer_test_accuracy": integer_accuracy,
        "target_accuracy": config.target_accuracy,
        "target_met": integer_accuracy >= config.target_accuracy,
        "integer_vs_qat_prediction_disagreements": disagreements,
        "integer_accumulator_maxima": accumulator_maxima,
        "elapsed_seconds": time.perf_counter() - started,
        "operation_estimate": operation_estimate(config),
        "history": history,
    }
    (result_dir / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (result_dir / "config.json").write_text(
        json.dumps(asdict(config), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(os.environ.get("MNIST_DATA_DIR", "./mnist_dataset")),
    )
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=Path(
            os.environ.get(
                "MNIST_RESULT_DIR",
                "./results_mnist_quantized_cnn_int16",
            )
        ),
    )
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if (args.result_dir / "best_model.pt").exists():
        parser.error("目标目录已有 best_model.pt，请使用新的 --result-dir。")
    config = Config(epochs=args.epochs)
    result = train(args.data_dir, args.result_dir, config)
    print("\n=== 最终结果 ===")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["target_met"]:
        print(
            f"\n未达到 {config.target_accuracy:.2%} 验收线；"
            "当前模型仅作为诊断结果，不视为完成。"
        )


if __name__ == "__main__":
    main()
