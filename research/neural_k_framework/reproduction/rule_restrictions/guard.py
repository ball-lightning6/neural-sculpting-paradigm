"""显式设备选择与停止保护；不调整显卡、驱动和环境设置。"""
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch

from order_tasks import BASE


class Guard:
    def __init__(self, device, output=None):
        self.dev = torch.device(device)
        self.stops = [BASE / "STOP"]
        if output is not None:
            self.stops.append(output / "STOP")
        self.last = time.perf_counter()
        self.peaks = {}
        self.paused = 0.
        self.check_stop()
        torch.set_num_threads(2)
        torch.set_default_dtype(torch.float32)
        if self.dev.type == "cpu":
            return
        if self.dev.type != "cuda" or self.dev.index is None or platform.system() != "Windows":
            raise RuntimeError("仅支持显式 cpu 或受保护的 Windows cuda:N")
        from nvapi_readonly import Reader

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA 不可用，不自动回退")
        torch.cuda.set_device(self.dev)
        prop = torch.cuda.get_device_properties(self.dev)
        if "RTX 3080" not in prop.name or torch.cuda.mem_get_info()[0] < 3000 * 1024**2:
            raise RuntimeError("不是已核验的空闲 RTX 3080")
        # 按 CUDA 实际选卡的 UUID 找物理总线，不假定可见卡序号等于 PCI 编号。
        uuid = str(prop.uuid).removeprefix("GPU-")
        pci = subprocess.check_output(
            ["nvidia-smi", "-i", "GPU-" + uuid, "--query-gpu=pci.bus_id",
             "--format=csv,noheader"], text=True, timeout=5).strip()
        self.bus = int(pci.split(":")[-2], 16)
        self.reader = Reader()
        self.peaks = dict(core_c=0., hotspot_c=0., memory_junction_c=0.)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.poll(True)

    def check_stop(self):
        if any(p.exists() for p in self.stops):
            raise RuntimeError("收到 STOP，终止运行")

    def poll(self, force=False):
        if not force and time.perf_counter() - self.last < .085:
            return
        self.check_stop()
        if self.dev.type == "cpu":
            self.last = time.perf_counter()
            return
        torch.cuda.synchronize()
        start = time.perf_counter()
        first = True
        while True:
            self.check_stop()
            r = self.reader.read(self.bus)
            for key in self.peaks:
                self.peaks[key] = max(self.peaks[key], r[key])
            core, hot, mem = r["core_c"], r["hotspot_c"], r["memory_junction_c"]
            if core >= 76 or hot >= 91 or mem >= 90:
                raise RuntimeError(f"达到温控停止线：{self.peaks}")
            if first:
                first = False
                rest = 4.5 if hot >= 83 else 3.5
                if hot >= 86 or core >= 66 or mem >= 80:
                    rest = 10.
                delay = rest * (start - self.last)
                if delay > .002:
                    time.sleep(delay)
                    continue
            if core <= 68 and hot <= 87 and mem <= 84:
                break
            if time.perf_counter() - start > 150:
                raise RuntimeError("冷却超时")
            time.sleep(.8)
        self.last = time.perf_counter()
        self.paused += self.last - start

    def info(self):
        return dict(device=str(self.dev), dtype=str(torch.get_default_dtype()),
                    python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
                    cuda=torch.version.cuda, peak=self.peaks.copy(), pause=self.paused)
