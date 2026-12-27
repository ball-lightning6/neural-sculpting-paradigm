"""单卡配对任务：运行许可、互斥、核心温度与等时冷却。"""
import argparse
from contextlib import contextmanager
import os
import subprocess
import time

import torch as t

from paths import HERE, ROOT, OUT

DEV = "cuda:0"


def require_run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true", required=True, help="确认执行正式 GPU 任务")
    parser.parse_args()


def check_stop():
    if any((d / "STOP").exists() for d in (HERE, ROOT, OUT)):
        raise RuntimeError("已请求停止")


class Guard:
    def __init__(self):
        self.last = 0.
        self.peak = 0
        self.started = time.perf_counter()
        prop = t.cuda.get_device_properties(DEV)
        self.uid = str(prop.uuid).lower().removeprefix("gpu-")

    def temperature(self):
        value = subprocess.check_output([
            "nvidia-smi", "-i", "GPU-" + self.uid, "--query-gpu=temperature.gpu",
            "--format=csv,noheader,nounits"], text=True, timeout=6)
        core = int(value.strip())
        self.peak = max(self.peak, core)
        if not 0 <= core < 76 or t.cuda.mem_get_info(DEV)[0] < 520 * 2**20:
            raise RuntimeError("核心温度异常或空闲显存不足")
        return core

    def check(self):
        check_stop()
        if time.monotonic() - self.last >= .30:
            start = time.monotonic()
            if self.temperature() >= 68:
                while self.temperature() > 63:
                    check_stop()
                    if time.monotonic() - start > 120:
                        raise RuntimeError("等待冷却超时")
                    time.sleep(.6)
            self.last = time.monotonic()

    def pace(self, started):
        t.cuda.synchronize(DEV)
        elapsed = time.perf_counter() - started
        self.check()
        time.sleep(elapsed)

    def info(self):
        return dict(core_max_c=self.peak, seconds=time.perf_counter()-self.started,
                    gpu=t.cuda.get_device_name(DEV), torch=str(t.__version__), device=DEV)


class Pace:
    def __init__(self, guard):
        self.g = guard
        self.start = time.perf_counter()
        self.i = 0

    def poll(self, force=False):
        check_stop()
        self.i += 1
        if force or self.i % 10 == 0:
            self.g.pace(self.start)
            self.start = time.perf_counter()


@contextmanager
def guarded():
    check_stop()
    if not t.cuda.is_available() or t.cuda.device_count() != 1:
        raise RuntimeError("请只暴露一张可用 CUDA 卡，不回退 CPU")
    OUT.mkdir(exist_ok=True)
    with (OUT / "RUNNING.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            lock.seek(0)
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        t.cuda.set_device(DEV)
        t.set_num_threads(2)
        t.set_default_dtype(t.float32)
        t.backends.cuda.matmul.allow_tf32 = False
        t.backends.cudnn.allow_tf32 = False
        guard = Guard()
        guard.check()
        yield guard
