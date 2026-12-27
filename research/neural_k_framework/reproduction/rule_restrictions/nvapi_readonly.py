"""只读NVIDIA驱动传感器，按PCI总线定位，不操作GPU-Z或更改硬件设置。

接口布局参照LibreHardwareMonitor的Interop/NvApi.cs和Hardware/Gpu/NvidiaGpu.cs。
这里只调用Initialize、枚举、名称、总线和温度读取，不导入任何写入接口。
"""

import ctypes as c
from pathlib import Path
import os


class ThermalSensors(c.Structure):
    _pack_ = 8
    _fields_ = [("version", c.c_uint32), ("mask", c.c_uint32),
                ("reserved", c.c_int32 * 8), ("temperatures", c.c_int32 * 32)]


class Sensor(c.Structure):
    _fields_ = [("controller", c.c_int32), ("minimum", c.c_uint32), ("maximum", c.c_uint32),
                ("current", c.c_uint32), ("target", c.c_int32)]


class ThermalSettings(c.Structure):
    _fields_ = [("version", c.c_uint32), ("count", c.c_uint32), ("sensors", Sensor * 3)]


class Reader:
    def __init__(self):
        self.library = c.CDLL(str(Path(os.environ["SystemRoot"]) / "System32/nvapi64.dll"))
        query = self.library.nvapi_QueryInterface
        query.argtypes = [c.c_uint32]
        query.restype = c.c_void_p

        def function(number, *args):
            address = query(number)
            if not address:
                raise RuntimeError(f"驱动缺少NVAPI只读接口 {number:x}")
            return c.CFUNCTYPE(c.c_int, *args)(address)

        self.check(function(0x0150E828)())
        self.enumerate = function(0xE5AC921F, c.POINTER(c.c_void_p), c.POINTER(c.c_int))
        self.get_bus = function(0x1BE0B8E5, c.c_void_p, c.POINTER(c.c_uint32))
        self.get_name = function(0xCEEE8E9F, c.c_void_p, c.c_void_p)
        self.get_settings = function(0xE3640A56, c.c_void_p, c.c_int, c.POINTER(ThermalSettings))
        self.get_sensors = function(0x65FE3AAD, c.c_void_p, c.POINTER(ThermalSensors))
        handles, count = (c.c_void_p * 64)(), c.c_int()
        self.check(self.enumerate(handles, c.byref(count)))
        if not 0 < count.value <= 64:
            raise RuntimeError("驱动返回的GPU数量无效")
        self.devices = {}
        for handle in list(handles)[:count.value]:
            bus, name = c.c_uint32(), c.create_string_buffer(64)
            self.check(self.get_bus(handle, c.byref(bus)))
            self.check(self.get_name(handle, name))
            mask = 0
            for bit in range(32):
                sensors = ThermalSensors()
                sensors.version = c.sizeof(sensors) | (2 << 16)
                sensors.mask = 1 << bit
                status = self.get_sensors(handle, c.byref(sensors))
                if status != 0:
                    break
                mask = (1 << (bit + 1)) - 1
            self.devices[bus.value] = (handle, name.value.decode("ascii"), mask)

    @staticmethod
    def check(code):
        if code != 0:
            raise RuntimeError(f"NVAPI只读调用失败：{code}")

    def read(self, bus):
        handle, name, mask = self.devices[bus]
        settings = ThermalSettings()
        settings.version = c.sizeof(settings) | (2 << 16)
        settings.count = 3
        self.check(self.get_settings(handle, 15, c.byref(settings)))
        core = next((float(s.current) for s in list(settings.sensors)[:settings.count] if s.target == 1), None)
        sensors = ThermalSensors()
        sensors.version = c.sizeof(sensors) | (2 << 16)
        sensors.mask = mask
        self.check(self.get_sensors(handle, c.byref(sensors)))
        if "RTX 3080" not in name:
            raise RuntimeError("本读取器仅核验了RTX3080的传感器索引，不猜测其他型号")
        hotspot, memory = sensors.temperatures[1] / 256., sensors.temperatures[9] / 256.
        if core is None or not all(0 < value < 130 for value in [core, hotspot, memory]):
            raise RuntimeError("温度读数不可信或接口不支持，不把无效值当低温")
        return {"name": name, "pci_bus": bus, "core_c": core, "hotspot_c": hotspot,
                "memory_junction_c": memory, "mask": mask, "raw_temperatures": list(sensors.temperatures)}
