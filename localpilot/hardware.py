"""硬件检测：GPU（nvidia-smi）、内存、系统信息。零第三方依赖。"""
from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass


@dataclass
class GpuInfo:
    name: str
    vram_total_mib: int
    vram_used_mib: int
    utilization_pct: int | None = None
    temperature_c: int | None = None
    power_w: float | None = None

    @property
    def vram_free_mib(self) -> int:
        return max(self.vram_total_mib - self.vram_used_mib, 0)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["vram_free_mib"] = self.vram_free_mib
        return data


def parse_nvidia_smi_csv(text: str) -> list[GpuInfo]:
    """解析 `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` 输出。"""
    gpus: list[GpuInfo] = []
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue

        def _int(idx: int) -> int | None:
            try:
                return int(float(parts[idx]))
            except (IndexError, ValueError):
                return None

        def _float(idx: int) -> float | None:
            try:
                return float(parts[idx])
            except (IndexError, ValueError):
                return None

        total = _int(1)
        used = _int(2)
        if total is None or used is None:
            continue
        gpus.append(
            GpuInfo(
                name=parts[0],
                vram_total_mib=total,
                vram_used_mib=used,
                utilization_pct=_int(3),
                temperature_c=_int(4),
                power_w=_float(5),
            )
        )
    return gpus


def detect_gpus() -> list[GpuInfo]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        result = subprocess.run(
            [
                exe,
                "--query-gpu=name,memory.total,memory.used,utilization.gpu,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if result.returncode != 0:
        return []
    return parse_nvidia_smi_csv(result.stdout)


def detect_memory_gb() -> float | None:
    """总内存（GB）。优先 /proc/meminfo（Linux），Windows 用 ctypes。"""
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1024 / 1024, 1)
    except OSError:
        pass
    if os.name == "nt":
        try:
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return round(status.ullTotalPhys / 1024**3, 1)
        except Exception:
            return None
    return None


def system_info() -> dict:
    return {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "memory_gb": detect_memory_gb(),
        "gpus": [g.to_dict() for g in detect_gpus()],
    }
