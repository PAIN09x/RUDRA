"""Host operating system, Python, CPU, memory, disk, and power telemetry."""

from __future__ import annotations

import platform
import shutil
import sys
from pathlib import Path
from typing import Any

import psutil


def _read_cpu_model() -> str:
    """Return a clean CPU model string without fabricating missing data."""
    processor = platform.processor().strip()
    if processor:
        return processor
    return "unavailable"


def _read_battery_status() -> dict[str, Any]:
    """Read battery and AC power telemetry when supported by the host."""
    try:
        battery = psutil.sensors_battery()
    except Exception:
        battery = None

    if battery is None:
        return {
            "available": False,
            "power_plugged": None,
            "percent": None,
        }

    return {
        "available": True,
        "power_plugged": battery.power_plugged,
        "percent": round(float(battery.percent), 1) if battery.percent is not None else None,
    }


def collect_system_info(target_path: Path | None = None) -> dict[str, Any]:
    """Collect structured OS, Python, CPU, RAM, disk, and power information."""
    disk_target = target_path if target_path is not None else Path.cwd()
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(disk_target)

    physical_cores = psutil.cpu_count(logical=False)
    logical_cores = psutil.cpu_count(logical=True)

    return {
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "platform": platform.platform(),
            "architecture": platform.machine(),
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable_name": Path(sys.executable).name,
            "in_venv": sys.prefix != sys.base_prefix,
        },
        "cpu": {
            "model": _read_cpu_model(),
            "physical_cores": physical_cores if physical_cores is not None else "unavailable",
            "logical_cores": logical_cores if logical_cores is not None else "unavailable",
        },
        "memory": {
            "total_bytes": int(vm.total),
            "available_bytes": int(vm.available),
            "total_gb": round(vm.total / (1024**3), 3),
            "available_gb": round(vm.available / (1024**3), 3),
            "available_mb": round(vm.available / (1024**2), 1),
            "percent_used": round(float(vm.percent), 1),
        },
        "disk": {
            "path": str(disk_target.anchor or disk_target),
            "total_bytes": int(disk.total),
            "free_bytes": int(disk.free),
            "total_gb": round(disk.total / (1024**3), 2),
            "free_gb": round(disk.free / (1024**3), 2),
        },
        "power": _read_battery_status(),
    }
