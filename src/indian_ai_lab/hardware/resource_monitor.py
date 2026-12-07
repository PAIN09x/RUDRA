"""Live CPU, RAM, disk, and GPU telemetry snapshot collector for Phase 01."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import psutil
import torch

from indian_ai_lab.hardware.gpu_info import _query_nvml


def sample_resource_usage(
    device: torch.device,
    target_path: Path | None = None,
) -> dict[str, Any]:
    """Capture live process RSS, system memory, disk free space, and CUDA/NVML telemetry."""
    proc = psutil.Process(os.getpid())
    rss_mb = round(proc.memory_info().rss / (1024**2), 2)
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage(target_path if target_path is not None else Path.cwd())

    gpu_temp_c: float | str = "unavailable"
    gpu_util_pct: float | str = "unavailable"
    vram_free_mb: float | str = "unavailable"
    vram_total_mb: float | str = "unavailable"
    peak_alloc_mb: float | None = None
    peak_reserved_mb: float | None = None

    if device.type == "cuda" and torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(0)
        vram_free_mb = round(free_b / (1024**2), 2)
        vram_total_mb = round(total_b / (1024**2), 2)
        peak_alloc_mb = round(torch.cuda.max_memory_allocated(0) / (1024**2), 3)
        peak_reserved_mb = round(torch.cuda.max_memory_reserved(0) / (1024**2), 3)

        nvml = _query_nvml()
        if isinstance(nvml, dict) and "error" not in nvml:
            gpu_temp_c = nvml.get("temperature_c", "unavailable")
            gpu_util_pct = nvml.get("utilization_percent", "unavailable")

    return {
        "process_rss_mb": rss_mb,
        "system_ram_available_mb": round(vm.available / (1024**2), 1),
        "system_ram_total_mb": round(vm.total / (1024**2), 1),
        "system_ram_percent_used": round(float(vm.percent), 1),
        "disk_free_mb": round(disk.free / (1024**2), 1),
        "vram_free_mb": vram_free_mb,
        "vram_total_mb": vram_total_mb,
        "peak_vram_allocated_mb": peak_alloc_mb,
        "peak_vram_reserved_mb": peak_reserved_mb,
        "gpu_temperature_c": gpu_temp_c,
        "gpu_utilization_percent": gpu_util_pct,
    }
