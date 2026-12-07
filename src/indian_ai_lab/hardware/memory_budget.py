"""Conservative resource budgets and genuine CUDA OOM detection for consumer hardware."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


class ResourceBudgetExceeded(RuntimeError):
    """Raised when preflight or runtime hardware checks violate configured safety budgets."""


@dataclass(frozen=True)
class ResourceBudget:
    """Configurable hardware safety limits tailored to 4 GB VRAM / 8 GB RAM hosts."""

    min_free_ram_mb: float = 256.0
    min_free_vram_mb: float = 256.0
    min_free_disk_mb: float = 512.0
    max_gpu_temp_c: float = 82.0
    max_cpu_threads: int = 4
    max_checkpoint_bytes: int = 52_428_800
    dataloader_num_workers: int = 0

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> ResourceBudget:
        return cls(
            min_free_ram_mb=float(raw.get("min_free_ram_mb", 256.0)),
            min_free_vram_mb=float(raw.get("min_free_vram_mb", 256.0)),
            min_free_disk_mb=float(raw.get("min_free_disk_mb", 512.0)),
            max_gpu_temp_c=float(raw.get("max_gpu_temp_c", 82.0)),
            max_cpu_threads=int(raw.get("max_cpu_threads", 4)),
            max_checkpoint_bytes=int(raw.get("max_checkpoint_bytes", 52_428_800)),
            dataloader_num_workers=int(raw.get("dataloader_num_workers", 0)),
        )


def check_resource_budget(snapshot: dict[str, Any], budget: ResourceBudget, device_type: str) -> list[str]:
    """Validate live system/GPU telemetry against budget; return warnings or raise on violation."""
    warnings: list[str] = []

    free_ram = float(snapshot["system_ram_available_mb"])
    if free_ram < budget.min_free_ram_mb:
        raise ResourceBudgetExceeded(
            f"Available system RAM ({free_ram:.1f} MiB) is below budget minimum "
            f"({budget.min_free_ram_mb:.1f} MiB)."
        )
    if free_ram < 1024.0:
        warnings.append(f"LOW_SYSTEM_RAM_PRESSURE ({free_ram:.1f} MiB free)")

    free_disk = float(snapshot["disk_free_mb"])
    if free_disk < budget.min_free_disk_mb:
        raise ResourceBudgetExceeded(
            f"Free disk space ({free_disk:.1f} MiB) is below budget minimum "
            f"({budget.min_free_disk_mb:.1f} MiB)."
        )

    if device_type == "cuda":
        vram_free = snapshot.get("vram_free_mb")
        if isinstance(vram_free, (int, float)) and float(vram_free) < budget.min_free_vram_mb:
            raise ResourceBudgetExceeded(
                f"Free GPU VRAM ({float(vram_free):.1f} MiB) is below budget minimum "
                f"({budget.min_free_vram_mb:.1f} MiB)."
            )

        gpu_temp = snapshot.get("gpu_temperature_c")
        if isinstance(gpu_temp, (int, float)):
            if float(gpu_temp) >= budget.max_gpu_temp_c:
                raise ResourceBudgetExceeded(
                    f"GPU temperature ({float(gpu_temp):.1f} C) reached safety limit "
                    f"({budget.max_gpu_temp_c:.1f} C)."
                )
        else:
            warnings.append("GPU_TEMPERATURE_UNAVAILABLE")

    return warnings


def is_cuda_oom_error(exc: BaseException) -> bool:
    """Strictly distinguish genuine CUDA out-of-memory failures from unrelated exceptions."""
    try:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except Exception:
        pass

    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "cuda out of memory" in msg or "cublas_status_alloc_failed" in msg
    return False
