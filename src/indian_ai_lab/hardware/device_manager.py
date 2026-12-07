"""Device, precision, thread-count, and deterministic execution manager."""

from __future__ import annotations

import os

import torch

from indian_ai_lab.hardware.compatibility import (
    assess_hardware_compatibility,
    resolve_compute_device,
)
from indian_ai_lab.hardware.gpu_info import collect_gpu_info
from indian_ai_lab.hardware.system_info import collect_system_info

SUPPORTED_PRECISIONS = {"float32", "float16"}
UNSUPPORTED_PRECISIONS = {"bfloat16", "bf16", "fp8", "fp4"}


class DeviceManager:
    """Centralizes safe compute device selection, thread caps, and precision validation."""

    def __init__(
        self,
        requested_device: str = "auto",
        precision: str = "float32",
        max_cpu_threads: int = 4,
        deterministic: bool = True,
    ) -> None:
        prec = precision.strip().lower()
        if prec in UNSUPPORTED_PRECISIONS:
            raise ValueError(
                f"Precision {precision!r} is disabled on GTX 1650 (sm_75) due to lack of native hardware support."
            )
        if prec not in SUPPORTED_PRECISIONS:
            raise ValueError(f"Unsupported precision {precision!r}; expected one of {sorted(SUPPORTED_PRECISIONS)}.")

        self.requested_device = requested_device
        self.precision = prec
        self.max_cpu_threads = max(1, int(max_cpu_threads))
        self.deterministic = bool(deterministic)
        if self.deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

        system_info = collect_system_info()
        gpu_info = collect_gpu_info()
        self.assessment = assess_hardware_compatibility(system_info, gpu_info)
        self.device = resolve_compute_device(requested_device, assessment=self.assessment)

        if self.precision == "float16" and self.device.type != "cuda":
            raise ValueError("float16 precision requires a verified CUDA device.")

        self.dtype = torch.float16 if self.precision == "float16" else torch.float32
        self._apply_runtime_settings()

    def _apply_runtime_settings(self) -> None:
        torch.set_num_threads(self.max_cpu_threads)
        torch.use_deterministic_algorithms(self.deterministic)
        if hasattr(torch.backends, "cudnn"):
            torch.backends.cudnn.deterministic = self.deterministic
            if self.deterministic:
                torch.backends.cudnn.benchmark = False

    def reset_peak_memory(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(0)

    def synchronize(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize()
