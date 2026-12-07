"""NVIDIA GPU detection via PyTorch, optional NVML (nvidia-ml-py), and nvidia-smi fallback."""

from __future__ import annotations

import shutil
import subprocess
from typing import Any

import torch


def parse_nvidia_smi_csv(raw_output: str) -> dict[str, Any]:
    """Parse a single CSV line from nvidia-smi without assuming every sensor exists.

    Expected query fields:
    name, driver_version, memory.total, memory.used, memory.free,
    temperature.gpu, utilization.gpu, compute_cap
    """
    text = raw_output.strip()
    if not text:
        raise ValueError("Empty nvidia-smi output")

    first_line = text.splitlines()[0]
    parts = [item.strip() for item in first_line.split(",")]
    if len(parts) < 8:
        raise ValueError(f"Malformed nvidia-smi output: expected >=8 fields, got {len(parts)}")

    def _to_float_or_unavailable(raw: str) -> float | str:
        lowered = raw.lower()
        if not raw or "n/a" in lowered or "not supported" in lowered:
            return "unavailable"
        try:
            return float(raw)
        except ValueError as exc:
            raise ValueError(f"Invalid numeric sensor value in nvidia-smi output: {raw!r}") from exc

    return {
        "name": parts[0] or "unavailable",
        "driver_version": parts[1] or "unavailable",
        "vram_total_mb": _to_float_or_unavailable(parts[2]),
        "vram_used_mb": _to_float_or_unavailable(parts[3]),
        "vram_free_mb": _to_float_or_unavailable(parts[4]),
        "temperature_c": _to_float_or_unavailable(parts[5]),
        "utilization_percent": _to_float_or_unavailable(parts[6]),
        "compute_capability": parts[7] or "unavailable",
    }


def _query_nvml() -> dict[str, Any] | None:
    """Attempt to read live GPU telemetry using nvidia-ml-py (pynvml)."""
    try:
        import pynvml  # type: ignore[import-not-found]
    except ImportError:
        return None

    try:
        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        if count <= 0:
            return {"device_count": 0}
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode("utf-8", errors="replace")
        driver = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(driver, bytes):
            driver = driver.decode("utf-8", errors="replace")
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        try:
            temp_c: float | str = float(
                pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
            )
        except Exception:
            temp_c = "unavailable"
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            util_pct: float | str = float(util.gpu)
        except Exception:
            util_pct = "unavailable"
        try:
            major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
            compute_cap: str = f"{major}.{minor}"
        except Exception:
            compute_cap = "unavailable"

        return {
            "source": "nvml",
            "device_count": count,
            "name": name,
            "driver_version": driver,
            "vram_total_mb": round(mem.total / (1024**2), 1),
            "vram_used_mb": round(mem.used / (1024**2), 1),
            "vram_free_mb": round(mem.free / (1024**2), 1),
            "temperature_c": temp_c,
            "utilization_percent": util_pct,
            "compute_capability": compute_cap,
        }
    except Exception as exc:
        return {"source": "nvml", "error": str(exc)}
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def _query_nvidia_smi() -> dict[str, Any] | None:
    """Query GPU telemetry via nvidia-smi without shell=True."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=name,driver_version,memory.total,memory.used,memory.free,"
                "temperature.gpu,utilization.gpu,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except Exception as exc:
        return {"source": "nvidia-smi", "error": str(exc)}

    if proc.returncode != 0:
        return {
            "source": "nvidia-smi",
            "error": (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip(),
        }

    try:
        parsed = parse_nvidia_smi_csv(proc.stdout)
        parsed["source"] = "nvidia-smi"
        parsed["device_count"] = len([ln for ln in proc.stdout.splitlines() if ln.strip()])
        return parsed
    except ValueError as exc:
        return {"source": "nvidia-smi", "error": str(exc)}


def collect_gpu_info() -> dict[str, Any]:
    """Collect CUDA runtime, PyTorch capability, and live NVIDIA GPU sensor telemetry."""
    pytorch_version = str(torch.__version__)
    pytorch_cuda_version = str(torch.version.cuda) if torch.version.cuda else "unavailable"

    try:
        cuda_available = bool(torch.cuda.is_available())
    except Exception as exc:
        cuda_available = False
        cuda_error = str(exc)
    else:
        cuda_error = None

    torch_gpu: dict[str, Any] = {
        "cuda_available": cuda_available,
        "device_count": 0,
        "name": "unavailable",
        "compute_capability": "unavailable",
        "vram_total_mb": "unavailable",
        "vram_free_mb": "unavailable",
        "arch_list": [],
        "fp16_supported": False,
        "bf16_supported": False,
        "tensor_core_expected": False,
    }

    if cuda_available:
        try:
            count = int(torch.cuda.device_count())
            torch_gpu["device_count"] = count
            if count > 0:
                props = torch.cuda.get_device_properties(0)
                major, minor = int(props.major), int(props.minor)
                free_bytes, total_bytes = torch.cuda.mem_get_info(0)
                torch_gpu["name"] = str(props.name)
                torch_gpu["compute_capability"] = f"{major}.{minor}"
                torch_gpu["vram_total_mb"] = round(total_bytes / (1024**2), 1)
                torch_gpu["vram_free_mb"] = round(free_bytes / (1024**2), 1)
                torch_gpu["arch_list"] = list(torch.cuda.get_arch_list())
                # Turing (sm_75) GTX 1650 (TU117) supports FP16 compute, not Tensor Cores or native BF16.
                torch_gpu["fp16_supported"] = (major, minor) >= (7, 0)
                torch_gpu["bf16_supported"] = (major, minor) >= (8, 0)
                torch_gpu["tensor_core_expected"] = (major, minor) >= (7, 0) and "GTX 1650" not in str(props.name).upper()
        except Exception as exc:
            cuda_error = str(exc)

    telemetry = _query_nvml()
    if telemetry is None or "error" in telemetry:
        smi_telemetry = _query_nvidia_smi()
        if smi_telemetry is not None:
            if telemetry is not None and "error" in telemetry:
                smi_telemetry["nvml_fallback_reason"] = telemetry["error"]
            telemetry = smi_telemetry

    telemetry_error = telemetry.get("error") if isinstance(telemetry, dict) else None

    return {
        "pytorch_version": pytorch_version,
        "pytorch_cuda_runtime": pytorch_cuda_version,
        "cuda_available": cuda_available,
        "cuda_error": cuda_error,
        "torch_device": torch_gpu,
        "telemetry": telemetry if telemetry is not None else {"source": "none", "available": False},
        "telemetry_error": telemetry_error,
        "gpu_present": cuda_available or (
            isinstance(telemetry, dict) and telemetry.get("device_count", 0) > 0
        ),
    }
