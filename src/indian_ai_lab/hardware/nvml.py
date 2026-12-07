"""Query NVIDIA telemetry without loading the training runtime."""

from typing import Any


def query_nvml(pynvml: Any) -> dict[str, Any] | None:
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
