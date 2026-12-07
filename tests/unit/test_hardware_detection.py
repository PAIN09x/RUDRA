"""Unit tests for hardware schema, missing GPU fallback, malformed telemetry, and low RAM."""

from __future__ import annotations

import pytest

from indian_ai_lab.hardware.compatibility import (
    assess_hardware_compatibility,
    build_hardware_report,
    resolve_compute_device,
)
from indian_ai_lab.hardware.gpu_info import parse_nvidia_smi_csv


def test_hardware_report_schema_present() -> None:
    report = build_hardware_report()
    for key in ("schema_version", "system", "gpu", "assessment"):
        assert key in report
    assert "memory" in report["system"]
    assert "primary_capability" in report["assessment"]


def test_parse_nvidia_smi_csv_valid_and_missing_sensors() -> None:
    valid = "NVIDIA GeForce GTX 1650, 610.47, 4096, 175, 3764, [N/A], Not Supported, 7.5"
    parsed = parse_nvidia_smi_csv(valid)
    assert parsed["name"] == "NVIDIA GeForce GTX 1650"
    assert parsed["vram_total_mb"] == 4096.0
    assert parsed["temperature_c"] == "unavailable"
    assert parsed["utilization_percent"] == "unavailable"
    assert parsed["compute_capability"] == "7.5"


def test_parse_nvidia_smi_csv_malformed_raises() -> None:
    with pytest.raises(ValueError):
        parse_nvidia_smi_csv("")
    with pytest.raises(ValueError):
        parse_nvidia_smi_csv("GTX 1650, 610.47")
    with pytest.raises(ValueError):
        parse_nvidia_smi_csv("GTX 1650, 610.47, bad_num, 0, 0, 50, 0, 7.5")


def test_missing_gpu_falls_back_to_cpu_only() -> None:
    sys_info = {"memory": {"available_mb": 4096.0, "total_gb": 16.0}}
    gpu_info = {
        "cuda_available": False,
        "cuda_error": None,
        "telemetry": {"source": "none", "available": False},
        "telemetry_error": None,
        "torch_device": {},
    }
    assess = assess_hardware_compatibility(sys_info, gpu_info)
    assert assess.primary_capability == "CPU_ONLY"
    assert assess.selected_device == "cpu"
    assert assess.supported_precisions == ["float32"]


def test_low_memory_and_gpu_driver_error_flags() -> None:
    sys_info = {"memory": {"available_mb": 128.0, "total_gb": 8.0}}
    gpu_info = {
        "cuda_available": False,
        "cuda_error": "driver mismatch",
        "telemetry": {"device_count": 1, "temperature_c": "unavailable"},
        "telemetry_error": None,
        "torch_device": {},
    }
    assess = assess_hardware_compatibility(sys_info, gpu_info)
    assert assess.primary_capability == "INSUFFICIENT_MEMORY"
    assert assess.selected_device == "cpu"
    assert "INSUFFICIENT_MEMORY" in assess.warning_flags
    assert "CONSTRAINED_TOTAL_RAM_8GB_CLASS" in assess.warning_flags
    assert "THERMAL_SENSOR_UNAVAILABLE" in assess.warning_flags
    assert "CUDA_UNAVAILABLE_WITH_GPU_OR_DRIVER_ISSUE" in assess.warning_flags


def test_unsupported_gpu_compute_capability_classified() -> None:
    sys_info = {"memory": {"available_mb": 4096.0, "total_gb": 16.0}}
    gpu_info = {
        "cuda_available": True,
        "cuda_error": None,
        "telemetry": {"device_count": 1, "temperature_c": 50.0},
        "telemetry_error": None,
        "torch_device": {
            "compute_capability": "6.1",
            "vram_free_mb": 3000.0,
            "fp16_supported": False,
            "bf16_supported": False,
            "tensor_core_expected": False,
        },
    }
    assess = assess_hardware_compatibility(sys_info, gpu_info)
    assert assess.primary_capability == "UNSUPPORTED_GPU"
    assert assess.selected_device == "cpu"


def test_device_resolution_explicit_and_invalid(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_compute_device("cpu").type == "cpu"
    with pytest.raises(ValueError):
        resolve_compute_device("tpu")

    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    assert resolve_compute_device("auto").type == "cpu"
    with pytest.raises(RuntimeError):
        resolve_compute_device("cuda")
