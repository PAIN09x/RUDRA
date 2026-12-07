"""Hardware capability classification, device selection, and CPU/CUDA smoke verification."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from indian_ai_lab.hardware.gpu_info import collect_gpu_info
from indian_ai_lab.hardware.system_info import collect_system_info
from indian_ai_lab.utils.validation import get_project_root, load_json_config


@dataclass(frozen=True)
class CapabilityAssessment:
    """Structured result of classifying workstation compute readiness."""

    primary_capability: str
    selected_device: str
    supported_precisions: list[str]
    warning_flags: list[str]
    blocking_reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_compute_capability(raw: Any) -> tuple[int, int] | None:
    if not isinstance(raw, str) or "." not in raw:
        return None
    parts = raw.strip().split(".")
    if len(parts) != 2:
        return None
    try:
        return int(parts[0]), int(parts[1])
    except ValueError:
        return None


def assess_hardware_compatibility(
    system_info: dict[str, Any],
    gpu_info: dict[str, Any],
    limits: dict[str, Any] | None = None,
) -> CapabilityAssessment:
    """Classify workstation capabilities with multi-flag warnings."""
    if limits is None:
        limits_path = get_project_root() / "configs" / "hardware_limits.json"
        if limits_path.is_file():
            limits = load_json_config(limits_path)
        else:
            limits = {}

    ram_limits = limits.get("system_ram", {})
    gpu_limits = limits.get("gpu", {})

    min_free_ram_mb = float(ram_limits.get("min_free_mb_required", 256))
    warn_free_ram_mb = float(ram_limits.get("low_memory_warning_free_mb", 1024))
    warn_total_ram_gb = float(ram_limits.get("low_memory_warning_total_gb", 8.5))
    min_free_vram_mb = float(gpu_limits.get("min_free_vram_mb_required", 256))
    min_cc_raw = gpu_limits.get("min_compute_capability", [7, 0])
    min_cc = (int(min_cc_raw[0]), int(min_cc_raw[1]))

    warnings: list[str] = []
    blockers: list[str] = []

    mem = system_info.get("memory", {})
    avail_ram_mb = float(mem.get("available_mb", 0.0))
    total_ram_gb = float(mem.get("total_gb", 0.0))

    if total_ram_gb < warn_total_ram_gb:
        warnings.append("CONSTRAINED_TOTAL_RAM_8GB_CLASS")
    if avail_ram_mb < warn_free_ram_mb:
        warnings.append("LOW_AVAILABLE_SYSTEM_RAM")

    insufficient_ram = avail_ram_mb < min_free_ram_mb
    if insufficient_ram:
        warnings.append("INSUFFICIENT_MEMORY")
        blockers.append(
            f"Available system RAM ({avail_ram_mb:.1f} MiB) is below minimum ({min_free_ram_mb:.1f} MiB)."
        )

    cuda_available = bool(gpu_info.get("cuda_available", False))
    cuda_error = gpu_info.get("cuda_error")
    telemetry = gpu_info.get("telemetry", {})
    telemetry_error = gpu_info.get("telemetry_error")
    torch_dev = gpu_info.get("torch_device", {})

    if telemetry_error:
        warnings.append("GPU_TELEMETRY_ERROR")
    if isinstance(telemetry, dict) and telemetry.get("temperature_c") == "unavailable":
        warnings.append("THERMAL_SENSOR_UNAVAILABLE")

    gpu_present_in_telemetry = (
        isinstance(telemetry, dict) and int(telemetry.get("device_count", 0) or 0) > 0
    )

    if cuda_available:
        cc_tuple = _parse_compute_capability(torch_dev.get("compute_capability"))
        vram_free_mb = torch_dev.get("vram_free_mb")
        supported_precisions = ["float32"]
        if torch_dev.get("fp16_supported"):
            supported_precisions.append("float16")
        if not torch_dev.get("bf16_supported"):
            warnings.append("NO_NATIVE_BF16")
        if not torch_dev.get("tensor_core_expected"):
            warnings.append("NO_TENSOR_CORES")

        if cc_tuple is not None and cc_tuple < min_cc:
            primary = "INSUFFICIENT_MEMORY" if insufficient_ram else "UNSUPPORTED_GPU"
            warnings.append("UNSUPPORTED_GPU_COMPUTE_CAPABILITY")
            selected = "cpu"
        elif isinstance(vram_free_mb, (int, float)) and vram_free_mb < min_free_vram_mb:
            primary = "INSUFFICIENT_MEMORY"
            warnings.append("LOW_FREE_VRAM")
            selected = "cpu"
        elif insufficient_ram:
            primary = "INSUFFICIENT_MEMORY"
            selected = "cpu"
        else:
            primary = "CUDA_GPU"
            selected = "cuda"
    else:
        supported_precisions = ["float32"]
        if cuda_error or telemetry_error or (gpu_present_in_telemetry and not cuda_available):
            primary = "INSUFFICIENT_MEMORY" if insufficient_ram else "GPU_DRIVER_ERROR"
            warnings.append("CUDA_UNAVAILABLE_WITH_GPU_OR_DRIVER_ISSUE")
        else:
            primary = "INSUFFICIENT_MEMORY" if insufficient_ram else "CPU_ONLY"
        selected = "cpu"

    return CapabilityAssessment(
        primary_capability=primary,
        selected_device=selected,
        supported_precisions=supported_precisions,
        warning_flags=sorted(set(warnings)),
        blocking_reasons=blockers,
    )


def build_hardware_report(target_path: Path | None = None) -> dict[str, Any]:
    """Build a complete structured hardware and capability report."""
    system_info = collect_system_info(target_path=target_path)
    gpu_info = collect_gpu_info()
    assessment = assess_hardware_compatibility(system_info=system_info, gpu_info=gpu_info)
    return {
        "schema_version": "1.0.0",
        "system": system_info,
        "gpu": gpu_info,
        "assessment": assessment.to_dict(),
    }


def resolve_compute_device(requested: str, assessment: CapabilityAssessment | None = None) -> torch.device:
    """Resolve 'auto', 'cpu', or 'cuda' safely without silent CUDA fabrication."""
    mode = requested.strip().lower()
    if mode == "cpu":
        return torch.device("cpu")
    if mode == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device explicitly requested, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    if mode == "auto":
        if assessment is not None:
            return torch.device(assessment.selected_device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unsupported device option {requested!r}; expected 'auto', 'cpu', or 'cuda'.")


def run_cpu_smoke_check() -> dict[str, Any]:
    """Execute deterministic CPU tensor, matmul, autograd, forward, backward, and optimizer checks."""
    torch.manual_seed(1234)
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    b = torch.tensor([[5.0, 6.0], [7.0, 8.0]], dtype=torch.float32)
    product = a @ b
    expected = torch.tensor([[19.0, 22.0], [43.0, 50.0]], dtype=torch.float32)
    matmul_max_err = float((product - expected).abs().max().item())
    if matmul_max_err > 1e-6:
        raise AssertionError(f"CPU matmul verification failed: max_err={matmul_max_err}")

    # Autograd scalar check: y = sum(x^2), dy/dx = 2*x
    x = torch.tensor([2.0, -3.0, 4.0], dtype=torch.float32, requires_grad=True)
    y = (x**2).sum()
    y.backward()
    grad_err = float((x.grad - 2.0 * x.detach()).abs().max().item())
    if grad_err > 1e-6:
        raise AssertionError(f"CPU autograd verification failed: grad_err={grad_err}")

    # Forward + backward + optimizer update check
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 2))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    inputs = torch.randn(16, 8, dtype=torch.float32)
    targets = torch.randint(0, 2, (16,), dtype=torch.long)

    before_weight = model[0].weight.detach().clone()
    logits = model(inputs)
    loss = nn.functional.cross_entropy(logits, targets)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = float(model[0].weight.grad.norm().item())
    optimizer.step()
    weight_delta = float((model[0].weight.detach() - before_weight).abs().max().item())

    if grad_norm <= 0.0 or weight_delta <= 0.0:
        raise AssertionError("CPU optimizer step did not update model parameters.")

    return {
        "status": "PASS",
        "device": "cpu",
        "matmul_max_err": matmul_max_err,
        "autograd_grad_err": grad_err,
        "loss": round(float(loss.item()), 6),
        "grad_norm": round(grad_norm, 6),
        "max_weight_delta": round(weight_delta, 6),
    }


def run_cuda_smoke_check() -> dict[str, Any]:
    """Execute real CUDA tensor transfer, matmul, forward/backward/optimizer step, and CPU parity check."""
    if not torch.cuda.is_available():
        return {
            "status": "BLOCKED",
            "device": "cuda",
            "reason": "torch.cuda.is_available() returned False",
        }

    try:
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(0)
        torch.manual_seed(1234)

        cpu_a = torch.randn(64, 64, dtype=torch.float32)
        cpu_b = torch.randn(64, 64, dtype=torch.float32)
        cpu_ref = cpu_a @ cpu_b

        gpu_a = cpu_a.to("cuda")
        gpu_b = cpu_b.to("cuda")
        gpu_out = gpu_a @ gpu_b
        torch.cuda.synchronize()
        gpu_out_cpu = gpu_out.to("cpu")
        matmul_diff = float((gpu_out_cpu - cpu_ref).abs().max().item())
        if matmul_diff > 1e-4:
            raise AssertionError(f"CUDA vs CPU matmul discrepancy too high: {matmul_diff}")

        # Parity check for forward + backward + AdamW step
        torch.manual_seed(99)
        cpu_model = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 4))
        gpu_model = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 4)).to("cuda")
        gpu_model.load_state_dict({k: v.to("cuda") for k, v in cpu_model.state_dict().items()})

        cpu_opt = torch.optim.AdamW(cpu_model.parameters(), lr=0.01)
        gpu_opt = torch.optim.AdamW(gpu_model.parameters(), lr=0.01)

        x_cpu = torch.randn(16, 8, dtype=torch.float32)
        y_cpu = torch.randint(0, 4, (16,), dtype=torch.long)
        x_gpu = x_cpu.to("cuda")
        y_gpu = y_cpu.to("cuda")

        cpu_loss = nn.functional.cross_entropy(cpu_model(x_cpu), y_cpu)
        cpu_opt.zero_grad(set_to_none=True)
        cpu_loss.backward()
        cpu_opt.step()

        gpu_loss = nn.functional.cross_entropy(gpu_model(x_gpu), y_gpu)
        gpu_opt.zero_grad(set_to_none=True)
        gpu_loss.backward()
        gpu_opt.step()
        torch.cuda.synchronize()

        loss_diff = abs(float(gpu_loss.item()) - float(cpu_loss.item()))
        param_diff = max(
            float((p_gpu.detach().cpu() - p_cpu.detach()).abs().max().item())
            for p_gpu, p_cpu in zip(gpu_model.parameters(), cpu_model.parameters(), strict=True)
        )
        if loss_diff > 1e-4 or param_diff > 1e-4:
            raise AssertionError(
                f"CUDA vs CPU training step mismatch: loss_diff={loss_diff}, param_diff={param_diff}"
            )

        peak_allocated_mb = round(torch.cuda.max_memory_allocated(0) / (1024**2), 3)
        peak_reserved_mb = round(torch.cuda.max_memory_reserved(0) / (1024**2), 3)

        return {
            "status": "PASS",
            "device": "cuda",
            "device_name": torch.cuda.get_device_name(0),
            "matmul_max_cpu_diff": matmul_diff,
            "train_step_loss_diff": loss_diff,
            "train_step_param_max_diff": param_diff,
            "peak_vram_allocated_mb": peak_allocated_mb,
            "peak_vram_reserved_mb": peak_reserved_mb,
        }
    except Exception as exc:
        return {
            "status": "FAIL",
            "device": "cuda",
            "error": f"{type(exc).__name__}: {exc}",
        }
