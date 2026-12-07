"""Bounded CPU and GPU performance benchmarks with memory and thermal guards."""

from __future__ import annotations

import statistics
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from indian_ai_lab.hardware.gpu_info import collect_gpu_info
from indian_ai_lab.hardware.system_info import collect_system_info
from indian_ai_lab.utils.validation import atomic_write_json, get_project_root, load_json_config


def _summarize_timings(durations_s: list[float], work_units: float | None = None) -> dict[str, Any]:
    """Compute median, IQR, min, max, and optional throughput from measured seconds."""
    ms = [d * 1000.0 for d in durations_s]
    median_s = statistics.median(durations_s)
    sorted_ms = sorted(ms)
    mid = len(sorted_ms) // 2
    lower = sorted_ms[:mid]
    upper = sorted_ms[mid + (len(sorted_ms) % 2) :]
    iqr_ms = (statistics.median(upper) - statistics.median(lower)) if lower and upper else 0.0
    result: dict[str, Any] = {
        "trials": len(durations_s),
        "median_ms": round(median_s * 1000.0, 4),
        "iqr_ms": round(iqr_ms, 4),
        "stdev_ms": round(statistics.stdev(ms), 4) if len(ms) > 1 else 0.0,
        "min_ms": round(min(ms), 4),
        "max_ms": round(max(ms), 4),
    }
    if work_units is not None and median_s > 0.0:
        result["median_throughput_per_sec"] = round(work_units / median_s, 3)
    return result


def _check_thermal_guard(gpu_info: dict[str, Any], max_temp_c: float) -> tuple[bool, str]:
    """Check GPU temperature sensor against configurable thermal limit."""
    telemetry = gpu_info.get("telemetry", {})
    temp = telemetry.get("temperature_c") if isinstance(telemetry, dict) else "unavailable"
    if not isinstance(temp, (int, float)):
        return True, "Thermal telemetry unavailable; continuing with conservative bounded workload."
    if float(temp) >= max_temp_c:
        return False, f"GPU temperature {temp}C >= configured safety limit {max_temp_c}C."
    return True, f"GPU temperature {temp}C < limit {max_temp_c}C."


def _bench_matmul(
    device: torch.device,
    size: int,
    dtype: torch.dtype,
    warmup: int,
    trials: int,
    max_seconds: float,
) -> dict[str, Any]:
    a = torch.randn(size, size, device=device, dtype=dtype)
    b = torch.randn(size, size, device=device, dtype=dtype)
    flops = 2.0 * (size**3)

    for _ in range(warmup):
        _ = a @ b
        if device.type == "cuda":
            torch.cuda.synchronize()

    durations: list[float] = []
    start_budget = time.perf_counter()
    for _ in range(trials):
        if time.perf_counter() - start_budget > max_seconds:
            break
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = a @ b
        if device.type == "cuda":
            torch.cuda.synchronize()
        durations.append(time.perf_counter() - t0)

    summary = _summarize_timings(durations, work_units=flops / 1e9)
    summary["matrix_shape"] = [size, size]
    summary["dtype"] = str(dtype).replace("torch.", "")
    summary["throughput_unit"] = "GFLOP/s (synthetic dense matmul, NOT LLM token throughput)"
    return summary


def _bench_train_step(
    device: torch.device,
    warmup: int,
    trials: int,
    max_seconds: float,
) -> dict[str, Any]:
    batch_size = 64
    model = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 4)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(batch_size, 64, device=device, dtype=torch.float32)
    y = torch.randint(0, 4, (batch_size,), device=device, dtype=torch.long)

    for _ in range(warmup):
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()

    durations: list[float] = []
    start_budget = time.perf_counter()
    for _ in range(trials):
        if time.perf_counter() - start_budget > max_seconds:
            break
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model(x), y)
        loss.backward()
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        durations.append(time.perf_counter() - t0)

    summary = _summarize_timings(durations, work_units=float(batch_size))
    summary["batch_size"] = batch_size
    summary["dtype"] = "float32"
    summary["throughput_unit"] = "samples/s (small MLP smoke step)"
    return summary


def _bench_transfers(elements: int, warmup: int, trials: int) -> dict[str, Any]:
    cpu_tensor = torch.randn(elements, dtype=torch.float32)
    size_mb = (elements * 4) / (1024**2)

    for _ in range(warmup):
        g = cpu_tensor.to("cuda")
        _ = g.to("cpu")
        torch.cuda.synchronize()

    h2d_times: list[float] = []
    d2h_times: list[float] = []
    for _ in range(trials):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g = cpu_tensor.to("cuda")
        torch.cuda.synchronize()
        h2d_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        _ = g.to("cpu")
        torch.cuda.synchronize()
        d2h_times.append(time.perf_counter() - t1)

    h2d = _summarize_timings(h2d_times, work_units=size_mb / 1024.0)
    h2d["throughput_unit"] = "GiB/s"
    d2h = _summarize_timings(d2h_times, work_units=size_mb / 1024.0)
    d2h["throughput_unit"] = "GiB/s"
    return {
        "payload_mb": round(size_mb, 2),
        "host_to_device": h2d,
        "device_to_host": d2h,
    }


def render_benchmark_chart(results: dict[str, Any], output_path: Path) -> Path:
    """Plot measured CPU vs GPU median operation latency (ms)."""
    labels: list[str] = []
    medians: list[float] = []
    colors: list[str] = []

    cpu = results.get("cpu")
    if isinstance(cpu, dict) and cpu.get("status") == "PASS":
        labels.append("CPU MatMul\n(512x512 FP32)")
        medians.append(float(cpu["matmul_fp32"]["median_ms"]))
        colors.append("#2b6cb0")

        labels.append("CPU MLP Step\n(batch 64 FP32)")
        medians.append(float(cpu["train_step_fp32"]["median_ms"]))
        colors.append("#4299e1")

    gpu = results.get("gpu")
    if isinstance(gpu, dict) and gpu.get("status") == "PASS":
        labels.append("GPU MatMul\n(1024x1024 FP32)")
        medians.append(float(gpu["matmul_fp32"]["median_ms"]))
        colors.append("#2f855a")

        if "matmul_fp16" in gpu:
            labels.append("GPU MatMul\n(1024x1024 FP16)")
            medians.append(float(gpu["matmul_fp16"]["median_ms"]))
            colors.append("#48bb78")

        labels.append("GPU MLP Step\n(batch 64 FP32)")
        medians.append(float(gpu["train_step_fp32"]["median_ms"]))
        colors.append("#38a169")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.6), dpi=140)
    if labels:
        bars = ax.bar(labels, medians, color=colors)
        for bar, val in zip(bars, medians, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height(),
                f"{val:.3f} ms",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    else:
        ax.text(0.5, 0.5, "No benchmark measurements available", ha="center", va="center")

    ax.set_ylabel("Median Latency (ms) — lower is faster")
    ax.set_title("INDIAN AI LAB Phase 00 — Measured Bounded Hardware Benchmarks")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def run_benchmarks(
    device_mode: str = "auto",
    save_outputs: bool = True,
    generate_chart: bool = True,
) -> dict[str, Any]:
    """Run bounded CPU and optional CUDA benchmarks respecting memory and thermal limits."""
    root = get_project_root()
    limits = load_json_config(root / "configs" / "hardware_limits.json")
    bench_cfg = limits["benchmarks"]
    ram_cfg = limits["system_ram"]
    gpu_cfg = limits["gpu"]

    system_info = collect_system_info(root)
    gpu_info = collect_gpu_info()

    avail_ram_mb = float(system_info["memory"]["available_mb"])
    min_ram_mb = float(ram_cfg["min_free_mb_required"])
    if avail_ram_mb < min_ram_mb:
        raise RuntimeError(
            f"Aborting benchmark: available RAM {avail_ram_mb:.1f} MiB < required {min_ram_mb:.1f} MiB."
        )

    warmup = int(bench_cfg["warmup_iterations"])
    trials = int(bench_cfg["timed_trials"])
    max_s = float(bench_cfg["max_benchmark_seconds"])
    cpu_size = int(bench_cfg["cpu_matrix_size"])
    gpu_size = int(bench_cfg["gpu_matrix_size"])
    xfer_elems = int(bench_cfg["transfer_tensor_elements"])

    mode = device_mode.strip().lower()
    if mode not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Unsupported benchmark device mode: {device_mode!r}")

    cpu_results: dict[str, Any] = {"status": "SKIPPED"}
    if mode in {"auto", "cpu"}:
        cpu_results = {
            "status": "PASS",
            "matmul_fp32": _bench_matmul(torch.device("cpu"), cpu_size, torch.float32, warmup, trials, max_s),
            "train_step_fp32": _bench_train_step(torch.device("cpu"), warmup, trials, max_s),
        }

    gpu_results: dict[str, Any] = {"status": "SKIPPED"}
    thermal_ok, thermal_note = _check_thermal_guard(gpu_info, float(gpu_cfg["max_safe_temperature_c"]))

    if mode in {"auto", "cuda"}:
        if not torch.cuda.is_available():
            gpu_results = {
                "status": "BLOCKED" if mode == "cuda" else "UNAVAILABLE",
                "reason": "CUDA is not available in PyTorch.",
            }
        elif not thermal_ok:
            gpu_results = {"status": "BLOCKED", "reason": thermal_note}
        else:
            free_vram = gpu_info["torch_device"].get("vram_free_mb", 0.0)
            min_vram = float(gpu_cfg["min_free_vram_mb_required"])
            if isinstance(free_vram, (int, float)) and free_vram < min_vram:
                gpu_results = {
                    "status": "BLOCKED",
                    "reason": f"Free VRAM {free_vram} MiB < required {min_vram} MiB.",
                }
            else:
                torch.cuda.reset_peak_memory_stats(0)
                gpu_dev = torch.device("cuda")
                gpu_data: dict[str, Any] = {
                    "status": "PASS",
                    "device_name": torch.cuda.get_device_name(0),
                    "thermal_check": thermal_note,
                    "matmul_fp32": _bench_matmul(gpu_dev, gpu_size, torch.float32, warmup, trials, max_s),
                    "train_step_fp32": _bench_train_step(gpu_dev, warmup, trials, max_s),
                    "transfers": _bench_transfers(xfer_elems, warmup, trials),
                }
                if gpu_info["torch_device"].get("fp16_supported") and gpu_cfg.get("allow_fp16_benchmark", True):
                    gpu_data["matmul_fp16"] = _bench_matmul(
                        gpu_dev, gpu_size, torch.float16, warmup, trials, max_s
                    )
                gpu_data["peak_vram_allocated_mb"] = round(
                    torch.cuda.max_memory_allocated(0) / (1024**2), 3
                )
                gpu_data["peak_vram_reserved_mb"] = round(
                    torch.cuda.max_memory_reserved(0) / (1024**2), 3
                )
                gpu_results = gpu_data

    payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "device_mode": mode,
        "configuration": bench_cfg,
        "metadata": {
            "pytorch_version": str(torch.__version__),
            "pytorch_cuda_runtime": str(torch.version.cuda),
            "cpu_model": system_info["cpu"]["model"],
            "ram_available_mb": avail_ram_mb,
            "thermal_note": thermal_note,
        },
        "disclaimer": (
            "Measured micro-benchmarks on small bounded tensors. "
            "Synthetic matrix throughput does NOT represent LLM token generation or training throughput."
        ),
        "cpu": cpu_results,
        "gpu": gpu_results,
    }

    if save_outputs:
        report_dir = root / "reports" / "phase00"
        atomic_write_json(report_dir / "benchmark_results.json", payload)
        if generate_chart:
            render_benchmark_chart(payload, report_dir / "benchmark_chart.png")
        _write_benchmark_markdown(payload, report_dir / "BENCHMARK_REPORT.md")

    return payload


def _write_benchmark_markdown(payload: dict[str, Any], path: Path) -> None:
    lines = [
        "# Benchmark Report — Phase 00",
        "",
        f"**PyTorch:** `{payload['metadata']['pytorch_version']}` (CUDA runtime `{payload['metadata']['pytorch_cuda_runtime']}`)",
        f"**CPU:** {payload['metadata']['cpu_model']}",
        f"**Thermal Guard:** {payload['metadata']['thermal_note']}",
        "",
        f"> [!NOTE]\n> {payload['disclaimer']}",
        "",
        "## CPU Measurements",
    ]
    cpu = payload["cpu"]
    if cpu.get("status") == "PASS":
        lines.extend(
            [
                f"- **MatMul ({cpu['matmul_fp32']['matrix_shape']} FP32):** median `{cpu['matmul_fp32']['median_ms']} ms` (IQR `{cpu['matmul_fp32']['iqr_ms']} ms`, `{cpu['matmul_fp32']['median_throughput_per_sec']} GFLOP/s`)",
                f"- **Small MLP Train Step (batch 64 FP32):** median `{cpu['train_step_fp32']['median_ms']} ms` (`{cpu['train_step_fp32']['median_throughput_per_sec']} samples/s`)",
            ]
        )
    else:
        lines.append(f"- Status: `{cpu.get('status')}`")

    lines.extend(["", "## GPU Measurements"])
    gpu = payload["gpu"]
    if gpu.get("status") == "PASS":
        lines.extend(
            [
                f"- **Device:** `{gpu['device_name']}`",
                f"- **MatMul ({gpu['matmul_fp32']['matrix_shape']} FP32):** median `{gpu['matmul_fp32']['median_ms']} ms` (IQR `{gpu['matmul_fp32']['iqr_ms']} ms`, `{gpu['matmul_fp32']['median_throughput_per_sec']} GFLOP/s`)",
            ]
        )
        if "matmul_fp16" in gpu:
            lines.append(
                f"- **MatMul ({gpu['matmul_fp16']['matrix_shape']} FP16):** median `{gpu['matmul_fp16']['median_ms']} ms` (IQR `{gpu['matmul_fp16']['iqr_ms']} ms`, `{gpu['matmul_fp16']['median_throughput_per_sec']} GFLOP/s`)"
            )
        lines.extend(
            [
                f"- **Small MLP Train Step (batch 64 FP32):** median `{gpu['train_step_fp32']['median_ms']} ms` (`{gpu['train_step_fp32']['median_throughput_per_sec']} samples/s`)",
                f"- **Host-to-Device ({gpu['transfers']['payload_mb']} MiB):** median `{gpu['transfers']['host_to_device']['median_ms']} ms` (`{gpu['transfers']['host_to_device']['median_throughput_per_sec']} GiB/s`)",
                f"- **Device-to-Host ({gpu['transfers']['payload_mb']} MiB):** median `{gpu['transfers']['device_to_host']['median_ms']} ms` (`{gpu['transfers']['device_to_host']['median_throughput_per_sec']} GiB/s`)",
                f"- **Peak Allocated / Reserved VRAM:** `{gpu['peak_vram_allocated_mb']} MiB` / `{gpu['peak_vram_reserved_mb']} MiB`",
            ]
        )
    else:
        lines.append(f"- Status: `{gpu.get('status')}` — {gpu.get('reason', 'not run')}")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
