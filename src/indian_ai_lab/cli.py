"""Command-line interface for INDIAN AI LAB Phase 00."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from indian_ai_lab.hardware.benchmark import run_benchmarks
from indian_ai_lab.hardware.compatibility import (
    build_hardware_report,
    run_cpu_smoke_check,
    run_cuda_smoke_check,
)
from indian_ai_lab.storage.checkpoint import verify_and_load_weights_checkpoint
from indian_ai_lab.training.smoke_model import SmokeMLP
from indian_ai_lab.training.smoke_train import run_smoke_training
from indian_ai_lab.utils.validation import atomic_write_json, get_project_root, load_json_config


def _print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2))


def _cmd_doctor(args: argparse.Namespace) -> int:
    root = get_project_root()
    hw = build_hardware_report(root)
    cpu_smoke = run_cpu_smoke_check()
    cuda_smoke = run_cuda_smoke_check()

    result = {
        "project_root": str(root),
        "in_venv": sys.prefix != sys.base_prefix,
        "python_version": platform.python_version(),
        "assessment": hw["assessment"],
        "cpu_smoke": cpu_smoke,
        "cuda_smoke": cuda_smoke,
    }
    if args.json:
        _print_json(result)
    else:
        print("=== INDIAN AI LAB — Phase 00 Doctor ===")
        print(f"Project Root   : {root}")
        print(f"Python         : {platform.python_version()} (in_venv={result['in_venv']})")
        print(f"Capability     : {hw['assessment']['primary_capability']}")
        print(f"Selected Device: {hw['assessment']['selected_device']}")
        print(f"Warnings       : {', '.join(hw['assessment']['warning_flags']) or 'None'}")
        print(f"CPU Smoke Test : {cpu_smoke['status']}")
        print(f"CUDA Smoke Test: {cuda_smoke['status']}")
    return 0 if cpu_smoke["status"] == "PASS" else 1


def _cmd_hardware(args: argparse.Namespace) -> int:
    root = get_project_root()
    report = build_hardware_report(root)
    if args.save:
        atomic_write_json(root / "reports" / "phase00" / "hardware_report.json", report)
    if args.json:
        _print_json(report)
    else:
        sys_info = report["system"]
        gpu_info = report["gpu"]
        assess = report["assessment"]
        print("=== INDIAN AI LAB — Hardware Report ===")
        print(f"OS             : {sys_info['os']['platform']}")
        print(f"Python         : {sys_info['python']['version']} (in_venv={sys_info['python']['in_venv']})")
        print(
            f"CPU            : {sys_info['cpu']['model']} "
            f"({sys_info['cpu']['physical_cores']}C / {sys_info['cpu']['logical_cores']}T)"
        )
        print(
            f"RAM            : {sys_info['memory']['available_gb']} GiB free / "
            f"{sys_info['memory']['total_gb']} GiB total"
        )
        print(
            f"Disk           : {sys_info['disk']['free_gb']} GiB free / "
            f"{sys_info['disk']['total_gb']} GiB total"
        )
        print(f"PyTorch        : {gpu_info['pytorch_version']} (CUDA runtime: {gpu_info['pytorch_cuda_runtime']})")
        print(
            f"GPU            : {gpu_info['torch_device']['name']} "
            f"(CC {gpu_info['torch_device']['compute_capability']}, "
            f"VRAM {gpu_info['torch_device']['vram_free_mb']}/{gpu_info['torch_device']['vram_total_mb']} MiB)"
        )
        print(f"Classification : {assess['primary_capability']} -> {assess['selected_device']}")
        print(f"Precisions     : {', '.join(assess['supported_precisions'])}")
        print(f"Warnings       : {', '.join(assess['warning_flags']) or 'None'}")
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    results = run_benchmarks(
        device_mode=args.device,
        save_outputs=not args.no_save,
        generate_chart=not args.no_chart,
    )
    if args.json:
        _print_json(results)
    else:
        print("=== INDIAN AI LAB — Bounded Hardware Benchmarks ===")
        print(f"Note: {results['disclaimer']}")
        cpu = results["cpu"]
        if cpu.get("status") == "PASS":
            print(
                f"CPU MatMul 512x512 FP32  : {cpu['matmul_fp32']['median_ms']} ms "
                f"({cpu['matmul_fp32']['median_throughput_per_sec']} GFLOP/s)"
            )
            print(
                f"CPU MLP Train Step       : {cpu['train_step_fp32']['median_ms']} ms "
                f"({cpu['train_step_fp32']['median_throughput_per_sec']} samples/s)"
            )
        gpu = results["gpu"]
        if gpu.get("status") == "PASS":
            print(
                f"GPU MatMul 1024x1024 FP32: {gpu['matmul_fp32']['median_ms']} ms "
                f"({gpu['matmul_fp32']['median_throughput_per_sec']} GFLOP/s)"
            )
            if "matmul_fp16" in gpu:
                print(
                    f"GPU MatMul 1024x1024 FP16: {gpu['matmul_fp16']['median_ms']} ms "
                    f"({gpu['matmul_fp16']['median_throughput_per_sec']} GFLOP/s)"
                )
            print(
                f"GPU MLP Train Step       : {gpu['train_step_fp32']['median_ms']} ms "
                f"({gpu['train_step_fp32']['median_throughput_per_sec']} samples/s)"
            )
            print(f"GPU Peak VRAM Allocated  : {gpu['peak_vram_allocated_mb']} MiB")
        else:
            print(f"GPU Benchmark            : {gpu.get('status')} ({gpu.get('reason', '')})")
    return 0


def _cmd_train_smoke(args: argparse.Namespace) -> int:
    metrics = run_smoke_training(
        device_mode=args.device,
        max_epochs_override=args.max_epochs,
        seed_override=args.seed,
        save_outputs=not args.no_save,
    )
    if args.json:
        _print_json(metrics)
    else:
        print("=== INDIAN AI LAB — Phase 00 Scratch MLP Smoke Training ===")
        print(f"Device Used     : {metrics['device_used']} (FP32, seed={metrics['seed']})")
        print(f"Baseline Val    : loss={metrics['baseline_val']['loss']} acc={metrics['baseline_val']['accuracy']}")
        print(f"Final Val       : loss={metrics['final_val']['loss']} acc={metrics['final_val']['accuracy']}")
        print(f"Final Test      : loss={metrics['final_test']['loss']} acc={metrics['final_test']['accuracy']}")
        print(f"Learned         : {metrics['learned']} in {metrics['runtime_seconds']}s")
        print(f"Reload Parity   : {metrics['reload_parity'].get('status')}")
    parity_ok = metrics["reload_parity"].get("status") in {"PASS", "SKIPPED"}
    return 0 if (metrics["learned"] and parity_ok) else 1


def _cmd_verify_checkpoint(args: argparse.Namespace) -> int:
    root = get_project_root()
    cfg = load_json_config(root / "configs" / "training_smoke.json")
    model_cfg = cfg["model"]
    ckpt_cfg = cfg["checkpoint"]
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else (root / ckpt_cfg["output_dir"])

    model = SmokeMLP(
        input_dim=int(model_cfg["input_dim"]),
        hidden_dims=[int(w) for w in model_cfg["hidden_dims"]],
        num_classes=int(model_cfg["num_classes"]),
        activation=str(model_cfg["activation"]),
    )
    res = verify_and_load_weights_checkpoint(
        model=model,
        checkpoint_dir=ckpt_dir,
        expected_model_config=model.model_config,
        max_file_size_bytes=int(ckpt_cfg["max_file_size_bytes"]),
    )
    if args.json:
        _print_json(res)
    else:
        print("=== INDIAN AI LAB — Checkpoint Verification ===")
        print(f"Status          : {res['status']}")
        print(f"Type            : {res['checkpoint_type']} (weights-only)")
        print(f"Weights         : {res['weights_path']}")
        print(f"SHA-256         : {res['sha256']}")
        print(f"Size (bytes)    : {res['file_size_bytes']}")
    return 0


def _read_optional_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return load_json_config(path)


def _git_status_summary(root: Path) -> dict[str, Any]:
    try:
        branch = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--short"],
            capture_output=True,
            text=True,
            check=False,
        )
        return {
            "initialized": branch.returncode == 0,
            "branch": branch.stdout.strip() if branch.returncode == 0 else "unavailable",
            "commit": commit.stdout.strip() if commit.returncode == 0 else "uncommitted",
            "dirty_entries": [ln for ln in status.stdout.splitlines() if ln.strip()],
        }
    except Exception as exc:
        return {"initialized": False, "error": str(exc)}


def _cmd_phase00_report(args: argparse.Namespace) -> int:
    root = get_project_root()
    report_dir = root / "reports" / "phase00"

    hw = build_hardware_report(root)
    atomic_write_json(report_dir / "hardware_report.json", hw)
    cpu_smoke = run_cpu_smoke_check()
    cuda_smoke = run_cuda_smoke_check()

    bench = _read_optional_json(report_dir / "benchmark_results.json")
    train = _read_optional_json(report_dir / "training_metrics.json")
    audit = _read_optional_json(report_dir / "environment_audit.json")
    dep_val = _read_optional_json(report_dir / "dependency_validation.json")
    git_info = _git_status_summary(root)

    cuda_passed = cuda_smoke.get("status") == "PASS"
    overall_label = (
        "PHASE 00 FULL PASS (CPU + CUDA VERIFIED)"
        if cuda_passed and cpu_smoke.get("status") == "PASS" and (train or {}).get("learned")
        else "PHASE 00 CPU FOUNDATION PASS — CUDA VERIFICATION PENDING"
    )

    summary = {
        "schema_version": "1.0.0",
        "overall_status": overall_label,
        "hardware_assessment": hw["assessment"],
        "cpu_smoke": cpu_smoke,
        "cuda_smoke": cuda_smoke,
        "benchmark_present": bench is not None,
        "training_summary": (
            {
                "device_used": train.get("device_used"),
                "learned": train.get("learned"),
                "baseline_val": train.get("baseline_val"),
                "final_val": train.get("final_val"),
                "final_test": train.get("final_test"),
                "runtime_seconds": train.get("runtime_seconds"),
            }
            if train
            else None
        ),
        "dependency_validation": dep_val,
        "environment_audit_present": audit is not None,
        "git": git_info,
    }
    atomic_write_json(report_dir / "phase00_summary.json", summary)

    if args.json:
        _print_json(summary)
    else:
        print("=== INDIAN AI LAB — Phase 00 Summary ===")
        print(f"Overall Status  : {overall_label}")
        print(f"CPU Smoke       : {cpu_smoke['status']}")
        print(f"CUDA Smoke      : {cuda_smoke['status']}")
        print(f"Summary Saved   : {report_dir / 'phase00_summary.json'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="indian-ai-lab",
        description="INDIAN AI LAB — Phase 00 Workstation & Training Smoke CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", help="Check venv, hardware readiness, and CPU/CUDA smoke tests.")
    p_doc.add_argument("--json", action="store_true", help="Print JSON output.")
    p_doc.set_defaults(func=_cmd_doctor)

    p_hw = sub.add_parser("hardware", help="Inspect OS, Python, CPU, RAM, disk, and GPU hardware.")
    p_hw.add_argument("--json", action="store_true", help="Print JSON output.")
    p_hw.add_argument("--save", action="store_true", help="Save reports/phase00/hardware_report.json.")
    p_hw.set_defaults(func=_cmd_hardware)

    p_bench = sub.add_parser("benchmark", help="Run bounded CPU/GPU micro-benchmarks.")
    p_bench.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p_bench.add_argument("--no-chart", action="store_true")
    p_bench.add_argument("--no-save", action="store_true")
    p_bench.add_argument("--json", action="store_true")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_train = sub.add_parser("train-smoke", help="Run deterministic scratch MLP training smoke test.")
    p_train.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p_train.add_argument("--max-epochs", type=int, default=None)
    p_train.add_argument("--seed", type=int, default=None)
    p_train.add_argument("--no-save", action="store_true")
    p_train.add_argument("--json", action="store_true")
    p_train.set_defaults(func=_cmd_train_smoke)

    p_ckpt = sub.add_parser("verify-checkpoint", help="Verify saved SafeTensors weights checkpoint.")
    p_ckpt.add_argument("--checkpoint-dir", type=str, default=None)
    p_ckpt.add_argument("--json", action="store_true")
    p_ckpt.set_defaults(func=_cmd_verify_checkpoint)

    p_rep = sub.add_parser("phase00-report", help="Generate phase00_summary.json from measured results.")
    p_rep.add_argument("--json", action="store_true")
    p_rep.set_defaults(func=_cmd_phase00_report)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except KeyboardInterrupt:
        print("\nInterrupted by user (Ctrl+C).", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
