"""Unified CLI for RUDRA by TEAM HIND (preserving Phase 00 indian-ai-lab compatibility)."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from indian_ai_lab.utils.validation import atomic_write_json, get_project_root, load_json_config


def _print_json(payload: dict[str, Any] | list[Any]) -> None:
    print(json.dumps(payload, indent=2))


def _cmd_doctor(args: argparse.Namespace) -> int:
    from indian_ai_lab.hardware.compatibility import (
        build_hardware_report,
        run_cpu_smoke_check,
        run_cuda_smoke_check,
    )

    root = get_project_root()
    hw = build_hardware_report(root)
    cpu_smoke = run_cpu_smoke_check()
    cuda_smoke = run_cuda_smoke_check()

    result = {
        "team": "TEAM HIND",
        "platform": "RUDRA",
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
        print("=== TEAM HIND — RUDRA Doctor ===")
        print(f"Project Root   : {root}")
        print(f"Python         : {platform.python_version()} (in_venv={result['in_venv']})")
        print(f"Capability     : {hw['assessment']['primary_capability']}")
        print(f"Selected Device: {hw['assessment']['selected_device']}")
        print(f"Warnings       : {', '.join(hw['assessment']['warning_flags']) or 'None'}")
        print(f"CPU Smoke Test : {cpu_smoke['status']}")
        print(f"CUDA Smoke Test: {cuda_smoke['status']}")
    return 0 if cpu_smoke["status"] == "PASS" else 1


def _cmd_hardware(args: argparse.Namespace) -> int:
    from indian_ai_lab.hardware.compatibility import build_hardware_report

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
        print("=== TEAM HIND — RUDRA Hardware Report ===")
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
    from indian_ai_lab.hardware.benchmark import run_benchmarks

    results = run_benchmarks(
        device_mode=args.device,
        save_outputs=not args.no_save,
        generate_chart=not args.no_chart,
    )
    if args.json:
        _print_json(results)
    else:
        print("=== TEAM HIND — RUDRA Bounded Hardware Benchmarks ===")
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
    from indian_ai_lab.training.smoke_train import run_smoke_training

    metrics = run_smoke_training(
        device_mode=args.device,
        max_epochs_override=args.max_epochs,
        seed_override=args.seed,
        save_outputs=not args.no_save,
    )
    if args.json:
        _print_json(metrics)
    else:
        print("=== TEAM HIND — Phase 00 Legacy Scratch MLP Smoke Training ===")
        print(f"Device Used     : {metrics['device_used']} (FP32, seed={metrics['seed']})")
        print(f"Baseline Val    : loss={metrics['baseline_val']['loss']} acc={metrics['baseline_val']['accuracy']}")
        print(f"Final Val       : loss={metrics['final_val']['loss']} acc={metrics['final_val']['accuracy']}")
        print(f"Final Test      : loss={metrics['final_test']['loss']} acc={metrics['final_test']['accuracy']}")
        print(f"Learned         : {metrics['learned']} in {metrics['runtime_seconds']}s")
        print(f"Reload Parity   : {metrics['reload_parity'].get('status')}")
    parity_ok = metrics["reload_parity"].get("status") in {"PASS", "SKIPPED"}
    return 0 if (metrics["learned"] and parity_ok) else 1


def _cmd_train(args: argparse.Namespace) -> int:
    from indian_ai_lab.monitoring.metrics_writer import MetricsWriterCallback
    from indian_ai_lab.monitoring.terminal import TerminalMonitorCallback
    from indian_ai_lab.training.config import Phase01Config
    from indian_ai_lab.training.engine import RudraTrainingEngine

    root = get_project_root()
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path
    raw = load_json_config(cfg_path)
    if args.device is not None:
        raw["training"]["device"] = args.device
    if args.max_steps is not None:
        raw["training"]["max_steps"] = int(args.max_steps)
    cfg = Phase01Config.from_dict(raw)

    callbacks = [
        MetricsWriterCallback(),
        TerminalMonitorCallback(print_every_steps=args.log_every, quiet=args.json),
    ]
    engine = RudraTrainingEngine(config=cfg, project_root=root, callbacks=callbacks)
    summary = engine.run(run_id=args.run_id)
    summary_clean = {k: v for k, v in summary.items() if k != "model_state_snapshot"}
    if args.json:
        _print_json(summary_clean)
    return 0 if summary["status"] == "COMPLETED" else 130 if summary["status"] == "INTERRUPTED" else 1


def _cmd_resume(args: argparse.Namespace) -> int:
    from indian_ai_lab.monitoring.metrics_writer import MetricsWriterCallback
    from indian_ai_lab.monitoring.terminal import TerminalMonitorCallback
    from indian_ai_lab.storage.run_registry import load_run_details
    from indian_ai_lab.training.config import Phase01Config
    from indian_ai_lab.training.engine import RudraTrainingEngine

    root = get_project_root()
    details = load_run_details(args.run_id, root)
    raw = dict(details["config"])
    if args.device is not None:
        raw["training"]["device"] = args.device
    cfg = Phase01Config.from_dict(raw)

    callbacks = [
        MetricsWriterCallback(),
        TerminalMonitorCallback(print_every_steps=args.log_every, quiet=args.json),
    ]
    engine = RudraTrainingEngine(config=cfg, project_root=root, callbacks=callbacks)
    summary = engine.run(resume_from_run_id=args.run_id)
    summary_clean = {k: v for k, v in summary.items() if k != "model_state_snapshot"}
    if args.json:
        _print_json(summary_clean)
    return 0 if summary["status"] == "COMPLETED" else 130 if summary["status"] == "INTERRUPTED" else 1


def _cmd_runs(args: argparse.Namespace) -> int:
    from indian_ai_lab.storage.run_registry import list_runs

    root = get_project_root()
    rows = list_runs(root)
    if args.json:
        _print_json(rows)
    else:
        print("=== TEAM HIND — RUDRA Recorded Runs ===")
        if not rows:
            print("No runs recorded yet.")
        for row in rows:
            print(
                f"- {row['run_id']} | status={row.get('status')} | device={row.get('device')} | "
                f"steps={row.get('steps_completed')} | val_loss={row.get('final_val_loss')} | "
                f"val_acc={row.get('final_val_acc')}"
            )
    return 0


def _cmd_inspect_run(args: argparse.Namespace) -> int:
    from indian_ai_lab.storage.run_registry import load_run_details

    root = get_project_root()
    details = load_run_details(args.run_id, root)
    if args.json:
        _print_json(details)
    else:
        summary = details["summary"] or {}
        print(f"=== RUDRA Run Inspection: {args.run_id} ===")
        print(f"Run Dir         : {details['run_dir']}")
        print(f"Status          : {summary.get('status')}")
        print(f"Device          : {summary.get('device_used')} ({summary.get('precision')})")
        print(f"Steps / Samples : {summary.get('steps_completed')} / {summary.get('samples_processed')}")
        print(f"Final Val       : {summary.get('final_val')}")
        print(f"Final Test      : {summary.get('final_test')}")
        print(f"Generations     : {', '.join(details['checkpoint_generations']) or 'None'}")
    return 0


def _cmd_compare_runs(args: argparse.Namespace) -> int:
    from indian_ai_lab.storage.run_registry import compare_runs

    root = get_project_root()
    comp = compare_runs(args.run_a, args.run_b, root)
    if args.json:
        _print_json(comp)
    else:
        print("=== TEAM HIND — RUDRA Run Comparison ===")
        for label in ("run_a", "run_b"):
            r = comp[label]
            print(
                f"{r['run_id']}: status={r['status']} device={r['device']} "
                f"steps={r['steps_completed']} runtime={r['runtime_seconds']}s "
                f"val={r['final_val']} test={r['final_test']}"
            )
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    from indian_ai_lab.monitoring.report_generator import generate_run_report

    root = get_project_root()
    out_path = Path(args.output) if args.output else None
    res = generate_run_report(run_id=args.run_id, output_html=out_path, project_root=root)
    if args.json:
        _print_json(res)
    else:
        print("=== TEAM HIND — RUDRA Offline Report Generated ===")
        print(f"HTML Report     : {res['html_report']}")
        print(f"Charts          : {len(res['charts'])} PNG files")
    return 0


def _cmd_verify_checkpoint(args: argparse.Namespace) -> int:
    from indian_ai_lab.storage.checkpoint import verify_and_load_weights_checkpoint
    from indian_ai_lab.storage.run_registry import get_checkpoints_root, load_run_details
    from indian_ai_lab.storage.training_checkpoint import resolve_latest_verified_generation
    from indian_ai_lab.training.config import Phase01Config
    from indian_ai_lab.training.smoke_model import SmokeMLP

    root = get_project_root()
    if args.run_id:
        run_ckpt_dir = get_checkpoints_root(root) / args.run_id
        details = load_run_details(args.run_id, root)
        cfg = Phase01Config.from_dict(details["config"])
        gen_dir, info, fallback_note = resolve_latest_verified_generation(
            run_ckpt_dir=run_ckpt_dir,
            expected_model_config=cfg.model.to_dict(),
            max_total_bytes=cfg.resources.max_checkpoint_bytes,
        )
        res = {
            "status": info["status"],
            "run_id": args.run_id,
            "generation": gen_dir.name,
            "step": info["step"],
            "epoch": info["epoch"],
            "total_size_bytes": info["total_size_bytes"],
            "fallback_note": fallback_note,
        }
        if args.json:
            _print_json(res)
        else:
            print("=== TEAM HIND — RUDRA Checkpoint Verification ===")
            print(f"Status          : {res['status']}")
            print(f"Run ID          : {res['run_id']}")
            print(f"Generation      : {res['generation']} (step {res['step']}, epoch {res['epoch']})")
            print(f"Total Bytes     : {res['total_size_bytes']}")
            if fallback_note:
                print(f"Recovery Note   : {fallback_note}")
        return 0

    cfg_legacy = load_json_config(root / "configs" / "training_smoke.json")
    model_cfg = cfg_legacy["model"]
    ckpt_cfg = cfg_legacy["checkpoint"]
    ckpt_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else (root / ckpt_cfg["output_dir"])

    model = SmokeMLP(
        input_dim=int(model_cfg["input_dim"]),
        hidden_dims=[int(w) for w in model_cfg["hidden_dims"]],
        num_classes=int(model_cfg["num_classes"]),
        activation=str(model_cfg["activation"]),
    )
    res_legacy = verify_and_load_weights_checkpoint(
        model=model,
        checkpoint_dir=ckpt_dir,
        expected_model_config=model.model_config,
        max_file_size_bytes=int(ckpt_cfg["max_file_size_bytes"]),
    )
    if args.json:
        _print_json(res_legacy)
    else:
        print("=== TEAM HIND — Phase 00 Legacy Checkpoint Verification ===")
        print(f"Status          : {res_legacy['status']}")
        print(f"Type            : {res_legacy['checkpoint_type']} (weights-only)")
        print(f"Weights         : {res_legacy['weights_path']}")
        print(f"SHA-256         : {res_legacy['sha256']}")
        print(f"Size (bytes)    : {res_legacy['file_size_bytes']}")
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
    from indian_ai_lab.hardware.compatibility import (
        build_hardware_report,
        run_cpu_smoke_check,
        run_cuda_smoke_check,
    )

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
        print("=== TEAM HIND — Phase 00 Summary ===")
        print(f"Overall Status  : {overall_label}")
        print(f"CPU Smoke       : {cpu_smoke['status']}")
        print(f"CUDA Smoke      : {cuda_smoke['status']}")
        print(f"Summary Saved   : {report_dir / 'phase00_summary.json'}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rudra",
        description="RUDRA by TEAM HIND — Local AI Training Engine CLI (Phase 01)",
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

    p_train_smoke = sub.add_parser("train-smoke", help="Run legacy Phase 00 scratch MLP smoke test.")
    p_train_smoke.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p_train_smoke.add_argument("--max-epochs", type=int, default=None)
    p_train_smoke.add_argument("--seed", type=int, default=None)
    p_train_smoke.add_argument("--no-save", action="store_true")
    p_train_smoke.add_argument("--json", action="store_true")
    p_train_smoke.set_defaults(func=_cmd_train_smoke)

    p_train = sub.add_parser("train", help="Run Phase 01 RUDRA modular training engine.")
    p_train.add_argument("--config", type=str, default="configs/training_phase01.json")
    p_train.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    p_train.add_argument("--run-id", type=str, default=None)
    p_train.add_argument("--max-steps", type=int, default=None)
    p_train.add_argument("--log-every", type=int, default=20)
    p_train.add_argument("--json", action="store_true")
    p_train.set_defaults(func=_cmd_train)

    p_res = sub.add_parser("resume", help="Resume an eligible RUDRA Phase 01 run from latest checkpoint.")
    p_res.add_argument("--run-id", type=str, required=True)
    p_res.add_argument("--device", choices=["auto", "cpu", "cuda"], default=None)
    p_res.add_argument("--log-every", type=int, default=20)
    p_res.add_argument("--json", action="store_true")
    p_res.set_defaults(func=_cmd_resume)

    p_runs = sub.add_parser("runs", help="List recorded RUDRA training runs.")
    p_runs.add_argument("--json", action="store_true")
    p_runs.set_defaults(func=_cmd_runs)

    p_insp = sub.add_parser("inspect-run", help="Inspect configuration, metrics, and checkpoints of a run.")
    p_insp.add_argument("--run-id", type=str, required=True)
    p_insp.add_argument("--json", action="store_true")
    p_insp.set_defaults(func=_cmd_inspect_run)

    p_cmp = sub.add_parser("compare-runs", help="Compare two recorded RUDRA training runs.")
    p_cmp.add_argument("run_a", type=str)
    p_cmp.add_argument("run_b", type=str)
    p_cmp.add_argument("--json", action="store_true")
    p_cmp.set_defaults(func=_cmd_compare_runs)

    p_rep = sub.add_parser("report", help="Generate offline HTML and PNG report for a run.")
    p_rep.add_argument("--run-id", type=str, required=True)
    p_rep.add_argument("--output", type=str, default=None)
    p_rep.add_argument("--json", action="store_true")
    p_rep.set_defaults(func=_cmd_report)

    p_ckpt = sub.add_parser("verify-checkpoint", help="Verify Phase 01 run generation or legacy Phase 00 checkpoint.")
    p_ckpt.add_argument("--run-id", type=str, default=None)
    p_ckpt.add_argument("--checkpoint-dir", type=str, default=None)
    p_ckpt.add_argument("--json", action="store_true")
    p_ckpt.set_defaults(func=_cmd_verify_checkpoint)

    p_p00 = sub.add_parser("phase00-report", help="Generate legacy Phase 00 summary JSON.")
    p_p00.add_argument("--json", action="store_true")
    p_p00.set_defaults(func=_cmd_phase00_report)

    from indian_ai_lab.data_factory.cli import add_dataset_parser
    from indian_ai_lab.phase03_cli import add_phase03_parsers
    from indian_ai_lab.phase04_cli import add_model_parser

    add_dataset_parser(sub)
    add_phase03_parsers(sub)
    add_model_parser(sub)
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
