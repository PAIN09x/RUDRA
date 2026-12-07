"""Immutable run directory registry and experiment comparison utilities."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from indian_ai_lab.utils.validation import atomic_write_json, get_project_root, load_json_config


def create_run_id(prefix: str = "rudra") -> str:
    """Create a collision-free UTC timestamped run identifier."""
    stamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    return f"{prefix}_{stamp}_{uuid.uuid4().hex[:6]}"


def get_runs_root(project_root: Path | None = None) -> Path:
    return (project_root or get_project_root()) / "runs"


def get_checkpoints_root(project_root: Path | None = None) -> Path:
    return (project_root or get_project_root()) / "checkpoints" / "phase01"


def initialize_run_dir(
    run_id: str,
    config_payload: dict[str, Any],
    project_root: Path | None = None,
) -> Path:
    """Create an immutable run directory with config.json (refusing overwrites)."""
    run_dir = get_runs_root(project_root) / run_id
    if run_dir.exists():
        raise FileExistsError(f"Run directory already exists: {run_dir}")
    run_dir.mkdir(parents=True, exist_ok=False)
    atomic_write_json(run_dir / "config.json", config_payload)
    return run_dir


def list_runs(project_root: Path | None = None) -> list[dict[str, Any]]:
    """List recorded runs sorted newest-first."""
    runs_root = get_runs_root(project_root)
    if not runs_root.is_dir():
        return []

    rows: list[dict[str, Any]] = []
    for entry in sorted(runs_root.iterdir(), key=lambda p: p.name, reverse=True):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        summary_path = entry / "summary.json"
        config_path = entry / "config.json"
        row: dict[str, Any] = {"run_id": entry.name, "path": str(entry)}
        if summary_path.is_file():
            summary = load_json_config(summary_path)
            row.update(
                {
                    "status": summary.get("status", "UNKNOWN"),
                    "device": summary.get("device_used", "unknown"),
                    "steps_completed": summary.get("steps_completed", 0),
                    "final_val_loss": (summary.get("final_val") or {}).get("loss"),
                    "final_val_acc": (summary.get("final_val") or {}).get("accuracy"),
                }
            )
        elif config_path.is_file():
            row["status"] = "INITIALIZED_OR_INCOMPLETE"
        rows.append(row)
    return rows


def load_run_details(run_id: str, project_root: Path | None = None) -> dict[str, Any]:
    """Load config, summary, metrics history, events, and checkpoint generations for a run."""
    run_dir = get_runs_root(project_root) / run_id
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run not found: {run_id}")

    config = load_json_config(run_dir / "config.json")
    summary = load_json_config(run_dir / "summary.json") if (run_dir / "summary.json").is_file() else None

    metrics: list[dict[str, Any]] = []
    metrics_path = run_dir / "metrics.jsonl"
    if metrics_path.is_file():
        for line in metrics_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                metrics.append(json.loads(line))

    events: list[dict[str, Any]] = []
    events_path = run_dir / "events.jsonl"
    if events_path.is_file():
        for line in events_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                events.append(json.loads(line))

    ckpt_dir = get_checkpoints_root(project_root) / run_id
    generations = (
        sorted(
            [p.name for p in ckpt_dir.iterdir() if p.is_dir() and p.name.startswith("step_")]
        )
        if ckpt_dir.is_dir()
        else []
    )
    return {
        "run_id": run_id,
        "run_dir": str(run_dir),
        "checkpoint_dir": str(ckpt_dir),
        "config": config,
        "summary": summary,
        "metrics": metrics,
        "events": events,
        "checkpoint_generations": generations,
    }


def compare_runs(
    run_a_id: str,
    run_b_id: str,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Compare two recorded runs side-by-side."""
    a = load_run_details(run_a_id, project_root)
    b = load_run_details(run_b_id, project_root)
    sa = a["summary"] or {}
    sb = b["summary"] or {}

    return {
        "run_a": {
            "run_id": run_a_id,
            "status": sa.get("status"),
            "device": sa.get("device_used"),
            "steps_completed": sa.get("steps_completed"),
            "samples_processed": sa.get("samples_processed"),
            "runtime_seconds": sa.get("runtime_seconds"),
            "samples_per_sec": sa.get("samples_per_sec"),
            "final_val": sa.get("final_val"),
            "final_test": sa.get("final_test"),
            "peak_vram_allocated_mb": sa.get("peak_vram_allocated_mb"),
        },
        "run_b": {
            "run_id": run_b_id,
            "status": sb.get("status"),
            "device": sb.get("device_used"),
            "steps_completed": sb.get("steps_completed"),
            "samples_processed": sb.get("samples_processed"),
            "runtime_seconds": sb.get("runtime_seconds"),
            "samples_per_sec": sb.get("samples_per_sec"),
            "final_val": sb.get("final_val"),
            "final_test": sb.get("final_test"),
            "peak_vram_allocated_mb": sb.get("peak_vram_allocated_mb"),
        },
    }
