"""Validation and safe I/O helpers for configurations, tensors, and paths."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch


def get_project_root() -> Path:
    """Resolve the repository root directory from package location."""
    return Path(__file__).resolve().parents[3]


def load_json_config(path: Path) -> dict[str, Any]:
    """Load and validate a JSON configuration file as a dictionary."""
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}")
    return data


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically via a temporary file in the same directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False,
    )
    tmp_path = Path(handle.name)
    try:
        with handle:
            json.dump(payload, handle, indent=2, sort_keys=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def validate_positive_int(value: Any, name: str) -> int:
    """Ensure a configuration field is a strictly positive integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def validate_finite_tensors(state_dict: dict[str, torch.Tensor]) -> None:
    """Reject tensors containing NaN or Inf values."""
    import torch

    for tensor_name, tensor in state_dict.items():
        if tensor.is_floating_point() or tensor.is_complex():
            if not torch.isfinite(tensor).all().item():
                raise ValueError(f"Non-finite values detected in tensor '{tensor_name}'")


def ensure_within_project(path: Path, project_root: Path | None = None) -> Path:
    """Verify a target path resolves inside the authorized project root."""
    root = (project_root or get_project_root()).resolve()
    resolved = path.resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise PermissionError(f"Refusing path outside project root ({root}): {resolved}") from exc
    return resolved
