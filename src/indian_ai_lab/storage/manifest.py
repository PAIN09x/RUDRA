"""Checkpoint metadata manifests and SHA-256 integrity verification."""

from __future__ import annotations

import hashlib
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def build_weight_manifest(
    weights_path: Path,
    model_config: dict[str, Any],
    tensor_specs: dict[str, dict[str, Any]],
    step: int,
    dataset_name: str,
    dataset_seed: int,
    model_version: str = "0.1.0-phase00",
) -> dict[str, Any]:
    """Create a strict metadata manifest for a Phase 00 weights-only checkpoint."""
    size_bytes = weights_path.stat().st_size
    return {
        "schema_version": "1.0.0",
        "checkpoint_type": "weights_only_smoke",
        "resumable_training_state": False,
        "resumable_note": (
            "Phase 00 saves model weights and metadata only; optimizer, scheduler, RNG, "
            "and dataset-cursor resume verification will be implemented in Phase 01."
        ),
        "weights_filename": weights_path.name,
        "sha256": compute_sha256(weights_path),
        "file_size_bytes": int(size_bytes),
        "created_utc": datetime.now(UTC).isoformat(),
        "model_version": model_version,
        "step": int(step),
        "dataset": {
            "name": dataset_name,
            "seed": int(dataset_seed),
        },
        "model_config": model_config,
        "tensors": tensor_specs,
        "environment": {
            "python_version": platform.python_version(),
            "torch_version": str(torch.__version__),
            "cuda_runtime": str(torch.version.cuda) if torch.version.cuda else "none",
        },
    }
