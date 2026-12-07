"""SafeTensors weights-only checkpoint saving, atomic staging, and strict verification."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors.torch import load_file, save_file

from indian_ai_lab.storage.manifest import build_weight_manifest, compute_sha256
from indian_ai_lab.utils.validation import (
    atomic_write_json,
    load_json_config,
    validate_finite_tensors,
)


def _tensor_specs_from_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, dict[str, Any]]:
    specs: dict[str, dict[str, Any]] = {}
    for name, tensor in state_dict.items():
        specs[name] = {
            "shape": list(tensor.shape),
            "dtype": str(tensor.dtype).replace("torch.", ""),
        }
    return specs


def save_weights_checkpoint(
    model: nn.Module,
    checkpoint_dir: Path,
    model_config: dict[str, Any],
    step: int,
    dataset_name: str,
    dataset_seed: int,
    max_file_size_bytes: int = 10_485_760,
) -> dict[str, Any]:
    """Save model weights atomically using SafeTensors plus a SHA-256 manifest.

    Uses temporary staging files followed by os.replace() so an interrupted write
    does not corrupt or overwrite an existing valid checkpoint.
    """
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    weights_path = checkpoint_dir / "model.safetensors"
    manifest_path = checkpoint_dir / "manifest.json"
    tmp_weights_path = checkpoint_dir / "model.safetensors.tmp"

    cpu_state = {name: tensor.detach().cpu().contiguous() for name, tensor in model.state_dict().items()}
    validate_finite_tensors(cpu_state)

    try:
        save_file(cpu_state, str(tmp_weights_path))
        size_bytes = tmp_weights_path.stat().st_size
        if size_bytes > max_file_size_bytes:
            raise ValueError(
                f"Checkpoint size {size_bytes} bytes exceeds limit {max_file_size_bytes} bytes."
            )
        manifest = build_weight_manifest(
            weights_path=tmp_weights_path,
            model_config=model_config,
            tensor_specs=_tensor_specs_from_state_dict(cpu_state),
            step=step,
            dataset_name=dataset_name,
            dataset_seed=dataset_seed,
        )
        manifest["weights_filename"] = weights_path.name
        # Replace weights first, then atomically write manifest pointing to the final filename.
        os.replace(tmp_weights_path, weights_path)
        atomic_write_json(manifest_path, manifest)
    except Exception:
        if tmp_weights_path.exists():
            tmp_weights_path.unlink(missing_ok=True)
        raise

    return {
        "weights_path": str(weights_path),
        "manifest_path": str(manifest_path),
        "sha256": manifest["sha256"],
        "file_size_bytes": manifest["file_size_bytes"],
    }


def verify_and_load_weights_checkpoint(
    model: nn.Module,
    checkpoint_dir: Path,
    expected_model_config: dict[str, Any],
    max_file_size_bytes: int = 10_485_760,
) -> dict[str, Any]:
    """Strictly verify SafeTensors checkpoint integrity, metadata, shapes, dtypes, and finiteness."""
    manifest_path = checkpoint_dir / "manifest.json"
    weights_path = checkpoint_dir / "model.safetensors"

    if not manifest_path.is_file():
        raise FileNotFoundError(f"Checkpoint manifest missing: {manifest_path}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Checkpoint weights file missing: {weights_path}")

    manifest = load_json_config(manifest_path)
    if manifest.get("checkpoint_type") != "weights_only_smoke":
        raise ValueError(f"Unexpected checkpoint_type: {manifest.get('checkpoint_type')!r}")

    if manifest.get("model_config") != expected_model_config:
        raise ValueError(
            "Incompatible model configuration between checkpoint manifest and target model."
        )

    actual_size = weights_path.stat().st_size
    if actual_size <= 0 or actual_size > max_file_size_bytes:
        raise ValueError(
            f"Checkpoint size {actual_size} bytes is outside valid bounds (1..{max_file_size_bytes})."
        )
    if int(manifest.get("file_size_bytes", -1)) != actual_size:
        raise ValueError(
            f"Checkpoint size mismatch: manifest={manifest.get('file_size_bytes')}, actual={actual_size}."
        )

    actual_sha256 = compute_sha256(weights_path)
    expected_sha256 = manifest.get("sha256")
    if actual_sha256 != expected_sha256:
        raise ValueError(
            f"SHA-256 checksum mismatch: expected {expected_sha256}, actual {actual_sha256}."
        )

    loaded_tensors = load_file(str(weights_path), device="cpu")
    validate_finite_tensors(loaded_tensors)

    expected_state = model.state_dict()
    if set(loaded_tensors.keys()) != set(expected_state.keys()):
        raise ValueError(
            f"Tensor key mismatch: expected {sorted(expected_state.keys())}, "
            f"got {sorted(loaded_tensors.keys())}."
        )

    manifest_tensors = manifest.get("tensors", {})
    for name, ref_tensor in expected_state.items():
        loaded = loaded_tensors[name]
        if list(loaded.shape) != list(ref_tensor.shape):
            raise ValueError(
                f"Tensor shape mismatch for '{name}': expected {list(ref_tensor.shape)}, "
                f"got {list(loaded.shape)}."
            )
        if loaded.dtype != ref_tensor.dtype:
            raise ValueError(
                f"Tensor dtype mismatch for '{name}': expected {ref_tensor.dtype}, got {loaded.dtype}."
            )
        spec = manifest_tensors.get(name)
        if not isinstance(spec, dict) or spec.get("shape") != list(loaded.shape):
            raise ValueError(f"Manifest tensor spec mismatch for '{name}'.")

    model.load_state_dict(loaded_tensors, strict=True)
    return {
        "status": "PASS",
        "checkpoint_type": manifest["checkpoint_type"],
        "weights_path": str(weights_path),
        "manifest_path": str(manifest_path),
        "sha256": actual_sha256,
        "file_size_bytes": actual_size,
        "tensor_count": len(loaded_tensors),
        "step": manifest.get("step"),
    }
