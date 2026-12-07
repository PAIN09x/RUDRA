"""Immutable generation-based resumable training checkpoints (Phase 01).

Fixes Phase 00's dual-file replacement race by staging all artifacts
(model.safetensors, optimizer.safetensors, state.json, manifest.json) inside
a unique staging directory, verifying checksums/schemas/finiteness, publishing
the immutable step_XXXXXX generation directory, and finally atomically updating
latest.json.

Note on Windows NTFS: os.replace() provides atomic filename swap within a
single volume, not a universal hardware power-loss durability guarantee.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from safetensors import SafetensorError
from safetensors.torch import load_file, save_file

from indian_ai_lab.storage.manifest import compute_sha256
from indian_ai_lab.storage.state_serialization import (
    capture_rng_state,
    extract_optimizer_state,
    extract_scheduler_state,
    restore_optimizer_state,
    restore_rng_state,
    restore_scheduler_state,
)
from indian_ai_lab.utils.validation import (
    atomic_write_json,
    load_json_config,
    validate_finite_tensors,
)

GENERATION_SCHEMA_VERSION = "1.0.0"
GENERATION_NAME = re.compile(r"step_(\d{6,})(?:_recovery_[0-9a-f]{12})?\Z")


def _fsync_file(path: Path) -> None:
    with path.open("r+b") as handle:
        os.fsync(handle.fileno())


def _safe_generation_dir(run_ckpt_dir: Path, step: int) -> Path:
    return run_ckpt_dir / f"step_{int(step):06d}"


def _validate_relative_path(base_dir: Path, child: Path) -> Path:
    resolved_base = base_dir.resolve()
    resolved_child = child.resolve()
    try:
        resolved_child.relative_to(resolved_base)
    except ValueError as exc:
        raise PermissionError(f"Untrusted path outside checkpoint root: {resolved_child}") from exc
    return resolved_child


def save_training_generation(
    run_ckpt_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    device: torch.device,
    step: int,
    epoch: int,
    micro_batch_count: int,
    samples_processed: int,
    batch_cursor: dict[str, Any],
    dataset_fingerprint: str,
    model_config: dict[str, Any],
    training_config: dict[str, Any],
    precision_mode: str,
    max_total_bytes: int = 52_428_800,
    simulate_crash_before_publish: bool = False,
    simulate_crash_before_latest: bool = False,
    oom_recoveries: int = 0,
    recover_corrupt: bool = False,
) -> dict[str, Any]:
    """Save a complete immutable checkpoint generation and atomically advance latest.json."""
    run_ckpt_dir.mkdir(parents=True, exist_ok=True)
    target_dir = _safe_generation_dir(run_ckpt_dir, step)
    if target_dir.exists():
        if not recover_corrupt:
            raise FileExistsError(f"Checkpoint generation already exists (immutable): {target_dir}")
        try:
            verify_generation_directory(target_dir, max_total_bytes=max_total_bytes)
        except (ValueError, OSError, KeyError, TypeError, SafetensorError):
            target_dir = run_ckpt_dir / f"{target_dir.name}_recovery_{uuid.uuid4().hex[:12]}"
        else:
            raise FileExistsError(f"Checkpoint generation already exists (immutable): {target_dir}")

    staging_dir = run_ckpt_dir / f".staging_step_{int(step):06d}_{uuid.uuid4().hex[:8]}"
    staging_dir.mkdir(parents=True, exist_ok=False)

    try:
        model_state = {k: v.detach().cpu().contiguous() for k, v in model.state_dict().items()}
        validate_finite_tensors(model_state)
        opt_tensors, opt_meta = extract_optimizer_state(model, optimizer)
        sched_meta = extract_scheduler_state(scheduler)
        rng_state = capture_rng_state(device)

        model_path = staging_dir / "model.safetensors"
        opt_path = staging_dir / "optimizer.safetensors"
        state_path = staging_dir / "state.json"
        manifest_path = staging_dir / "manifest.json"

        save_file(model_state, str(model_path))
        save_file(opt_tensors, str(opt_path))
        _fsync_file(model_path)
        _fsync_file(opt_path)

        state_payload: dict[str, Any] = {
            "schema_version": GENERATION_SCHEMA_VERSION,
            "checkpoint_type": "full_training_generation",
            "step": int(step),
            "epoch": int(epoch),
            "micro_batch_count": int(micro_batch_count),
            "samples_processed": int(samples_processed),
            "oom_recoveries": int(oom_recoveries),
            "batch_cursor": batch_cursor,
            "dataset_fingerprint": str(dataset_fingerprint),
            "precision_mode": str(precision_mode),
            "grad_scaler_state": None,
            "model_config": model_config,
            "training_config": training_config,
            "model_tensors": {
                k: {"shape": list(v.shape), "dtype": str(v.dtype).replace("torch.", "")}
                for k, v in model_state.items()
            },
            "optimizer": opt_meta,
            "scheduler": sched_meta,
            "rng_states": rng_state,
            "environment": {
                "python_version": platform.python_version(),
                "torch_version": str(torch.__version__),
                "cuda_runtime": str(torch.version.cuda) if torch.version.cuda else "none",
                "device_type": device.type,
            },
        }
        atomic_write_json(state_path, state_payload)

        files_meta = {
            "model.safetensors": {
                "size_bytes": int(model_path.stat().st_size),
                "sha256": compute_sha256(model_path),
            },
            "optimizer.safetensors": {
                "size_bytes": int(opt_path.stat().st_size),
                "sha256": compute_sha256(opt_path),
            },
            "state.json": {
                "size_bytes": int(state_path.stat().st_size),
                "sha256": compute_sha256(state_path),
            },
        }
        total_bytes = sum(item["size_bytes"] for item in files_meta.values())
        if total_bytes > max_total_bytes:
            raise ValueError(
                f"Checkpoint generation size {total_bytes} bytes exceeds limit {max_total_bytes} bytes."
            )

        manifest_payload: dict[str, Any] = {
            "schema_version": GENERATION_SCHEMA_VERSION,
            "checkpoint_type": "full_training_generation",
            "resumable_training_state": True,
            "generation_name": target_dir.name,
            "step": int(step),
            "epoch": int(epoch),
            "created_utc": datetime.now(UTC).isoformat(),
            "total_size_bytes": int(total_bytes),
            "files": files_meta,
        }
        atomic_write_json(manifest_path, manifest_payload)

        # Verify staging integrity completely before publishing generation.
        verify_generation_directory(
            gen_dir=staging_dir,
            expected_model_config=model_config,
            expected_dataset_fingerprint=dataset_fingerprint,
            max_total_bytes=max_total_bytes,
        )

        if simulate_crash_before_publish:
            raise RuntimeError("Simulated crash before checkpoint generation publication.")

        os.replace(staging_dir, target_dir)

        if simulate_crash_before_latest:
            raise RuntimeError("Simulated crash before latest.json pointer update.")

        latest_payload = {
            "schema_version": GENERATION_SCHEMA_VERSION,
            "latest_generation": target_dir.name,
            "step": int(step),
            "epoch": int(epoch),
            "updated_utc": datetime.now(UTC).isoformat(),
        }
        atomic_write_json(run_ckpt_dir / "latest.json", latest_payload)

        return {
            "generation": target_dir.name,
            "generation_dir": str(target_dir),
            "step": int(step),
            "epoch": int(epoch),
            "total_size_bytes": int(total_bytes),
            "manifest": manifest_payload,
        }
    except BaseException:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def verify_generation_directory(
    gen_dir: Path,
    expected_model_config: dict[str, Any] | None = None,
    expected_dataset_fingerprint: str | None = None,
    max_total_bytes: int = 52_428_800,
) -> dict[str, Any]:
    """Strictly verify all files, hashes, schemas, configs, and finiteness of a generation."""
    manifest_path = gen_dir / "manifest.json"
    state_path = gen_dir / "state.json"
    model_path = gen_dir / "model.safetensors"
    opt_path = gen_dir / "optimizer.safetensors"

    for req in (manifest_path, state_path, model_path, opt_path):
        if req.is_symlink() or not req.is_file():
            raise FileNotFoundError(f"Missing required checkpoint file: {req}")

    if manifest_path.stat().st_size > 128 * 1024:
        raise ValueError("Checkpoint manifest exceeds size limit")
    manifest = load_json_config(manifest_path)
    if manifest.get("checkpoint_type") != "full_training_generation":
        raise ValueError(f"Invalid checkpoint_type: {manifest.get('checkpoint_type')!r}")

    files_meta = manifest.get("files", {})
    total_size = 0
    for fname in ("model.safetensors", "optimizer.safetensors", "state.json"):
        fpath = gen_dir / fname
        meta = files_meta.get(fname)
        if not isinstance(meta, dict):
            raise ValueError(f"Manifest missing file entry for {fname}")
        actual_size = int(fpath.stat().st_size)
        if actual_size != int(meta.get("size_bytes", -1)):
            raise ValueError(f"File size mismatch for {fname}")
        total_size += actual_size
        if total_size > max_total_bytes:
            raise ValueError(f"Generation total size {total_size} exceeds limit {max_total_bytes}")
        actual_sha = compute_sha256(fpath)
        if actual_sha != meta.get("sha256"):
            raise ValueError(f"SHA-256 checksum mismatch for {fname}")

    if total_size <= 0 or total_size > max_total_bytes:
        raise ValueError(f"Generation total size {total_size} exceeds limit {max_total_bytes}")

    state = load_json_config(state_path)
    if {manifest.get("schema_version"), state.get("schema_version")} != {GENERATION_SCHEMA_VERSION}:
        raise ValueError("Unsupported checkpoint schema version")
    if manifest.get("step") != state.get("step") or manifest.get("epoch") != state.get("epoch"):
        raise ValueError("Checkpoint manifest step or epoch does not match state")
    if GENERATION_NAME.fullmatch(gen_dir.name) and manifest.get("generation_name") != gen_dir.name:
        raise ValueError("Checkpoint directory name does not match manifest")
    if expected_model_config is not None and state.get("model_config") != expected_model_config:
        raise ValueError("Incompatible model_config in checkpoint state.json")
    model_config = state.get("model_config")
    if isinstance(model_config, dict) and "tokenizer" in model_config:
        from indian_ai_lab.data.token_batches import checkpoint_tokenizer_identity

        checkpoint_tokenizer_identity(model_config)
    if (
        expected_dataset_fingerprint is not None
        and state.get("dataset_fingerprint") != expected_dataset_fingerprint
    ):
        raise ValueError("Dataset fingerprint mismatch in checkpoint state.json")

    model_tensors = load_file(str(model_path), device="cpu")
    opt_tensors = load_file(str(opt_path), device="cpu")
    validate_finite_tensors(model_tensors)
    validate_finite_tensors(opt_tensors)

    model_specs = state.get("model_tensors", {})
    if set(model_tensors.keys()) != set(model_specs.keys()):
        raise ValueError("Model tensor key mismatch against state.json model_tensors")
    for name, tensor in model_tensors.items():
        spec = model_specs[name]
        if list(tensor.shape) != list(spec["shape"]):
            raise ValueError(f"Wrong model tensor shape for '{name}'")
        if str(tensor.dtype).replace("torch.", "") != spec["dtype"]:
            raise ValueError(f"Wrong model tensor dtype for '{name}'")

    return {
        "status": "PASS",
        "generation": gen_dir.name,
        "step": int(state["step"]),
        "epoch": int(state["epoch"]),
        "total_size_bytes": total_size,
        "manifest": manifest,
        "state": state,
    }


def list_checkpoint_generations(run_ckpt_dir: Path) -> list[Path]:
    """Return committed step_XXXXXX generation directories sorted newest-first."""
    if not run_ckpt_dir.is_dir():
        return []
    gens = []
    for path in run_ckpt_dir.iterdir():
        match = GENERATION_NAME.fullmatch(path.name)
        if match and not path.is_symlink() and path.is_dir():
            gens.append((int(match[1]), path.name, path))
    return [path for _, _, path in sorted(gens, reverse=True)]


def resolve_latest_verified_generation(
    run_ckpt_dir: Path,
    expected_model_config: dict[str, Any] | None = None,
    expected_dataset_fingerprint: str | None = None,
    max_total_bytes: int = 52_428_800,
) -> tuple[Path, dict[str, Any], str | None]:
    """Resolve latest valid checkpoint generation, falling back to prior verified generations if latest.json is broken."""
    fallback_note: str | None = None
    latest_path = run_ckpt_dir / "latest.json"

    candidates = list_checkpoint_generations(run_ckpt_dir)
    pointer_name: str | None = None
    if latest_path.is_file():
        try:
            latest = load_json_config(latest_path)
            gen_name = str(latest["latest_generation"])
            if not GENERATION_NAME.fullmatch(gen_name) or (run_ckpt_dir / gen_name).is_symlink():
                raise ValueError("Invalid checkpoint generation name")
            _validate_relative_path(run_ckpt_dir, run_ckpt_dir / gen_name)
            pointer_name = gen_name
            candidates.sort(key=lambda p: (int(p.name.split("_")[1]), p.name == pointer_name), reverse=True)
        except (ValueError, KeyError, json.JSONDecodeError, PermissionError) as exc:
            fallback_note = f"latest.json invalid ({exc}); falling back to latest verified generation."
    else:
        fallback_note = "latest.json missing; scanning verified generations."

    errors: list[str] = []
    for idx, cand in enumerate(candidates):
        try:
            info = verify_generation_directory(
                gen_dir=cand,
                expected_model_config=expected_model_config,
                expected_dataset_fingerprint=expected_dataset_fingerprint,
                max_total_bytes=max_total_bytes,
            )
            if fallback_note is None and (idx > 0 or cand.name != pointer_name):
                fallback_note = f"Recovered verified generation {cand.name}; latest pointer did not select it."
            return cand, info, fallback_note
        except Exception as exc:
            errors.append(f"{cand.name}: {exc}")

    raise RuntimeError(
        "No valid checkpoint generation found" + (f" ({'; '.join(errors)})" if errors else ".")
    )


def restore_training_generation(
    gen_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    device: torch.device,
    expected_model_config: dict[str, Any],
    expected_dataset_fingerprint: str,
    max_total_bytes: int = 52_428_800,
    *,
    expected_training_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Strictly verify and restore model, optimizer, scheduler, cursor, and RNG state.

    RNG state is restored last so object construction does not perturb RNG draws.
    """
    verified = verify_generation_directory(
        gen_dir=gen_dir,
        expected_model_config=expected_model_config,
        expected_dataset_fingerprint=expected_dataset_fingerprint,
        max_total_bytes=max_total_bytes,
    )
    state = verified["state"]
    if expected_training_config is not None and state["training_config"] != expected_training_config:
        raise ValueError("Training configuration differs from the committed generation")
    if expected_training_config is not None and state["environment"]["device_type"] != device.type:
        raise ValueError("Deterministic continuation requires the original device type")

    model_tensors = load_file(str(gen_dir / "model.safetensors"), device="cpu")
    expected_tensors = model.state_dict()
    if set(model_tensors) != set(expected_tensors):
        raise ValueError("Model state_dict keys mismatch.")
    for name, tensor in model_tensors.items():
        expected = expected_tensors[name]
        if tensor.shape != expected.shape or tensor.dtype != expected.dtype:
            raise ValueError(f"Checkpoint tensor '{name}' does not match the model's shape or dtype")
    model.load_state_dict(model_tensors, strict=True)

    opt_tensors = load_file(str(gen_dir / "optimizer.safetensors"), device="cpu")
    restore_optimizer_state(model, optimizer, opt_tensors, state["optimizer"])
    restore_scheduler_state(scheduler, state["scheduler"])
    restore_rng_state(state["rng_states"], device=device)

    return state
