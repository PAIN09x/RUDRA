"""Detached migration manifests that pin a full immutable checkpoint generation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from indian_ai_lab.cluster import CheckpointRef, ClusterState, HostRequirements, Job, Node
from indian_ai_lab.data_factory.artifacts import load_json
from indian_ai_lab.data_factory.config import canonical, digest, is_hash, safe_path
from indian_ai_lab.storage.manifest import compute_sha256
from indian_ai_lab.storage.training_checkpoint import GENERATION_NAME, verify_generation_directory
from indian_ai_lab.utils.validation import atomic_write_json

SCHEMA = 1
ARTIFACTS = ("manifest.json", "state.json", "model.safetensors", "optimizer.safetensors")
MAX_CHECKPOINT_BYTES = 52_428_800


def _verified_checkpoint(directory: Path, expected: CheckpointRef | None = None) -> dict[str, Any]:
    if not GENERATION_NAME.fullmatch(directory.name) or directory.is_symlink() or directory.is_junction():
        raise ValueError("Expected a named, regular checkpoint generation directory")
    manifest_path = safe_path(directory, "manifest.json")
    if manifest_path.stat().st_size > 128 * 1024:
        raise ValueError("Checkpoint manifest is oversized")
    checksum = compute_sha256(manifest_path)
    if expected is not None and expected.sha256 != checksum:
        raise ValueError("Checkpoint reference SHA-256 mismatch")
    verified = verify_generation_directory(directory, max_total_bytes=MAX_CHECKPOINT_BYTES)
    # Reject duplicate JSON keys and fields that bypass the generation's legacy loader.
    manifest = load_json(manifest_path)
    state = load_json(safe_path(directory, "state.json"))
    if set(manifest["files"]) != set(ARTIFACTS) - {"manifest.json"}:
        raise ValueError("Unexpected checkpoint artifacts")
    if manifest["total_size_bytes"] != verified["total_size_bytes"] or manifest.get("resumable_training_state") is not True:
        raise ValueError("Checkpoint manifest does not describe full training state")
    if not is_hash(state.get("dataset_fingerprint")) or any(not isinstance(state.get(key), dict) for key in (
        "batch_cursor", "model_config", "training_config", "optimizer", "scheduler", "rng_states",
    )):
        raise ValueError("Checkpoint lacks portable training state")
    if state["optimizer"].get("optimizer_type") != "AdamW" or not {
        "python_random", "numpy_random", "torch_cpu_hex", "torch_cuda_hex",
    }.issubset(state["rng_states"]):
        raise ValueError("Unsupported optimizer or incomplete RNG state")
    # Canonical JSON rejects NaN and Infinity, including in metadata.
    canonical(state)
    ref = CheckpointRef(
        manifest["schema_version"], checksum, state["step"],
        verified["total_size_bytes"] + manifest_path.stat().st_size,
    )
    if expected is not None and ref != expected:
        raise ValueError("Checkpoint reference metadata mismatch")
    return {
        "reference": ref,
        "files": {
            "manifest.json": {"sha256": checksum, "size_bytes": manifest_path.stat().st_size},
            **manifest["files"],
        },
        "directory": directory.name,
        "model_config": state["model_config"],
        "dataset_fingerprint": state["dataset_fingerprint"],
        "dataset_cursor": state["batch_cursor"],
        "tokenizer": state["model_config"].get("tokenizer"),
        "training_step": state["step"],
        "required_resume_device": state["environment"]["device_type"],
    }


def checkpoint_reference(directory: Path) -> CheckpointRef:
    return _verified_checkpoint(directory)["reference"]


def _cluster(value: dict[str, Any]) -> ClusterState:
    if not isinstance(value, dict) or value.get("checkpoint") is None:
        raise ValueError("Migration requires a committed cluster snapshot")
    parsed = dict(value)
    parsed["checkpoint"] = CheckpointRef(**parsed["checkpoint"])
    parsed["requirements"] = HostRequirements(**parsed["requirements"])
    for key in ("members", "applied_update_ids", "aborted_jobs"):
        if not isinstance(parsed[key], list):
            raise ValueError("Expected cluster list field")
    nodes = []
    for node in parsed["members"]:
        if not isinstance(node.get("roles"), list):
            raise ValueError("Expected node role list")
        nodes.append(Node(**{**node, "roles": tuple(node["roles"])}))
    parsed["members"] = tuple(nodes)
    parsed["applied_update_ids"] = tuple(parsed["applied_update_ids"])
    parsed["aborted_jobs"] = tuple(Job(**job) for job in parsed["aborted_jobs"])
    return ClusterState(**parsed)


@dataclass(frozen=True)
class VerifiedMigration:
    state: ClusterState
    fingerprint: str


def _payload(state: ClusterState, directory: Path) -> dict[str, Any]:
    if state.checkpoint is None:
        raise ValueError("Migration requires a committed checkpoint")
    checkpoint = _verified_checkpoint(directory, state.checkpoint)
    checkpoint.pop("reference")
    return {
        "schema_version": SCHEMA,
        "cluster": asdict(state),
        "checkpoint": checkpoint,
        "aggregation": {
            "algorithm": "local_commit_simulation_v1",
            "state": {"round": state.committed_round, "applied_update_count": len(state.applied_update_ids)},
        },
        "pending_jobs": [],
    }


def save_migration(path: Path, directory: Path, state: ClusterState) -> str:
    """Seal verified local state after quiescence. Keep the JSON outside the generation."""
    if path.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Migration metadata must stay outside the immutable checkpoint directory")
    payload = _payload(state, directory)
    fingerprint = digest(payload)
    atomic_write_json(path, {**payload, "fingerprint": fingerprint})
    return fingerprint


def verify_migration(path: Path, directory: Path, expected_fingerprint: str | None = None) -> VerifiedMigration:
    if path.is_symlink() or path.is_junction() or path.stat().st_size > 1024**2:
        raise ValueError("Unsafe or oversized migration manifest")
    payload = load_json(path)
    fingerprint = payload.pop("fingerprint", None)
    if not is_hash(fingerprint) or digest(payload) != fingerprint or (
        expected_fingerprint is not None and fingerprint != expected_fingerprint
    ):
        raise ValueError("Migration manifest fingerprint mismatch")
    state = _cluster(payload["cluster"])
    if canonical(_payload(state, directory)) != canonical(payload):
        raise ValueError("Migration metadata or artifact hashes do not match committed state")
    return VerifiedMigration(state, fingerprint)
