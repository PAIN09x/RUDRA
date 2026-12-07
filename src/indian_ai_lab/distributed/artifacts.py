"""Strict JSON and immutable, independently verified local checkpoint replicas."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from indian_ai_lab.data_factory.config import canonical, identifier, is_hash, safe_path, sha256
from indian_ai_lab.distributed.training import SCHEMA, RunConfig, integer, validate_state

MAX_MESSAGE = 32 * 1024


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return fields


def decode(raw: bytes) -> dict[str, Any]:
    if not 0 < len(raw) <= MAX_MESSAGE:
        raise ValueError("Oversized or empty JSON message")
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=_unique)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    canonical(value)
    return value


def read(path: Path) -> bytes:
    with path.open("rb") as stream:
        data = stream.read(MAX_MESSAGE + 1)
    if not 0 < len(data) <= MAX_MESSAGE:
        raise ValueError("Invalid artifact size")
    return data


def publish(path: Path, data: bytes) -> None:
    """Flush the complete file before linking it at its immutable name."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent, prefix=".shared-") as stage:
        temporary = Path(stage) / "content"
        with temporary.open("wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if read(path) != data:
                raise ValueError("A different artifact already occupies the immutable path") from None
    # NTFS file data is flushed above. Directory fsync is available on POSIX.
    if os.name == "posix":
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def generation(config: RunConfig, state: dict[str, Any], epoch: int) -> bytes:
    return canonical({
        "schema_version": SCHEMA, "identity": config.identity, "names": config.names,
        "round": state["step"], "model_version": state["step"], "committed_epoch": epoch,
        "membership_version": 1, "state": state,
    })


def verify_generation(
    raw: bytes, config: RunConfig, step: int, expected_hash: str, expected_size: int,
) -> dict[str, Any]:
    if not is_hash(expected_hash) or len(raw) != expected_size or sha256(raw) != expected_hash:
        raise ValueError("Checkpoint hash or byte count mismatch")
    package = decode(raw)
    if set(package) != {"schema_version", "identity", "names", "round", "model_version", "committed_epoch",
                        "membership_version", "state"}:
        raise ValueError("Unexpected checkpoint fields")
    integer(package["schema_version"], SCHEMA, SCHEMA)
    integer(package["membership_version"], 1, 1)
    integer(package["committed_epoch"], 1, 2**63 - 1)
    integer(package["round"], step, step)
    integer(package["model_version"], step, step)
    if package["identity"] != config.identity or package["names"] != list(config.names):
        raise ValueError("Checkpoint is incompatible with the cluster, run, model, or dataset")
    validate_state(package["state"], config, step)
    return package


def _name(step: int, checksum: str) -> str:
    if not is_hash(checksum):
        raise ValueError("Invalid content hash")
    return f"round_{step:04d}_{checksum}.json"


def _host_file(root: Path, host: str, step: int, checksum: str) -> Path:
    return safe_path(root, f"hosts/{identifier(host)}/generations/{_name(step, checksum)}")


def _replica_file(root: Path, step: int, checksum: str) -> Path:
    return safe_path(root, f"replicas/{_name(step, checksum)}")


def verified_pair(
    root: Path, host: str, config: RunConfig, step: int, checksum: str, size: int,
) -> tuple[bytes, dict[str, Any]]:
    host_file = _host_file(root, host, step, checksum)
    replica = _replica_file(root, step, checksum)
    if host_file.samefile(replica):
        raise ValueError("Checkpoint replica aliases the primary file")
    primary = read(host_file)
    verified = verify_generation(primary, config, step, checksum, size)
    if read(replica) != primary:
        raise ValueError("Checkpoint replica differs from the verified primary generation")
    return primary, verified


def publish_generation(
    root: Path, host: str, config: RunConfig, state: dict[str, Any], epoch: int,
) -> tuple[str, int]:
    raw = generation(config, state, epoch)
    checksum = sha256(raw)
    step = state["step"]
    publish(_host_file(root, host, step, checksum), raw)
    publish(_replica_file(root, step, checksum), raw)
    verified_pair(root, host, config, step, checksum, len(raw))
    return checksum, len(raw)


def copy_generation(
    root: Path, source: str, target: str, config: RunConfig, step: int, checksum: str, size: int,
) -> None:
    raw, _ = verified_pair(root, source, config, step, checksum, size)
    publish(_host_file(root, target, step, checksum), raw)
    verified_pair(root, target, config, step, checksum, size)
