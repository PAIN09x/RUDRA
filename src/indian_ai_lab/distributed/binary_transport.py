"""Versioned, bounded SafeTensors artifact transfer over a binary stream."""

from __future__ import annotations

import hashlib
import os
import socket
import struct
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from indian_ai_lab.data_factory.config import is_hash

VERSION = 1
HEADER = struct.Struct("!QI")
HARD_LIMIT = 64 * 1024**2


@dataclass(frozen=True)
class Limits:
    chunk_bytes: int = 64 * 1024
    artifact_bytes: int = 20 * 1024**2
    in_flight_bytes: int = 24 * 1024**2
    timeout_seconds: float = 15

    def __post_init__(self) -> None:
        sizes = (self.chunk_bytes, self.artifact_bytes, self.in_flight_bytes)
        if any(type(value) is not int for value in sizes) or not (
            1 <= self.chunk_bytes <= min(256 * 1024, self.artifact_bytes)
            <= self.artifact_bytes <= self.in_flight_bytes <= HARD_LIMIT
        ):
            raise ValueError("Invalid binary transfer byte limits")
        if type(self.timeout_seconds) not in (int, float) or not 0 < self.timeout_seconds <= 60:
            raise ValueError("Invalid binary transfer deadline")


@dataclass(frozen=True)
class Artifact:
    size_bytes: int
    sha256: str
    version: int = VERSION

    def __post_init__(self) -> None:
        if type(self.version) is not int or self.version != VERSION:
            raise ValueError("Unsupported binary transfer format")
        if type(self.size_bytes) is not int or not 0 < self.size_bytes <= HARD_LIMIT or not is_hash(self.sha256):
            raise ValueError("Invalid artifact size or digest")


class TransferBudget:
    def __init__(self, limits: Limits) -> None:
        self.limits = limits
        self._reserved = 0
        self._lock = threading.Lock()

    @contextmanager
    def reserve(self, artifact: Artifact) -> Iterator[None]:
        size = artifact.size_bytes
        with self._lock:
            if size > self.limits.artifact_bytes or self._reserved + size > self.limits.in_flight_bytes:
                raise ValueError("Binary transfer exceeds byte budget")
            self._reserved += size
        try:
            yield
        finally:
            with self._lock:
                self._reserved -= size


def _read(stream: socket.socket, length: int, deadline: float) -> bytes:
    result = bytearray(length)
    remaining = memoryview(result)
    while remaining:
        timeout = deadline - time.monotonic()
        if timeout <= 0:
            raise TimeoutError("Binary transfer deadline exceeded")
        stream.settimeout(timeout)
        count = stream.recv_into(remaining)
        if not count:
            raise ConnectionError("Binary transfer ended before its terminator")
        remaining = remaining[count:]
    return bytes(result)


def _write(stream: socket.socket, data: bytes, deadline: float) -> None:
    timeout = deadline - time.monotonic()
    if timeout <= 0:
        raise TimeoutError("Binary transfer deadline exceeded")
    stream.settimeout(timeout)
    stream.sendall(data)


def send(stream: socket.socket, source: BinaryIO, artifact: Artifact, limits: Limits) -> None:
    if artifact.size_bytes > limits.artifact_bytes:
        raise ValueError("Artifact exceeds transfer budget")
    deadline = time.monotonic() + limits.timeout_seconds
    position = 0
    fingerprint = hashlib.sha256()
    while position < artifact.size_bytes:
        chunk = source.read(min(limits.chunk_bytes, artifact.size_bytes - position))
        if not chunk:
            raise ValueError("Source artifact ended unexpectedly")
        fingerprint.update(chunk)
        _write(stream, HEADER.pack(position, len(chunk)) + chunk, deadline)
        position += len(chunk)
    if source.read(1) or fingerprint.hexdigest() != artifact.sha256:
        raise ValueError("Source artifact no longer matches its reference")
    _write(stream, HEADER.pack(position, 0), deadline)


@contextmanager
def receive(
    stream: socket.socket, staging: Path, artifact: Artifact, budget: TransferBudget,
    verify: Callable[[Path], None],
) -> Iterator[Path]:
    """Yield a verified staged file for publication. Always release staging and budget."""
    with budget.reserve(artifact):
        staging.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=staging, prefix=".tensor-transfer-") as directory:
            path = Path(directory) / "artifact.safetensors"
            deadline = time.monotonic() + budget.limits.timeout_seconds
            position = 0
            fingerprint = hashlib.sha256()
            with path.open("xb") as output:
                while True:
                    offset, length = HEADER.unpack(_read(stream, HEADER.size, deadline))
                    if offset != position or length > min(budget.limits.chunk_bytes, artifact.size_bytes - position):
                        raise ValueError("Out-of-order, overlapping, or oversized binary chunk")
                    if length == 0:
                        if position != artifact.size_bytes:
                            raise ValueError("Truncated binary artifact")
                        break
                    payload = _read(stream, length, deadline)
                    fingerprint.update(payload)
                    output.write(payload)
                    position += length
                if fingerprint.hexdigest() != artifact.sha256:
                    raise ValueError("Binary artifact checksum mismatch")
                output.flush()
                os.fsync(output.fileno())
            verify(path)
            yield path
