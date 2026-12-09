"""Bounded tensor messages for the Connect causal decoder."""

from __future__ import annotations

import hashlib
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from indian_ai_lab.connect.protocol import JOB_FIELDS
from indian_ai_lab.data_factory.config import canonical, sha256
from indian_ai_lab.distributed.artifacts import MAX_MESSAGE, decode
from indian_ai_lab.distributed.binary_transport import Artifact
from indian_ai_lab.distributed.training import integer

WIRE = "connect_decoder_v1"
CHUNK = 24 * 1024
MAX_ARTIFACT = 128 * 1024
MIME = "application/vnd.rudra.tensor.v1"
PREFIX = struct.Struct("!I")
DOWNLOAD = "tensor_get"
UPLOAD = "tensor_put"
BEGIN = "tensor_begin"
FINISH = "tensor_finish"
DESCRIBE = "tensor_describe"
TENSOR_OPERATIONS = {DOWNLOAD, UPLOAD, BEGIN, FINISH, DESCRIBE}
REFERENCE = (*JOB_FIELDS, "checkpoint_sha256", "identity")


def pack(header: dict, data: bytes) -> bytes:
    meta = canonical(header)
    if not 0 < len(meta) <= 4096 or not 0 < len(data) <= CHUNK:
        raise ValueError("Tensor frame exceeds its bounds")
    return PREFIX.pack(len(meta)) + meta + data


def unpack(frame: bytes) -> tuple[dict, bytes]:
    if not PREFIX.size < len(frame) <= MAX_MESSAGE:
        raise ValueError("Invalid tensor frame size")
    length, = PREFIX.unpack_from(frame)
    if not 0 < length <= 4096:
        raise ValueError("Invalid tensor frame header size")
    boundary = PREFIX.size + length
    data = frame[boundary:]
    if not 0 < len(data) <= CHUNK:
        raise ValueError("Invalid tensor chunk size")
    return decode(frame[PREFIX.size:boundary]), data


def reference(payload: dict) -> dict:
    return {key: payload[key] for key in REFERENCE}


def validate_chunk(header: dict, data: bytes, offset: int, size: int) -> None:
    integer(header["offset"], offset, offset)
    if len(data) != min(CHUNK, size - offset) or header["sha256"] != sha256(data):
        raise ValueError("Invalid tensor chunk length or checksum")


@dataclass
class Download:
    path: Path
    artifact: Artifact
    job: dict

    def read(self, offset: int) -> bytes:
        integer(offset, 0, self.artifact.size_bytes - 1)
        if offset % CHUNK:
            raise ValueError("Unaligned tensor chunk")
        with self.path.open("rb") as stream:
            stream.seek(offset)
            data = stream.read(min(CHUNK, self.artifact.size_bytes - offset))
        if len(data) != min(CHUNK, self.artifact.size_bytes - offset):
            raise ValueError("Incomplete committed model artifact")
        return pack({"offset": offset, "sha256": sha256(data)}, data)


class Upload:
    """One sequential staging file per active participant."""

    def __init__(self, submit: dict, root: Path) -> None:
        self.artifact = Artifact(**submit["artifact"])
        integer(self.artifact.size_bytes, 1, MAX_ARTIFACT)
        self.submit = submit
        self.offset = 0
        self.hasher = hashlib.sha256()
        self.directory = tempfile.TemporaryDirectory(prefix=".connect-tensor-", dir=root)
        self.path = Path(self.directory.name) / "gradient.safetensors"

    def append(self, header: dict, data: bytes) -> int:
        validate_chunk(header, data, self.offset, self.artifact.size_bytes)
        with self.path.open("ab") as stream:
            stream.write(data)
        self.hasher.update(data)
        self.offset += len(data)
        return self.offset

    def complete(self) -> Path:
        if self.offset != self.artifact.size_bytes or self.hasher.hexdigest() != self.artifact.sha256:
            raise ValueError("Incomplete or corrupted tensor artifact")
        return self.path

    def close(self) -> None:
        self.directory.cleanup()


def read_bounded(headers, stream: BinaryIO, maximum: int, mime: str | None = None) -> bytes:
    sizes = headers.get_all("Content-Length", [])
    if (len(sizes) != 1 or not sizes[0].isascii() or not sizes[0].isdigit()
            or headers.get("Transfer-Encoding") or not 0 < int(sizes[0]) <= maximum
            or (mime is not None and headers.get_all("Content-Type", []) != [mime])):
        raise ValueError("Expected a bounded request body")
    length = int(sizes[0])
    raw = stream.read(length)
    if len(raw) != length:
        raise ValueError("Incomplete request body")
    return raw
