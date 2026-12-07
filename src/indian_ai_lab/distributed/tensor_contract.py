"""Bounded Phase 04 tensor exchange for trusted local workers."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from safetensors.torch import load, save

from indian_ai_lab.data_factory.config import is_hash
from indian_ai_lab.utils.validation import validate_finite_tensors

CHUNK_BYTES = 16 * 1024
MAX_TENSOR_BYTES = 512 * 1024


@dataclass(frozen=True)
class TensorJob:
    """Identity is independent of architecture and coordinator hostname."""

    run_id: str
    epoch: int
    round: int
    slot: int
    attempt: int
    objective: str
    model_fingerprint: str
    tokenizer_fingerprint: str
    dataset_fingerprint: str
    checkpoint_manifest_sha256: str
    valid_tokens: int
    schema_version: int = 1

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Unsupported tensor job schema")
        if not all(isinstance(value, str) and 1 <= len(value) <= 100 for value in (self.run_id, self.objective)):
            raise ValueError("Expected bounded run and objective identifiers")
        for name in ("epoch", "round", "slot", "attempt", "valid_tokens"):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= 2**31 - 1:
                raise ValueError(f"Invalid positive {name}")
        if not all(is_hash(value) for value in (
            self.model_fingerprint, self.tokenizer_fingerprint, self.dataset_fingerprint,
            self.checkpoint_manifest_sha256,
        )):
            raise ValueError("Expected pinned model, tokenizer, corpus and full checkpoint identities")


@dataclass(frozen=True)
class TensorReceipt:
    job: TensorJob
    size_bytes: int
    sha256: str

    def __post_init__(self) -> None:
        if type(self.size_bytes) is not int or not 1 <= self.size_bytes <= MAX_TENSOR_BYTES or not is_hash(self.sha256):
            raise ValueError("Invalid tensor receipt")


def write_gradient_chunks(
    target: Path, job: TensorJob, gradients: dict[str, torch.Tensor],
) -> TensorReceipt:
    if not gradients or any(grad.device.type != "cpu" or grad.dtype != torch.float32 for grad in gradients.values()):
        raise ValueError("Expected named CPU FP32 gradient sums")
    if sum(grad.numel() * grad.element_size() for grad in gradients.values()) > MAX_TENSOR_BYTES:
        raise ValueError("Gradient payload exceeds its limit")
    validate_finite_tensors(gradients)
    payload = save({name: grad.detach().contiguous() for name, grad in gradients.items()})
    receipt = TensorReceipt(job, len(payload), hashlib.sha256(payload).hexdigest())
    target.mkdir(exist_ok=False)
    for pos, offset in enumerate(range(0, len(payload), CHUNK_BYTES)):
        (target / f"{pos:04d}.chunk").write_bytes(payload[offset:offset + CHUNK_BYTES])
    return receipt


def read_gradient_chunks(
    directory: Path, receipt: TensorReceipt, job: TensorJob, parameters: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    if receipt.job != job:
        raise ValueError("Gradient receipt does not match the assigned job")
    payload = bytearray()
    for pos, offset in enumerate(range(0, receipt.size_bytes, CHUNK_BYTES)):
        count = min(receipt.size_bytes - offset, CHUNK_BYTES)
        path = directory / f"{pos:04d}.chunk"
        if path.is_symlink() or not path.is_file():
            raise ValueError("Missing or invalid gradient chunk")
        with path.open("rb") as stream:
            chunk = stream.read(count + 1)
        if len(chunk) != count:
            raise ValueError("Gradient chunk size mismatch")
        payload.extend(chunk)
    if hashlib.sha256(payload).hexdigest() != receipt.sha256:
        raise ValueError("Gradient payload checksum mismatch")
    gradients = load(bytes(payload))
    if set(gradients) != set(parameters) or any(
        gradients[name].shape != param.shape or gradients[name].dtype != param.dtype
        or param.dtype != torch.float32 for name, param in parameters.items()
    ):
        raise ValueError("Gradient tensor name, shape or dtype mismatch")
    validate_finite_tensors(gradients)
    return gradients


def aggregate_gradients(
    updates: list[tuple[Path, TensorReceipt, TensorJob]], parameters: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Accumulate in stable slot order using a valid-token denominator."""
    if not 1 <= len(updates) <= 8:
        raise ValueError("Expected one to eight assigned contributions")
    slots = set()
    sums = {name: torch.zeros_like(param, device="cpu", dtype=torch.float64) for name, param in parameters.items()}
    first_job = updates[0][2]
    count = 0
    for path, receipt, job in sorted(updates, key=lambda update: update[2].slot):
        if job.slot in slots or replace(job, slot=first_job.slot, attempt=first_job.attempt,
                                       valid_tokens=first_job.valid_tokens) != first_job:
            raise ValueError("Duplicate slot or incompatible round")
        for name, gradient in read_gradient_chunks(path, receipt, job, parameters).items():
            sums[name].add_(gradient)
        slots.add(job.slot)
        count += job.valid_tokens
    return {name: (gradient / count).float() for name, gradient in sums.items()}
