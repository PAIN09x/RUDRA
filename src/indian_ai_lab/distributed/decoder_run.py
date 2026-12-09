"""Persistent causal language-model workload for the shared authority."""

from __future__ import annotations

import math
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from indian_ai_lab.data_factory.config import canonical, digest, identifier, safe_path, sha256
from indian_ai_lab.distributed.artifacts import decode, publish, read
from indian_ai_lab.distributed.binary_transport import Artifact, Limits
from indian_ai_lab.distributed.training import DECODER_TASK, integer
from indian_ai_lab.hardware.memory_budget import check_resource_budget
from indian_ai_lab.hardware.resource_monitor import sample_resource_usage
from indian_ai_lab.storage.manifest import compute_sha256
from indian_ai_lab.storage.training_checkpoint import (
    restore_training_generation,
    save_training_generation,
    verify_generation_directory,
)
from indian_ai_lab.training.decoder import DecoderConfig, ScratchDecoder
from indian_ai_lab.training.engine import seed_all_rngs
from indian_ai_lab.training.language_model import (
    IGNORE,
    CausalLMTask,
    LMRunConfig,
    load_artifacts,
    tensors_for_split,
)
from indian_ai_lab.training.optimizer import build_optimizer
from indian_ai_lab.training.scheduler import build_scheduler
from indian_ai_lab.utils.validation import validate_finite_tensors

CPU = torch.device("cpu")
STRATEGY = "decoder_valid_tokens_v1"
CANONICAL_EXECUTION = "decoder_fp32_single_window_v1"


def ordered_parameters(model: torch.nn.Module) -> dict[str, torch.nn.Parameter]:
    """List each trainable tensor once, including the tied embedding."""
    return dict(sorted(model.named_parameters()))


def gradient_sums(
    model: ScratchDecoder, inputs: torch.Tensor, targets: torch.Tensor, pad_id: int,
) -> tuple[dict[str, torch.Tensor], float, int]:
    """Differentiate the fixed partition's summed masked causal loss once."""
    count = int(targets.ne(IGNORE).sum())
    if count <= 0 or model.training:
        raise ValueError("The shared decoder requires valid targets and dropout disabled in evaluation mode")
    model.zero_grad(set_to_none=True)
    logits = model(inputs, attention_mask=inputs.ne(pad_id))
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), targets.flatten(), ignore_index=IGNORE, reduction="sum",
    )
    loss.backward()
    gradients = {name: parameter.grad.detach().cpu().contiguous()
                 for name, parameter in ordered_parameters(model).items()}
    validate_finite_tensors(gradients)
    if not math.isfinite(loss.item()):
        raise ValueError("Nonfinite partition loss")
    return gradients, loss.item(), count


@lru_cache(maxsize=4)
def parameter_layout(config: DecoderConfig) -> dict[str, torch.Tensor]:
    with torch.device("meta"):
        return dict(ScratchDecoder(config).named_parameters())


@dataclass(frozen=True)
class DecoderRun:
    cluster_id: str
    run_id: str
    lm: LMRunConfig
    valid_counts: tuple[int, ...]
    execution: str = STRATEGY
    windows_per_round: int | None = None
    task = DECODER_TASK

    def __post_init__(self) -> None:
        identifier(self.cluster_id)
        identifier(self.run_id)
        if self.lm.training.device != "cpu" or type(self.valid_counts) is not tuple:
            raise ValueError("Shared decoder currently uses explicit CPU FP32")
        if self.execution not in (STRATEGY, CANONICAL_EXECUTION) or (
            self.windows_per_round is not None and (
                not self.is_canonical or type(self.windows_per_round) is not int or not 1 <= self.windows_per_round <= 5
            )
        ):
            raise ValueError("Unsupported decoder execution contract or window schedule")
        if self.is_canonical and self.lm.model.dropout != 0:
            raise ValueError("Canonical decoder execution requires dropout disabled")
        if not 3 <= len(self.valid_counts) <= 100_000 or any(
            type(count) is not int or not 1 <= count <= self.lm.context_length for count in self.valid_counts
        ):
            raise ValueError("Invalid document-window target counts")

    @classmethod
    def build(cls, cluster_id: str, run_id: str, lm: LMRunConfig, *, execution: str = STRATEGY,
              windows_per_round: int | None = None) -> DecoderRun:
        dataset, tokenizer = load_artifacts(lm)
        _, targets, _ = tensors_for_split(dataset, tokenizer, lm.context_length, "train")
        return cls(cluster_id, run_id, lm, tuple(targets.ne(IGNORE).sum(1).tolist()), execution, windows_per_round)

    @classmethod
    def parse(cls, raw: dict[str, Any]) -> DecoderRun:
        version = integer(raw.get("schema_version"), 1, 2)
        contract = {"execution", "windows_per_round"} if version == 2 else set()
        if set(raw) != {"schema_version", "task", "cluster_id", "run_id", "lm", "valid_counts", *contract}:
            raise ValueError("Unexpected distributed decoder settings")
        if (raw["task"] != DECODER_TASK or not isinstance(raw["valid_counts"], list)
                or version == 2 and raw["execution"] != CANONICAL_EXECUTION):
            raise ValueError("Invalid distributed decoder task")
        return cls(raw["cluster_id"], raw["run_id"], LMRunConfig.from_dict(raw["lm"]), tuple(raw["valid_counts"]),
                   **{key: raw[key] for key in contract})

    @property
    def is_canonical(self) -> bool:
        return self.execution == CANONICAL_EXECUTION

    @property
    def rounds(self) -> int:
        return self.lm.training.max_steps

    @property
    def settings(self) -> dict[str, Any]:
        settings = {"schema_version": 1, "task": self.task, "cluster_id": self.cluster_id,
                    "run_id": self.run_id, "lm": self.lm.to_dict(), "valid_counts": list(self.valid_counts)}
        if self.is_canonical:
            settings.update(schema_version=2, execution=self.execution, windows_per_round=self.windows_per_round)
        return settings

    @property
    def identity(self) -> dict[str, Any]:
        assignment = [self.execution, self.windows_per_round, self.valid_counts] if self.is_canonical else self.valid_counts
        identity = {"cluster_id": self.cluster_id, "run_id": self.run_id, "model_id": "scratch_decoder",
                    "architecture_fingerprint": digest(self.lm.model.to_dict()),
                    "dataset_fingerprint": self.lm.dataset_fingerprint,
                    "tokenizer_fingerprint": self.lm.tokenizer_fingerprint,
                    "assignment_fingerprint": digest(assignment)}
        if self.is_canonical:
            identity["execution"] = self.execution
        return identity

    def ranges(self, step: int) -> list[tuple[int, int]]:
        """Visit contiguous document windows with equal and unequal slot sizes."""
        pairs, tail = divmod(step - 1, 2)
        start = 5 * pairs + 2 * tail
        if self.is_canonical:
            windows = self.windows_per_round
            if windows is None:
                windows = 2 + tail
            else:
                start = (step - 1) * windows
            return [(start + slot, 1) for slot in range(windows)]
        return [(start, 1), (start + 1, 1 + tail)]

    def count(self, step: int, slot: int) -> int:
        start, rows = self.ranges(step)[slot]
        return sum(self.valid_counts[(start + i) % len(self.valid_counts)] for i in range(rows))

    def batch(self, data: tuple, step: int, slot: int) -> tuple[torch.Tensor, torch.Tensor]:
        start, rows = self.ranges(step)[slot]
        x, y, _ = data
        indices = [(start + i) % len(x) for i in range(rows)]
        selected = y[indices]
        if int(selected.ne(IGNORE).sum()) != self.count(step, slot):
            raise ValueError("Actual valid targets differ from the registered assignment")
        return x[indices], selected

    def load_compute(self, target: Path) -> tuple[CausalLMTask, ScratchDecoder, Any]:
        check_resource_budget(sample_resource_usage(CPU, target), self.lm.resources, "cpu")
        dataset, tokenizer = load_artifacts(self.lm)
        task = CausalLMTask(tokenizer, self.lm.context_length)
        seed_all_rngs(self.lm.training.seed, CPU)
        model = task.build_model(self.lm.model).eval()
        return task, model, dataset

    def runtime(self, target: Path) -> DecoderRuntime:
        task, model, dataset = self.load_compute(target)
        optimizer = build_optimizer(model, self.lm.training)
        return DecoderRuntime(self, task, model, optimizer, build_scheduler(optimizer, self.lm.training), dataset)


def _generation_path(root: Path, host: str, fingerprint: str, step: int) -> Path:
    Artifact(1, fingerprint)
    return safe_path(root, f"{host}/{fingerprint}/step_{step:06d}")


def _ref_path(root: Path, host: str, checksum: str) -> Path:
    Artifact(1, checksum)
    return safe_path(root, f"decoder_refs/{host}/{checksum}.json")


def checkpoint(root: Path, host: str, config: DecoderRun, step: int, checksum: str, size: int) -> tuple[Path, dict]:
    raw = read(_ref_path(root, host, checksum))
    if len(raw) != size or compute_sha256(_ref_path(root, host, checksum)) != checksum:
        raise ValueError("Decoder checkpoint reference checksum mismatch")
    ref = decode(raw)
    if set(ref) != {"identity", "step", "epoch", "manifest_sha256"} or ref["identity"] != config.identity:
        raise ValueError("Decoder checkpoint identity mismatch")
    integer(ref["step"], step, step)
    integer(ref["epoch"], 1, 2**63 - 1)
    primary = _generation_path(root, f"hosts/{identifier(host)}", ref["manifest_sha256"], step)
    replica = _generation_path(root, "decoder_replicas", ref["manifest_sha256"], step)
    if primary.samefile(replica):
        raise ValueError("Decoder replica aliases the primary generation")
    for directory in (primary, replica):
        if compute_sha256(directory / "manifest.json") != ref["manifest_sha256"]:
            raise ValueError("Decoder checkpoint manifest checksum mismatch")
        verified = verify_generation_directory(
            directory, expected_dataset_fingerprint=config.lm.dataset_fingerprint,
            max_total_bytes=config.lm.resources.max_checkpoint_bytes,
        )
        state = verified["state"]
        architecture = config.lm.model.to_dict()
        identity = state["model_config"]
        if any(identity.get(name) != value for name, value in architecture.items()) or (
            identity.get("tokenizer", {}).get("fingerprint") != config.lm.tokenizer_fingerprint
        ):
            raise ValueError("Checkpoint architecture or tokenizer differs from the registered decoder")
        if verified["step"] != step or verified["epoch"] != ref["epoch"] or (
            state["training_config"] != config.lm.training.to_dict()
        ):
            raise ValueError("Unexpected decoder training generation")
    return primary, verified


def _copy(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".checkpoint-copy-") as stage:
        candidate = Path(stage) / destination.name
        shutil.copytree(source, candidate)
        for path in candidate.iterdir():
            with path.open("r+b") as stream:
                os.fsync(stream.fileno())
        verify_generation_directory(candidate)
        candidate.rename(destination)


def replicate(root: Path, source: str, target: str, config: DecoderRun, step: int, checksum: str, size: int) -> None:
    path, _ = checkpoint(root, source, config, step, checksum, size)
    destination = _generation_path(root, f"hosts/{identifier(target)}", path.parent.name, step)
    _copy(path, destination)
    publish(_ref_path(root, target, checksum), read(_ref_path(root, source, checksum)))
    checkpoint(root, target, config, step, checksum, size)


@dataclass
class DecoderRuntime:
    config: DecoderRun
    task: CausalLMTask
    model: torch.nn.Module
    optimizer: torch.optim.AdamW
    scheduler: Any
    dataset: Any

    @property
    def parameters(self) -> dict[str, torch.Tensor]:
        return ordered_parameters(self.model)

    def data(self, split: str) -> tuple[torch.Tensor, torch.Tensor, int]:
        return tensors_for_split(self.dataset, self.task.tokenizer, self.config.lm.context_length, split)

    def restore(self, path: Path) -> dict:
        lm = self.config.lm
        return restore_training_generation(
            path, self.model, self.optimizer, self.scheduler, CPU, self.task.checkpoint_identity(lm.model),
            lm.dataset_fingerprint, lm.resources.max_checkpoint_bytes,
            expected_training_config=lm.training.to_dict(),
        )

    def apply(self, gradients: dict[str, torch.Tensor]) -> None:
        parameters = self.parameters
        if gradients.keys() != parameters.keys() or any(
            gradient.shape != parameters[name].shape or gradient.dtype != parameters[name].dtype
            or gradient.device != parameters[name].device or gradient.layout != torch.strided
            for name, gradient in gradients.items()
        ):
            raise ValueError("Gradient names, shapes, dtypes, devices or layouts differ from the decoder")
        validate_finite_tensors(gradients)
        self.optimizer.zero_grad(set_to_none=True)
        for name, parameter in parameters.items():
            parameter.grad = gradients[name]
        maximum = self.config.lm.training.max_grad_norm
        if maximum > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), maximum, error_if_nonfinite=True)
        self.optimizer.step()
        self.scheduler.step()

    def publish(self, root: Path, host: str, epoch: int, step: int, count: int) -> tuple[str, int]:
        lm = self.config.lm
        cursor = self.config.ranges(step + 1)[0][0]
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root, prefix=".decoder-generation-") as stage:
            saved = save_training_generation(
                Path(stage), self.model, self.optimizer, self.scheduler, CPU, step, epoch,
                cursor if self.config.is_canonical else step * 2, count,
                {"next_window": cursor}, lm.dataset_fingerprint, self.task.checkpoint_identity(lm.model),
                lm.training.to_dict(), "float32", lm.resources.max_checkpoint_bytes,
            )
            path = Path(saved["generation_dir"])
            fingerprint = compute_sha256(path / "manifest.json")
            _copy(path, _generation_path(root, f"hosts/{identifier(host)}", fingerprint, step))
            _copy(path, _generation_path(root, "decoder_replicas", fingerprint, step))
        ref = canonical({"identity": self.config.identity, "step": step, "epoch": epoch,
                         "manifest_sha256": fingerprint})
        checksum = sha256(ref)
        publish(_ref_path(root, host, checksum), ref)
        checkpoint(root, host, self.config, step, checksum, len(ref))
        return checksum, len(ref)


def inspect_tensors(path: Path, expected: dict[str, torch.Tensor]) -> None:
    from safetensors import SafetensorError

    try:
        with safe_open(path, framework="pt", device="cpu") as source:
            if source.keys() != sorted(expected):
                raise ValueError("Unexpected tensor names")
            for name, tensor in expected.items():
                header = source.get_slice(name)
                if header.get_shape() != list(tensor.shape) or header.get_dtype() != "F32":
                    raise ValueError("Tensor does not match the assigned FP32 layout")
                if not torch.isfinite(source.get_tensor(name)).all():
                    raise ValueError("Nonfinite tensor in binary artifact")
    except SafetensorError as exc:
        raise ValueError("Invalid SafeTensors artifact") from exc


def gradient_path(root: Path, fingerprint: str) -> Path:
    Artifact(1, fingerprint)
    return safe_path(root, f"decoder_gradients/{fingerprint}.safetensors")


def commit_step(root: Path, host: str, epoch: int, config: DecoderRun, previous: Path, step: int,
                updates: list[dict]) -> tuple[dict, float, int, str, int]:
    runtime = config.runtime(root)
    state = runtime.restore(previous)
    count = sum(update["count"] for update in updates)
    sums = {name: torch.zeros_like(tensor, dtype=torch.float64) for name, tensor in runtime.parameters.items()}
    for update in updates:
        receipt = Artifact(**update["artifact"])
        path = gradient_path(root, receipt.sha256)
        if path.stat().st_size != receipt.size_bytes or compute_sha256(path) != receipt.sha256:
            raise ValueError("Accepted gradient artifact failed integrity verification")
        inspect_tensors(path, runtime.parameters)
        for name, tensor in load_file(path).items():
            sums[name].add_(tensor)
    gradients = {name: (tensor / count).float() for name, tensor in sums.items()}
    with tempfile.TemporaryDirectory(dir=root) as stage:
        path = Path(stage) / "gradient.safetensors"
        save_file(gradients, path)
        artifact = store_gradient(root, path)
    runtime.apply(gradients)
    report = {"artifact": artifact, "validation": runtime.task.evaluate_tensors(runtime.model, runtime.data("validation"),
                                                                              CPU, config.lm.training.micro_batch_size)}
    checksum, size = runtime.publish(root, host, epoch, step, state["samples_processed"] + count)
    return report, math.fsum(update["loss_sum"] for update in updates) / count, count, checksum, size


def store_gradient(root: Path, staged: Path) -> dict[str, Any]:
    artifact = Artifact(staged.stat().st_size, compute_sha256(staged))
    if artifact.size_bytes > Limits().artifact_bytes:
        raise ValueError("Gradient exceeds the artifact budget")
    path = gradient_path(root, artifact.sha256)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(staged, path)
    except FileExistsError:
        if path.stat().st_size != artifact.size_bytes or compute_sha256(path) != artifact.sha256:
            raise ValueError("Content-addressed artifact differs from its digest") from None
    return asdict(artifact)
