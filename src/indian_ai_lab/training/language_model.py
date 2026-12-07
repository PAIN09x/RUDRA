"""Causal next-token objective and replayable data for the existing engine."""

from __future__ import annotations

import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from indian_ai_lab.data.batch_provider import MicroBatch, StreamingBatchProvider
from indian_ai_lab.data.sampler import DeterministicEpochSampler
from indian_ai_lab.data.token_batches import model_tokenizer_config, next_token_batches
from indian_ai_lab.data_factory.config import is_hash
from indian_ai_lab.data_factory.universal import UniversalDataset, digest
from indian_ai_lab.hardware.memory_budget import ResourceBudget
from indian_ai_lab.tokenizer import ByteBPE
from indian_ai_lab.training.config import TrainingSpec
from indian_ai_lab.training.decoder import DecoderConfig, ScratchDecoder
from indian_ai_lab.training.task import TaskData

OBJECTIVE = "causal_next_token_v1"
MAX_PADDED_SLOTS = 262_144
IGNORE = -100
PRESETS = {
    "debug": {"model_dim": 32, "layers": 1, "heads": 2, "ff_dim": 64},
    "initial": {},
    "research": {"model_dim": 192, "layers": 4, "heads": 6, "ff_dim": 576},
}


@dataclass(frozen=True)
class LMRunConfig:
    model: DecoderConfig
    training: TrainingSpec
    dataset_path: Path
    tokenizer_path: Path
    dataset_fingerprint: str
    tokenizer_fingerprint: str
    context_length: int
    resources: ResourceBudget = ResourceBudget()
    experiment_name: str = "phase04_foundation"

    def __post_init__(self) -> None:
        checks = (
            ("context length", self.context_length, 1, self.model.max_sequence_length),
            ("micro batch", self.training.micro_batch_size, 1, 16),
            ("accumulation", self.training.gradient_accumulation_steps, 1, 32),
            ("maximum steps", self.training.max_steps, 1, 500),
            ("maximum epochs", self.training.max_epochs, 1, 500),
            ("seed", self.training.seed, 0, 2**32 - 1),
        )
        for name, value, lower, upper in checks:
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"Invalid {name}. Expected an integer in [{lower}, {upper}]")
        if not all(is_hash(value) for value in (self.dataset_fingerprint, self.tokenizer_fingerprint)):
            raise ValueError("Pinned dataset and tokenizer fingerprints are required")
        if self.training.precision != "float32" or self.training.device not in {"cpu", "cuda", "auto"}:
            raise ValueError("Choose CPU, CUDA or auto with float32")
        if not 0 < self.training.learning_rate <= 0.03:
            raise ValueError("Learning rate must be finite and within (0, 0.03]")
        training = self.training
        if training.optimizer != "AdamW" or not (
            0 <= training.weight_decay <= 1
            and 0 <= training.min_lr_ratio <= 1
            and 0 <= training.max_grad_norm <= 100
            and 0 <= training.warmup_steps <= training.max_steps
            and 0 <= training.max_oom_retries <= 4
        ):
            raise ValueError("Invalid bounded AdamW or schedule settings")
        if self.resources != ResourceBudget():
            raise ValueError("Phase 04 uses the standard RUDRA resource budget")
        if self.model.parameter_count * 12 + 256 * 1024 > self.resources.max_checkpoint_bytes:
            raise ValueError("Estimated AdamW checkpoint exceeds the checkpoint budget")
        if self.estimate()["activation_bytes"] > 256 * 1024**2:
            raise ValueError("Estimated activation use exceeds the Phase 04 cap")

    def estimate(self) -> dict[str, int]:
        cfg = self.model
        rows = self.training.micro_batch_size
        length = self.context_length
        dtype_bytes = 4
        weights = dtype_bytes * cfg.parameter_count
        hidden = 12 * cfg.model_dim + 8 * cfg.ff_dim
        attention = 4 * rows * cfg.heads * length**2
        activations = dtype_bytes * (
            cfg.layers * (rows * length * hidden + attention) + 4 * rows * length * cfg.vocab_size
        )
        return {
            "parameter_bytes": weights,
            "gradient_bytes": weights,
            "optimizer_bytes": 2 * weights,
            "activation_bytes": activations,
            "device_bytes": 6 * weights + activations,
            "host_bytes": 8 * weights + activations + 48 * MAX_PADDED_SLOTS,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1, "objective": OBJECTIVE, "experiment_name": self.experiment_name,
            "model": self.model.to_dict(), "training": self.training.to_dict(),
            "dataset_path": str(self.dataset_path), "tokenizer_path": str(self.tokenizer_path),
            "dataset_fingerprint": self.dataset_fingerprint, "tokenizer_fingerprint": self.tokenizer_fingerprint,
            "context_length": self.context_length,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> LMRunConfig:
        expected = {field.name for field in fields(cls)} - {"resources"} | {"schema_version", "objective"}
        if set(raw) != expected or type(raw["schema_version"]) is not int or raw["schema_version"] != 1:
            raise ValueError("Invalid Phase 04 run schema")
        if raw["objective"] != OBJECTIVE:
            raise ValueError("Incompatible training objective")
        training = raw["training"]
        defaults = TrainingSpec().to_dict()
        if not isinstance(training, dict) or set(training) != set(defaults):
            raise ValueError("Invalid Phase 04 training fields")
        for name, default in defaults.items():
            types = (int, float) if type(default) is float else (type(default),)
            if type(training[name]) not in types:
                raise ValueError(f"Invalid training field type for {name}")
        if len(training["betas"]) != 2 or any(type(value) not in (int, float) for value in training["betas"]):
            raise ValueError("Invalid AdamW betas")
        return cls(
            DecoderConfig(**raw["model"]), TrainingSpec.from_dict(training),
            Path(raw["dataset_path"]), Path(raw["tokenizer_path"]), raw["dataset_fingerprint"],
            raw["tokenizer_fingerprint"], raw["context_length"], experiment_name=raw["experiment_name"],
        )


def load_artifacts(config: LMRunConfig) -> tuple[UniversalDataset, ByteBPE]:
    dataset = UniversalDataset(config.dataset_path, config.dataset_fingerprint)
    tokenizer = ByteBPE.load(config.tokenizer_path, config.tokenizer_fingerprint)
    require_training_tokenizer(dataset, tokenizer)
    return dataset, tokenizer


def require_training_tokenizer(dataset: UniversalDataset, tokenizer: ByteBPE) -> None:
    fit = tokenizer.manifest()["training"]
    if fit["dataset_fingerprint"] != dataset.fingerprint or fit["purpose"] != "pretraining":
        raise ValueError("Tokenizer must be fit on this corpus's pretraining train split")


def tensors_for_split(
    dataset: UniversalDataset, tokenizer: ByteBPE, context_length: int, split: str,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Materialize a bounded experiment split; negative targets identify padding."""
    inputs, targets = [], []
    count = 0
    for batch in next_token_batches(dataset, tokenizer, sequence_length=context_length, batch_size=16, split=split):
        if (len(inputs) + len(batch.input_ids)) * context_length > MAX_PADDED_SLOTS:
            raise ValueError(f"{split} split exceeds the Phase 04 token materialization budget")
        inputs.extend(batch.input_ids)
        targets.extend(
            [target if valid else IGNORE for target, valid in zip(row, mask, strict=True)]
            for row, mask in zip(batch.target_ids, batch.valid_token_mask, strict=True)
        )
        count += batch.valid_token_count
    if not inputs:
        raise ValueError(f"{split} contains no pretraining targets")
    return torch.tensor(inputs, dtype=torch.long), torch.tensor(targets, dtype=torch.long), count


@dataclass(frozen=True)
class CausalLMTask:
    tokenizer: ByteBPE
    context_length: int

    def build_model(self, spec: DecoderConfig) -> ScratchDecoder:
        self.checkpoint_identity(spec)
        return ScratchDecoder(spec)

    def checkpoint_identity(self, spec: DecoderConfig) -> dict[str, Any]:
        if type(self.context_length) is not int or not 1 <= self.context_length <= spec.max_sequence_length:
            raise ValueError("Task context length is incompatible with the model")
        config = model_tokenizer_config(
            {**spec.to_dict(), "objective": OBJECTIVE, "context_length": self.context_length}, self.tokenizer,
        )
        return {**config, "model_fingerprint": digest(config)}

    def weight(self, batch: MicroBatch) -> int:
        return int(batch.targets.ne(IGNORE).sum().item())

    def loss(self, model: nn.Module, features: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, None]:
        logits = model(features, attention_mask=features.ne(self.tokenizer.pad_id))
        summed = F.cross_entropy(logits.flatten(0, 1), targets.flatten(), ignore_index=IGNORE, reduction="sum")
        return summed, None

    @torch.no_grad()
    def evaluate_tensors(
        self, model: nn.Module, data: tuple[torch.Tensor, torch.Tensor, int], device: torch.device, batch_size: int,
    ) -> dict[str, float]:
        model.eval()
        x, y, count = data
        summed = math.fsum(
            self.loss(model, features.to(device), targets.to(device))[0].item()
            for features, targets in zip(x.split(batch_size), y.split(batch_size), strict=True)
        )
        loss = summed / count
        result = {"loss": loss, "valid_tokens": count}
        if loss < math.log(float.fromhex("0x1.fffffffffffffp1023")):
            result["perplexity"] = math.exp(loss)
        return result

    def build_data(self, config: LMRunConfig) -> TaskData:
        dataset = UniversalDataset(config.dataset_path, config.dataset_fingerprint)
        require_training_tokenizer(dataset, self.tokenizer)
        if self.tokenizer.identity.fingerprint != config.tokenizer_fingerprint:
            raise ValueError("Run and task tokenizer identities differ")
        x, y, count = tensors_for_split(dataset, self.tokenizer, self.context_length, "train")
        validation = tensors_for_split(dataset, self.tokenizer, self.context_length, "validation")

        def evaluate(model: nn.Module, split: str, device: torch.device) -> dict[str, float]:
            if split != "validation":
                raise ValueError("Use explicit evaluation for the sealed test split")
            return self.evaluate_tensors(model, validation, device, config.training.micro_batch_size)

        batches = StreamingBatchProvider(
            x, y, DeterministicEpochSampler(len(x), config.training.seed),
            config.training.micro_batch_size, config.training.gradient_accumulation_steps,
        )
        metadata = {
            "fingerprint": dataset.fingerprint,
            "tokenizer_fingerprint": self.tokenizer.identity.fingerprint,
            "distinct_training_positions": count,
            "train_sequences": len(x),
            "validation_positions": validation[2],
        }
        return TaskData(dataset.fingerprint, metadata, batches, evaluate, "tokens", False)
