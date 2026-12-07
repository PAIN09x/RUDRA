"""Task interface and the existing synthetic classification workload."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import torch
from torch import nn

from indian_ai_lab.data.batch_provider import BatchProvider, MicroBatch, StreamingBatchProvider
from indian_ai_lab.data.sampler import DeterministicEpochSampler
from indian_ai_lab.data.synthetic import build_synthetic_dataset
from indian_ai_lab.training.config import ModelSpec, Phase01Config
from indian_ai_lab.training.metrics import classification_loss_sum, evaluate_split

ModelFactory = Callable[[ModelSpec], nn.Module]
Evaluator = Callable[[nn.Module, str, torch.device], dict[str, float]]


@dataclass(frozen=True)
class TaskData:
    fingerprint: str
    metadata: dict[str, Any]
    batches: BatchProvider
    evaluate: Evaluator
    count_unit: str = "samples"
    evaluate_test_during_run: bool = True


class TrainingTask(Protocol):
    """Use state-dict buffers and checkpointed RNGs for replayable training state.

    Batch weights specify the loss denominator, for example the number of
    non-masked target tokens. Evaluation returns a loss and any task metrics.
    """

    def build_model(self, spec: Any) -> nn.Module: ...

    def checkpoint_identity(self, spec: Any) -> dict[str, Any]: ...

    def build_data(self, config: Any) -> TaskData: ...

    def weight(self, batch: MicroBatch) -> int: ...

    def loss(
        self, model: nn.Module, features: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, int | None]: ...


@dataclass(frozen=True)
class ClassificationTask:
    model_factory: ModelFactory

    def build_model(self, spec: ModelSpec) -> nn.Module:
        return self.model_factory(spec)

    def checkpoint_identity(self, spec: ModelSpec) -> dict[str, Any]:
        return spec.to_dict()

    def build_data(self, config: Phase01Config) -> TaskData:
        data = build_synthetic_dataset(**config.data.to_dict())
        splits = {"validation": (data.x_val, data.y_val), "test": (data.x_test, data.y_test)}

        def evaluate(model: nn.Module, split: str, device: torch.device) -> dict[str, float]:
            features, targets = splits[split]
            return evaluate_split(model, features, targets, device)

        batches = StreamingBatchProvider(
            data.x_train, data.y_train, DeterministicEpochSampler(len(data.x_train), config.data.seed),
            config.training.micro_batch_size, config.training.gradient_accumulation_steps,
            config.resources.dataloader_num_workers,
        )
        return TaskData(data.fingerprint, data.metadata(), batches, evaluate)

    def weight(self, batch: MicroBatch) -> int:
        return batch.num_samples

    def loss(
        self, model: nn.Module, features: torch.Tensor, targets: torch.Tensor
    ) -> tuple[torch.Tensor, int]:
        return classification_loss_sum(model(features), targets)
