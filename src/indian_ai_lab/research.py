"""A controlled research comparison using the existing local training engine."""

from __future__ import annotations

import math
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from types import MappingProxyType
from typing import Any

import torch
from torch import nn

from indian_ai_lab.data_factory.config import digest, identifier
from indian_ai_lab.training.config import ModelSpec, Phase01Config
from indian_ai_lab.training.engine import RudraTrainingEngine, build_model_from_spec
from indian_ai_lab.training.task import ClassificationTask, TrainingTask
from indian_ai_lab.utils.validation import atomic_write_json

BASELINE = "classification_v1"
LABEL_SMOOTHING = "label_smoothed_classification_v1"


@dataclass(frozen=True)
class LabelSmoothedTask(ClassificationTask):
    smoothing: float

    def __post_init__(self) -> None:
        if type(self.smoothing) not in {float, int} or not 0 < self.smoothing < 1:
            raise ValueError("Label smoothing must be strictly between zero and one")

    def checkpoint_identity(self, spec: ModelSpec) -> dict[str, Any]:
        return {"model": spec.to_dict(), "task": LABEL_SMOOTHING, "version": 1, "smoothing": self.smoothing}

    def loss(self, model: nn.Module, features: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, int]:
        logits = model(features)
        loss = nn.functional.cross_entropy(logits, targets, reduction="sum", label_smoothing=self.smoothing)
        return loss, int((logits.argmax(dim=-1) == targets).sum().item())


@dataclass(frozen=True)
class TaskRegistration:
    interface_version: int
    capabilities: tuple[str, ...]
    dataset_contract: str
    model_contract: str
    devices: tuple[str, ...]
    factory: Callable[[float], TrainingTask]


TASKS = MappingProxyType({
    BASELINE: TaskRegistration(
        1, ("classification", "standard_cross_entropy"), "synthetic_multiring_v2", "experimental_mlp", ("cpu",),
        lambda _: ClassificationTask(build_model_from_spec),
    ),
    LABEL_SMOOTHING: TaskRegistration(
        1, ("classification", "label_smoothing"), "synthetic_multiring_v2", "experimental_mlp", ("cpu",),
        lambda smoothing: LabelSmoothedTask(build_model_from_spec, smoothing),
    ),
})


@dataclass(frozen=True)
class ResearchExperiment:
    schema_version: int
    experiment_id: str
    hypothesis: str
    baseline: str
    variant: str
    seed: int
    smoothing: float
    max_steps: int

    def __post_init__(self) -> None:
        identifier(self.experiment_id)
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Unsupported research experiment schema")
        if (
            not isinstance(self.hypothesis, str) or not self.hypothesis.strip() or len(self.hypothesis) > 2000
            or not isinstance(self.baseline, str) or self.baseline not in TASKS
            or not isinstance(self.variant, str) or self.variant not in TASKS or self.baseline == self.variant
        ):
            raise ValueError("A hypothesis and registered baseline/variant pair are required")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be a 32-bit nonnegative integer")
        if type(self.max_steps) is not int or not 1 <= self.max_steps <= 160:
            raise ValueError("Research comparison supports 1–160 steps")
        if type(self.smoothing) not in {float, int} or not 0 < self.smoothing < 1:
            raise ValueError("Invalid label smoothing")

    def run(self, config: Phase01Config, output: Path) -> dict[str, Any]:
        """Opt in to the variant in an isolated run directory with a shared evaluation."""
        config = replace(
            config, experiment_name=self.experiment_id,
            training=replace(config.training, seed=self.seed, device="cpu", max_steps=self.max_steps),
        )
        tasks = {}
        for task_id in (self.baseline, self.variant):
            registration = TASKS[task_id]
            if (
                config.data.dataset_name != registration.dataset_contract or config.model.model_type != registration.model_contract
                or config.training.device not in registration.devices
            ):
                raise ValueError("Research task is incompatible with this dataset or model configuration")
            tasks[task_id] = registration.factory(self.smoothing)
        results: dict[str, Any] = {}
        with tempfile.TemporaryDirectory(prefix="rudra-research-") as directory:
            for task_id, task in tasks.items():
                summary = RudraTrainingEngine(config, Path(directory), task=task).run(run_id=task_id)
                if summary["status"] != "COMPLETED" or summary["steps_completed"] != self.max_steps:
                    raise RuntimeError(f"{task_id} did not complete the configured comparison")
                results[task_id] = {key: summary[key] for key in (
                    "dataset", "baseline_val", "final_val", "steps_completed", "runtime_seconds", "peak_process_rss_mb",
                )}
                results[task_id]["model_identity"] = task.checkpoint_identity(config.model)
        baseline, variant = results[self.baseline], results[self.variant]
        if baseline["dataset"] != variant["dataset"] or baseline["baseline_val"] != variant["baseline_val"]:
            raise RuntimeError("Research comparison did not reproduce the starting conditions")
        delta = variant["final_val"]["loss"] - baseline["final_val"]["loss"]
        if not math.isfinite(delta):
            raise ValueError("Nonfinite experiment result")
        payload = {
            "experiment": asdict(self), "configuration": config.to_dict(),
            "configuration_fingerprint": digest(config.to_dict()), "runs": results,
            "validation_loss_delta_variant_minus_baseline": delta,
            "interpretation": "The variant had " + ("lower" if delta < 0 else "higher" if delta > 0 else "equal") + " validation loss in this comparison.",
            "limitations": "One seed, CPU, synthetic classification and a short training schedule.",
        }
        atomic_write_json(output, payload)
        return payload
