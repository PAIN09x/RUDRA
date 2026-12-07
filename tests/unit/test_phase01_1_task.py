"""Exercise variable loss weights and task-owned metrics on an independent model."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from indian_ai_lab.data.batch_provider import MicroBatch, StreamingBatchProvider
from indian_ai_lab.data.sampler import DeterministicEpochSampler
from indian_ai_lab.training.config import ModelSpec, Phase01Config, TrainingSpec
from indian_ai_lab.training.engine import RudraTrainingEngine
from indian_ai_lab.training.task import TaskData


class MaskedTargetsTask:
    def build_model(self, spec: ModelSpec) -> nn.Module:
        return nn.Sequential(nn.Embedding(7, 3), nn.Linear(3, 7))

    def checkpoint_identity(self, spec: ModelSpec) -> dict[str, str]:
        return {"task": "masked_targets_test_v1"}

    def build_data(self, config: Phase01Config) -> TaskData:
        ids = torch.arange(18).reshape(6, 3) % 7
        targets = (ids + 1) % 7
        targets[0, :] = -100
        targets[2, 2] = -100

        @torch.no_grad()
        def evaluate(model, split, device):
            loss, _ = self.loss(model, ids.to(device), targets.to(device))
            loss_value = loss.item() / (targets != -100).sum().item()
            return {"loss": loss_value, "perplexity": torch.exp(torch.tensor(loss_value)).item()}

        return TaskData("masked_targets_fixture_v1", {"train_samples": 6}, StreamingBatchProvider(
            ids, targets, DeterministicEpochSampler(6, 42), config.training.micro_batch_size,
            config.training.gradient_accumulation_steps,
        ), evaluate)

    def weight(self, batch: MicroBatch) -> int:
        return int((batch.targets != -100).sum().item())

    def loss(self, model, features, targets):
        logits = model(features).transpose(1, 2)
        return nn.functional.cross_entropy(logits, targets, reduction="sum"), None


def test_masked_task_weight_matches_unsplit_batch(tmp_path: Path) -> None:
    task = MaskedTargetsTask()
    results = []
    for batch, accum in ((6, 1), (1, 6)):
        config = Phase01Config(training=TrainingSpec(
            device="cpu", max_steps=1, max_epochs=1, micro_batch_size=batch, gradient_accumulation_steps=accum,
        ))
        result = RudraTrainingEngine(config, tmp_path, task=task).run(run_id=f"task_{batch}")
        assert result["final_val"]["perplexity"] > 1
        assert result["samples_processed"] == 6
        results.append(result["model_state_snapshot"])

    for key, tensor in results[0].items():
        torch.testing.assert_close(tensor, results[1][key])
