"""Learning-rate scheduler factory with deterministic JSON-serializable state."""

from __future__ import annotations

import math

import torch
from torch.optim.lr_scheduler import LambdaLR

from indian_ai_lab.training.config import TrainingSpec


def build_scheduler(optimizer: torch.optim.Optimizer, spec: TrainingSpec) -> LambdaLR:
    """Build warmup + cosine decay or constant LR scheduler stepped once per optimizer step."""
    max_steps = max(1, int(spec.max_steps))
    warmup_steps = max(0, int(spec.warmup_steps))
    min_ratio = float(spec.min_lr_ratio)

    def lr_lambda(current_step: int) -> float:
        if spec.scheduler == "constant":
            return 1.0
        if warmup_steps > 0 and current_step < warmup_steps:
            return max(0.05, float(current_step + 1) / float(warmup_steps))
        if max_steps <= warmup_steps:
            return 1.0
        progress = min(
            1.0,
            max(0.0, float(current_step - warmup_steps) / float(max_steps - warmup_steps)),
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda=lr_lambda)
