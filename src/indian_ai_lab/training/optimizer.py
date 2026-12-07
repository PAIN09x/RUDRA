"""Optimizer factory for RUDRA Phase 01."""

from __future__ import annotations

import torch
import torch.nn as nn

from indian_ai_lab.training.config import TrainingSpec


def build_optimizer(model: nn.Module, spec: TrainingSpec) -> torch.optim.AdamW:
    """Construct validated AdamW optimizer for scratch training."""
    if spec.optimizer != "AdamW":
        raise ValueError(f"Unsupported optimizer {spec.optimizer!r}; Phase 01 supports 'AdamW'.")
    return torch.optim.AdamW(
        model.parameters(),
        lr=spec.learning_rate,
        betas=spec.betas,
        weight_decay=spec.weight_decay,
    )
