"""Metric evaluation, gradient norms, and exact micro-batch loss scaling."""

from __future__ import annotations

import torch
import torch.nn as nn


def classification_loss_sum(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, int]:
    loss = nn.functional.cross_entropy(logits, targets, reduction="sum")
    correct = int((logits.argmax(dim=-1) == targets).sum().item())
    return loss, correct


def compute_weighted_microbatch_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    window_total_samples: int,
) -> tuple[torch.Tensor, float, int]:
    """Compute sample-weighted loss for exact gradient accumulation.

    For any window of total size N = sum(n_k), summing sum_loss / N across all
    micro-batches produces the exact same gradient as a single batch of size N,
    including unequal micro-batches or partial final epoch windows.
    """
    if window_total_samples <= 0:
        raise ValueError(f"window_total_samples must be positive, got {window_total_samples}")
    sum_loss, correct = classification_loss_sum(logits, targets)
    scaled_loss = sum_loss / float(window_total_samples)
    return scaled_loss, float(sum_loss.item()), correct


def compute_grad_norm(model: nn.Module) -> float:
    """Compute global L2 gradient norm across all parameters with non-None grads."""
    sq_sum = 0.0
    for param in model.parameters():
        if param.grad is not None:
            sq_sum += float(param.grad.detach().pow(2).sum().item())
    return float(sq_sum**0.5)


@torch.no_grad()
def evaluate_split(
    model: nn.Module,
    features: torch.Tensor,
    targets: torch.Tensor,
    device: torch.device,
    batch_size: int = 256,
) -> dict[str, float]:
    """Evaluate cross-entropy loss and classification accuracy in bounded chunks."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = int(features.shape[0])

    for start in range(0, total_samples, batch_size):
        xb = features[start : start + batch_size].to(device)
        yb = targets[start : start + batch_size].to(device)
        logits = model(xb)
        total_loss += float(nn.functional.cross_entropy(logits, yb, reduction="sum").item())
        total_correct += int((logits.argmax(dim=-1) == yb).sum().item())

    if was_training:
        model.train()

    return {
        "loss": round(total_loss / max(1, total_samples), 6),
        "accuracy": round(total_correct / max(1, total_samples), 6),
    }
