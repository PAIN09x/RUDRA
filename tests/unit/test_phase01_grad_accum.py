"""Mathematical equivalence tests for equal, unequal, and partial gradient accumulation."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from indian_ai_lab.training.config import ModelSpec, TrainingSpec
from indian_ai_lab.training.engine import ExperimentalMLP
from indian_ai_lab.training.metrics import compute_weighted_microbatch_loss
from indian_ai_lab.training.optimizer import build_optimizer
from indian_ai_lab.training.scheduler import build_scheduler


def _clone_model(spec: ModelSpec, source: nn.Module) -> nn.Module:
    m = ExperimentalMLP(spec)
    m.load_state_dict(copy.deepcopy(source.state_dict()))
    return m


def test_gradient_accumulation_equal_microbatches_matches_full_batch() -> None:
    torch.manual_seed(7)
    spec = ModelSpec(input_dim=16, hidden_dims=(32, 32), num_classes=4, dropout=0.0)
    ref_model = ExperimentalMLP(spec)
    acc_model = _clone_model(spec, ref_model)

    x = torch.randn(64, 16)
    y = torch.randint(0, 4, (64,))

    # Reference: single batch of 64
    ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=1e-2)
    ref_opt.zero_grad()
    loss_ref = nn.functional.cross_entropy(ref_model(x), y, reduction="mean")
    loss_ref.backward()
    ref_grads = [p.grad.detach().clone() for p in ref_model.parameters()]
    ref_opt.step()

    # Accumulated: 4 equal micro-batches of 16
    acc_opt = torch.optim.AdamW(acc_model.parameters(), lr=1e-2)
    acc_opt.zero_grad()
    for start in range(0, 64, 16):
        scaled, _, _ = compute_weighted_microbatch_loss(
            acc_model(x[start : start + 16]), y[start : start + 16], window_total_samples=64
        )
        scaled.backward()
    acc_grads = [p.grad.detach().clone() for p in acc_model.parameters()]
    acc_opt.step()

    max_grad_diff = max(float((a - r).abs().max().item()) for a, r in zip(acc_grads, ref_grads, strict=True))
    max_param_diff = max(
        float((a.detach() - r.detach()).abs().max().item())
        for a, r in zip(acc_model.parameters(), ref_model.parameters(), strict=True)
    )
    assert max_grad_diff < 1e-6
    assert max_param_diff < 1e-6


def test_gradient_accumulation_unequal_and_partial_window_matches_full_batch() -> None:
    torch.manual_seed(21)
    spec = ModelSpec(input_dim=12, hidden_dims=(24,), num_classes=3, dropout=0.0)
    ref_model = ExperimentalMLP(spec)
    acc_model = _clone_model(spec, ref_model)

    # Total partial window of 50 samples split unevenly: 20 + 17 + 13 = 50
    x = torch.randn(50, 12)
    y = torch.randint(0, 3, (50,))

    ref_opt = torch.optim.AdamW(ref_model.parameters(), lr=5e-3)
    ref_opt.zero_grad()
    nn.functional.cross_entropy(ref_model(x), y, reduction="mean").backward()
    ref_grads = [p.grad.detach().clone() for p in ref_model.parameters()]
    ref_opt.step()

    acc_opt = torch.optim.AdamW(acc_model.parameters(), lr=5e-3)
    acc_opt.zero_grad()
    slices = [(0, 20), (20, 37), (37, 50)]
    for s, e in slices:
        scaled, _, _ = compute_weighted_microbatch_loss(
            acc_model(x[s:e]), y[s:e], window_total_samples=50
        )
        scaled.backward()
    acc_grads = [p.grad.detach().clone() for p in acc_model.parameters()]
    acc_opt.step()

    max_grad_diff = max(float((a - r).abs().max().item()) for a, r in zip(acc_grads, ref_grads, strict=True))
    max_param_diff = max(
        float((a.detach() - r.detach()).abs().max().item())
        for a, r in zip(acc_model.parameters(), ref_model.parameters(), strict=True)
    )
    assert max_grad_diff < 1e-6
    assert max_param_diff < 1e-6


def test_optimizer_and_scheduler_step_ordering() -> None:
    spec = ModelSpec(input_dim=8, hidden_dims=(16,), num_classes=2)
    train_spec = TrainingSpec(
        learning_rate=0.01,
        scheduler="cosine",
        warmup_steps=4,
        max_steps=10,
        micro_batch_size=8,
        gradient_accumulation_steps=1,
        max_epochs=2,
        eval_every_steps=5,
        checkpoint_every_steps=5,
    )
    model = ExperimentalMLP(spec)
    opt = build_optimizer(model, train_spec)
    sched = build_scheduler(opt, train_spec)

    lrs: list[float] = []
    for _ in range(6):
        x = torch.randn(8, 8)
        y = torch.randint(0, 2, (8,))
        opt.zero_grad()
        nn.functional.cross_entropy(model(x), y).backward()
        opt.step()
        sched.step()
        lrs.append(float(opt.param_groups[0]["lr"]))

    # Warmup increases LR early, then cosine decays.
    assert lrs[0] < lrs[2]
    assert lrs[3] > lrs[5]
