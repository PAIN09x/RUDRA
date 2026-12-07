"""Unit tests for synthetic datasets, SmokeMLP shapes, gradients, and optimizer updates."""

from __future__ import annotations

import torch
import torch.nn as nn

from indian_ai_lab.hardware.compatibility import run_cpu_smoke_check
from indian_ai_lab.training.smoke_model import SmokeMLP, generate_synthetic_splits


def test_cpu_smoke_check_passes() -> None:
    result = run_cpu_smoke_check()
    assert result["status"] == "PASS"
    assert result["matmul_max_err"] < 1e-6
    assert result["autograd_grad_err"] < 1e-6
    assert result["max_weight_delta"] > 0.0


def test_synthetic_dataset_is_deterministic_and_disjoint() -> None:
    s1 = generate_synthetic_splits(seed=42)
    s2 = generate_synthetic_splits(seed=42)
    s3 = generate_synthetic_splits(seed=99)

    assert torch.equal(s1.x_train, s2.x_train)
    assert torch.equal(s1.y_train, s2.y_train)
    assert not torch.equal(s1.x_train, s3.x_train)

    assert s1.x_train.shape == (1024, 16)
    assert s1.x_val.shape == (256, 16)
    assert s1.x_test.shape == (256, 16)
    # Train, val, and test tensors must contain independent samples.
    assert not torch.equal(s1.x_train[:256], s1.x_val)
    assert not torch.equal(s1.x_val, s1.x_test)


def test_smoke_mlp_output_shape_gradients_and_step() -> None:
    torch.manual_seed(7)
    model = SmokeMLP(input_dim=16, hidden_dims=[32, 32], num_classes=4, activation="GELU")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    x = torch.randn(10, 16)
    y = torch.randint(0, 4, (10,))

    logits = model(x)
    assert logits.shape == (10, 4)

    first_w_before = model.net[0].weight.detach().clone()
    loss = nn.functional.cross_entropy(logits, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()

    for param in model.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()

    opt.step()
    assert not torch.equal(model.net[0].weight.detach(), first_w_before)
