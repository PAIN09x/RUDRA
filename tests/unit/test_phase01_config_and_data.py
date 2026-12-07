"""Unit tests for Phase 01 configuration validation, dataset splits, and deterministic sampling."""

from __future__ import annotations

import copy

import pytest
import torch

from indian_ai_lab.data.batch_provider import StreamingBatchProvider
from indian_ai_lab.data.sampler import DeterministicEpochSampler
from indian_ai_lab.data.synthetic import build_synthetic_dataset
from indian_ai_lab.hardware.device_manager import DeviceManager
from indian_ai_lab.training.config import Phase01Config
from indian_ai_lab.utils.validation import get_project_root


def test_phase01_config_loads_and_validates() -> None:
    cfg = Phase01Config.from_json_file(get_project_root() / "configs" / "training_phase01.json")
    assert cfg.model.model_type == "experimental_mlp"
    assert cfg.training.precision == "float32"

    bad = cfg.to_dict()
    bad["model"]["input_dim"] = 999
    with pytest.raises(ValueError, match="input_dim"):
        Phase01Config.from_dict(bad)

    bad2 = copy.deepcopy(cfg.to_dict())
    bad2["training"]["learning_rate"] = -0.01
    with pytest.raises(ValueError, match="learning_rate"):
        Phase01Config.from_dict(bad2)


def test_device_manager_rejects_unsupported_precisions() -> None:
    for prec in ("bfloat16", "bf16", "fp8", "fp4"):
        with pytest.raises(ValueError, match="disabled on GTX 1650"):
            DeviceManager(requested_device="cpu", precision=prec)


def test_synthetic_dataset_reproducible_and_separated() -> None:
    d1 = build_synthetic_dataset(seed=42, input_dim=16, train_samples=128, val_samples=32, test_samples=32)
    d2 = build_synthetic_dataset(seed=42, input_dim=16, train_samples=128, val_samples=32, test_samples=32)
    d3 = build_synthetic_dataset(seed=77, input_dim=16, train_samples=128, val_samples=32, test_samples=32)

    assert d1.fingerprint == d2.fingerprint
    assert d1.fingerprint != d3.fingerprint
    assert torch.equal(d1.x_train, d2.x_train)
    assert not torch.equal(d1.x_train[:32], d1.x_val)
    assert not torch.equal(d1.x_val, d1.x_test)


def test_deterministic_sampler_and_partial_windows() -> None:
    sampler = DeterministicEpochSampler(num_samples=50, seed=123)
    sampler.start_epoch(1)
    first_20 = sampler.next_indices(20)
    saved_state = sampler.state_dict()
    next_30 = sampler.next_indices(30)
    assert len(first_20) == 20 and len(next_30) == 30
    assert sorted(first_20 + next_30) == list(range(50))

    restored = DeterministicEpochSampler(num_samples=50, seed=123)
    restored.load_state_dict(saved_state)
    assert restored.next_indices(30) == next_30

    # Partial final accumulation window check: 50 samples with micro_batch=16, accum=2 -> 32 + 18
    sampler.start_epoch(1)
    x = torch.randn(50, 8)
    y = torch.randint(0, 4, (50,))
    provider = StreamingBatchProvider(x, y, sampler, micro_batch_size=16, accumulation_steps=2)
    windows = list(provider.iter_accumulation_windows())
    assert [sum(mb.num_samples for mb in w) for w in windows] == [32, 18]
    assert windows[1][0].window_total_samples == 18
    assert windows[1][-1].is_window_end is True
