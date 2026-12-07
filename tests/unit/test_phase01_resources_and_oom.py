"""Unit tests for resource budget enforcement, OOM detection/recovery, and safe interruption."""

from __future__ import annotations

from pathlib import Path

import pytest

from indian_ai_lab.hardware.memory_budget import (
    ResourceBudget,
    ResourceBudgetExceeded,
    check_resource_budget,
    is_cuda_oom_error,
)
from indian_ai_lab.training.config import DataSpec, ModelSpec, Phase01Config, TrainingSpec
from indian_ai_lab.training.engine import RudraTrainingEngine


def test_resource_budget_rejects_low_ram_vram_disk_and_high_temp() -> None:
    budget = ResourceBudget(min_free_ram_mb=512, min_free_vram_mb=512, min_free_disk_mb=500, max_gpu_temp_c=80)
    ok_snap = {
        "system_ram_available_mb": 2048.0,
        "disk_free_mb": 10000.0,
        "vram_free_mb": 2048.0,
        "gpu_temperature_c": 55.0,
    }
    assert check_resource_budget(ok_snap, budget, "cuda") == []

    with pytest.raises(ResourceBudgetExceeded, match="RAM"):
        check_resource_budget({**ok_snap, "system_ram_available_mb": 128.0}, budget, "cpu")
    with pytest.raises(ResourceBudgetExceeded, match="disk"):
        check_resource_budget({**ok_snap, "disk_free_mb": 100.0}, budget, "cpu")
    with pytest.raises(ResourceBudgetExceeded, match="VRAM"):
        check_resource_budget({**ok_snap, "vram_free_mb": 100.0}, budget, "cuda")
    with pytest.raises(ResourceBudgetExceeded, match="temperature"):
        check_resource_budget({**ok_snap, "gpu_temperature_c": 85.0}, budget, "cuda")


def test_is_cuda_oom_error_strictness() -> None:
    assert is_cuda_oom_error(RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB"))
    assert not is_cuda_oom_error(ValueError("bad shape"))
    assert not is_cuda_oom_error(RuntimeError("unrelated runtime error"))


def test_bounded_oom_recovery_halves_microbatch_and_completes(tmp_path: Path) -> None:
    cfg = Phase01Config(
        experiment_name="oom_recovery_test",
        model=ModelSpec(input_dim=16, hidden_dims=(32,), num_classes=4),
        data=DataSpec(input_dim=16, num_classes=4, train_samples=128, val_samples=32, test_samples=32),
        training=TrainingSpec(
            device="cpu",
            micro_batch_size=32,
            gradient_accumulation_steps=1,
            max_epochs=2,
            max_steps=4,
            eval_every_steps=2,
            checkpoint_every_steps=2,
            max_oom_retries=2,
        ),
    )

    triggered = {"done": False}

    def inject_oom_once(next_step: int, mb_idx: int) -> None:
        if next_step == 2 and mb_idx == 0 and not triggered["done"]:
            triggered["done"] = True
            raise RuntimeError("CUDA out of memory. Simulated failure")

    engine = RudraTrainingEngine(config=cfg, project_root=tmp_path, oom_injector=inject_oom_once)
    summary = engine.run(run_id="oom_ok_run")
    assert summary["status"] == "COMPLETED"
    assert summary["oom_recoveries"] == 1
    assert summary["final_micro_batch_size"] == 16
    assert summary["final_accumulation_steps"] == 2
    assert summary["steps_completed"] == 4


def test_bounded_oom_recovery_fails_when_retries_exhausted(tmp_path: Path) -> None:
    cfg = Phase01Config(
        model=ModelSpec(input_dim=16, hidden_dims=(32,), num_classes=4),
        data=DataSpec(input_dim=16, num_classes=4, train_samples=128, val_samples=32, test_samples=32),
        training=TrainingSpec(
            device="cpu",
            micro_batch_size=16,
            gradient_accumulation_steps=1,
            max_epochs=2,
            max_steps=4,
            eval_every_steps=2,
            checkpoint_every_steps=2,
            max_oom_retries=1,
        ),
    )

    def always_oom(next_step: int, mb_idx: int) -> None:
        raise RuntimeError("CUDA out of memory. Persistent failure")

    engine = RudraTrainingEngine(config=cfg, project_root=tmp_path, oom_injector=always_oom)
    with pytest.raises(RuntimeError, match="exhausted"):
        engine.run(run_id="oom_fail_run")


def test_keyboard_interrupt_preserves_last_boundary(tmp_path: Path) -> None:
    cfg = Phase01Config(
        model=ModelSpec(input_dim=16, hidden_dims=(32,), num_classes=4),
        data=DataSpec(input_dim=16, num_classes=4, train_samples=128, val_samples=32, test_samples=32),
        training=TrainingSpec(
            device="cpu",
            micro_batch_size=16,
            gradient_accumulation_steps=2,
            max_epochs=5,
            max_steps=10,
            eval_every_steps=2,
            checkpoint_every_steps=2,
        ),
    )

    def interrupt_at_step_3(step: int) -> None:
        if step == 3:
            raise KeyboardInterrupt()

    engine = RudraTrainingEngine(config=cfg, project_root=tmp_path, step_hook=interrupt_at_step_3)
    summary = engine.run(run_id="interrupt_run")
    assert summary["status"] == "INTERRUPTED"
    assert summary["steps_completed"] == 3
    assert summary["last_checkpoint_step"] == 3
