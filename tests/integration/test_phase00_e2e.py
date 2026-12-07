"""Integration tests for CLI commands, CUDA parity, training smoke learning, and bootstrap."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
import torch

from indian_ai_lab.cli import main as cli_main
from indian_ai_lab.hardware.compatibility import run_cuda_smoke_check
from indian_ai_lab.training.smoke_train import run_smoke_training
from indian_ai_lab.utils.validation import get_project_root


def test_cli_doctor_and_hardware_exit_zero() -> None:
    assert cli_main(["doctor"]) == 0
    assert cli_main(["hardware"]) == 0


def test_cli_invalid_command_exits_nonzero() -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["unknown-subcommand"])
    assert exc_info.value.code != 0


def test_training_smoke_demonstrates_learning_on_cpu() -> None:
    metrics = run_smoke_training(device_mode="cpu", max_epochs_override=12, save_outputs=False)
    assert metrics["learned"] is True
    assert metrics["final_val"]["loss"] < metrics["baseline_val"]["loss"]
    assert metrics["final_val"]["accuracy"] > metrics["baseline_val"]["accuracy"]
    assert metrics["final_test"]["accuracy"] > 0.85


def test_training_smoke_with_checkpoint_reload_parity(tmp_path: Path) -> None:
    metrics = run_smoke_training(
        device_mode="auto",
        max_epochs_override=10,
        save_outputs=True,
        checkpoint_dir_override=tmp_path / "ckpt",
        report_dir_override=tmp_path / "reports",
    )
    assert metrics["learned"] is True
    assert metrics["reload_parity"]["status"] == "PASS"
    assert metrics["reload_parity"]["same_device_max_logit_diff"] < 1e-6


@pytest.mark.cuda
def test_cuda_smoke_check_real_gpu_execution() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable on this host")
    result = run_cuda_smoke_check()
    assert result["status"] == "PASS"
    assert result["matmul_max_cpu_diff"] < 1e-4
    assert result["train_step_loss_diff"] < 1e-4
    assert result["peak_vram_allocated_mb"] > 0.0


def test_bootstrap_script_is_idempotent() -> None:
    root = get_project_root()
    script = root / "scripts" / "bootstrap.ps1"
    assert script.is_file()
    if sys.platform.startswith("win"):
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr or proc.stdout
        assert "already present" in proc.stdout
