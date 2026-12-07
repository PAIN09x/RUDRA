"""Integration tests for deterministic CPU/CUDA resume, dropout RNG, CLI, and HTML reports."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
import torch

from indian_ai_lab.cli import main as cli_main
from indian_ai_lab.monitoring.metrics_writer import MetricsWriterCallback
from indian_ai_lab.monitoring.report_generator import generate_run_report
from indian_ai_lab.training.config import DataSpec, ModelSpec, Phase01Config, TrainingSpec
from indian_ai_lab.training.engine import RudraTrainingEngine
from indian_ai_lab.utils.validation import get_project_root


def _make_resume_cfg(device: str, dropout: float = 0.0) -> Phase01Config:
    return Phase01Config(
        experiment_name=f"resume_{device}_drop{dropout}",
        model=ModelSpec(input_dim=16, hidden_dims=(32, 32), num_classes=4, dropout=dropout),
        data=DataSpec(
            dataset_name="resume_synth",
            seed=42,
            num_classes=4,
            input_dim=16,
            train_samples=256,
            val_samples=64,
            test_samples=64,
        ),
        training=TrainingSpec(
            seed=2026,
            device=device,
            deterministic=True,
            learning_rate=0.004,
            micro_batch_size=16,
            gradient_accumulation_steps=2,
            max_epochs=25,
            max_steps=100,
            eval_every_steps=20,
            checkpoint_every_steps=40,
        ),
    )


def _compare_continuous_vs_resumed(tmp_path: Path, device: str, dropout: float, tol: float) -> None:
    cfg = _make_resume_cfg(device=device, dropout=dropout)

    # Experiment A: continuous 100 steps
    eng_a = RudraTrainingEngine(cfg, project_root=tmp_path, callbacks=[MetricsWriterCallback()])
    sum_a = eng_a.run(run_id=f"cont_{device}_{dropout}")

    # Experiment B: 40 steps -> save -> fresh engine -> resume remaining 60 steps
    eng_b1 = RudraTrainingEngine(cfg, project_root=tmp_path, callbacks=[MetricsWriterCallback()])
    sum_b1 = eng_b1.run(run_id=f"res_{device}_{dropout}", stop_after_steps=40)
    assert sum_b1["steps_completed"] == 40

    eng_b2 = RudraTrainingEngine(cfg, project_root=tmp_path, callbacks=[MetricsWriterCallback()])
    sum_b2 = eng_b2.run(resume_from_run_id=f"res_{device}_{dropout}")
    assert sum_b2["steps_completed"] == 100
    assert sum_b2["resumed_from_generation"] == "step_000040"

    max_param_diff = max(
        float((sum_a["model_state_snapshot"][k] - sum_b2["model_state_snapshot"][k]).abs().max().item())
        for k in sum_a["model_state_snapshot"]
    )
    val_loss_diff = abs(sum_a["final_val"]["loss"] - sum_b2["final_val"]["loss"])
    assert max_param_diff <= tol, f"param diff {max_param_diff} > {tol}"
    assert val_loss_diff <= tol


def test_cpu_deterministic_resume_exact(tmp_path: Path) -> None:
    _compare_continuous_vs_resumed(tmp_path, device="cpu", dropout=0.0, tol=0.0)


def test_cpu_stochastic_dropout_resume_exact(tmp_path: Path) -> None:
    _compare_continuous_vs_resumed(tmp_path, device="cpu", dropout=0.25, tol=0.0)


@pytest.mark.cuda
def test_cuda_deterministic_resume_equivalence(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable on this host")
    _compare_continuous_vs_resumed(tmp_path, device="cuda", dropout=0.0, tol=1e-5)


def test_cli_phase01_e2e_and_offline_html_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Run Engine directly into tmp_path and verify report_generator produces offline HTML + 4 PNGs
    cfg = _make_resume_cfg(device="cpu", dropout=0.0)
    eng = RudraTrainingEngine(cfg, project_root=tmp_path, callbacks=[MetricsWriterCallback()])
    summary = eng.run(run_id="report_test_run", stop_after_steps=20)
    assert summary["steps_completed"] == 20

    rep = generate_run_report(
        run_id="report_test_run",
        output_html=tmp_path / "RUDRA_TRAINING_REPORT.html",
        charts_dir=tmp_path / "charts",
        project_root=tmp_path,
    )
    html_text = Path(rep["html_report"]).read_text(encoding="utf-8")
    assert "TEAM HIND" in html_text
    assert "OFFLINE COMPLETED-RUN REPORT" in html_text
    assert "data:image/png;base64," in html_text
    assert len(rep["charts"]) == 4
    for ch in rep["charts"]:
        assert Path(ch).is_file()


def test_rudra_and_legacy_entrypoints_work() -> None:
    root = get_project_root()
    assert cli_main(["runs"]) == 0
    rudra_exe = root / ".venv" / "Scripts" / "rudra.exe"
    legacy_exe = root / ".venv" / "Scripts" / "indian-ai-lab.exe"
    if rudra_exe.is_file() and legacy_exe.is_file():
        p1 = subprocess.run([str(rudra_exe), "doctor"], capture_output=True, text=True, check=False)
        p2 = subprocess.run([str(legacy_exe), "doctor"], capture_output=True, text=True, check=False)
        assert p1.returncode == 0
        assert p2.returncode == 0
        assert "TEAM HIND — RUDRA" in p1.stdout
