"""Failure injection and cross-process comparisons for optimizer-step transactions."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from indian_ai_lab.data.batch_provider import StreamingBatchProvider
from indian_ai_lab.storage import training_checkpoint
from indian_ai_lab.training.config import DataSpec, ModelSpec, Phase01Config, TrainingSpec
from indian_ai_lab.training.engine import ExperimentalMLP, RudraTrainingEngine


def config(device: str = "cpu", checkpoint_every: int = 5) -> Phase01Config:
    return Phase01Config(
        model=ModelSpec(input_dim=8, hidden_dims=(12,), num_classes=3, dropout=0.2),
        data=DataSpec(input_dim=8, num_classes=3, train_samples=67, val_samples=12, test_samples=12),
        training=TrainingSpec(
            device=device, deterministic=True, max_epochs=3, max_steps=6,
            micro_batch_size=11, gradient_accumulation_steps=2, eval_every_steps=1,
            checkpoint_every_steps=checkpoint_every,
        ),
    )


def generation(root: Path, run_id: str, step: int) -> Path:
    return root / "checkpoints" / "phase01" / run_id / f"step_{step:06d}"


def compare(root: Path, path_a: str, path_b: str, step: int) -> None:
    a, b = (generation(root, run_id, step) for run_id in (path_a, path_b))
    for name in ("model", "optimizer"):
        assert (a / f"{name}.safetensors").read_bytes() == (b / f"{name}.safetensors").read_bytes(), name
    lhs, rhs = (json.loads((directory / "state.json").read_text()) for directory in (a, b))
    for field in ("step", "epoch", "batch_cursor", "rng_states", "scheduler", "optimizer",
                  "micro_batch_count", "samples_processed", "oom_recoveries"):
        assert lhs[field] == rhs[field], field


@pytest.mark.parametrize("stage", ["load", "forward", "backward", "accumulate", "optimizer", "scheduler", "publish"])
def test_interrupted_step_replays_exactly(stage: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = config(checkpoint_every=2)
    RudraTrainingEngine(cfg, tmp_path).run(run_id="reference")

    def wrap(original, at: int, condition=lambda *args, **kwargs: True):
        calls = 0

        def failure(*args, **kwargs):
            nonlocal calls
            value = original(*args, **kwargs)
            if condition(*args, **kwargs):
                calls += 1
                if calls == at:
                    raise KeyboardInterrupt
            return value

        return failure

    injector = None
    with monkeypatch.context() as patch:
        if stage == "load":
            original = StreamingBatchProvider.iter_accumulation_windows

            def load(provider):
                if provider.sampler.cursor == 22:
                    next(original(provider))
                    raise KeyboardInterrupt
                return original(provider)

            patch.setattr(StreamingBatchProvider, "iter_accumulation_windows", load)
        elif stage == "forward":
            patch.setattr(ExperimentalMLP, "forward", wrap(ExperimentalMLP.forward, 3, lambda model, _: model.training))
        elif stage == "backward":
            patch.setattr(torch.Tensor, "backward", wrap(torch.Tensor.backward, 3))
        elif stage == "accumulate":
            def injector(step, index):
                if (step, index) == (2, 1):
                    raise KeyboardInterrupt
        elif stage == "optimizer":
            patch.setattr(torch.optim.AdamW, "step", wrap(torch.optim.AdamW.step, 2))
        elif stage == "scheduler":
            patch.setattr(torch.optim.lr_scheduler.LambdaLR, "step", wrap(torch.optim.lr_scheduler.LambdaLR.step, 3))
        else:
            patch.setattr(
                training_checkpoint, "atomic_write_json",
                wrap(training_checkpoint.atomic_write_json, 1, lambda path, value: (
                    path.name == "latest.json" and value["step"] == 2
                )),
            )
        interrupted = RudraTrainingEngine(cfg, tmp_path, oom_injector=injector).run(run_id="interrupted")

    step = 2 if stage == "publish" else 1
    assert interrupted["status"] == "INTERRUPTED"
    assert interrupted["steps_completed"] == interrupted["last_checkpoint_step"] == step
    assert RudraTrainingEngine(cfg, tmp_path).run(resume_from_run_id="interrupted")["status"] == "COMPLETED"
    compare(tmp_path, "reference", "interrupted", 6)


def test_latest_pointer_can_lag_the_published_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    atomic_write = training_checkpoint.atomic_write_json

    def interrupted_write(path, value):
        if path.name == "latest.json" and value["step"] == 2:
            raise KeyboardInterrupt
        atomic_write(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(training_checkpoint, "atomic_write_json", interrupted_write)
        RudraTrainingEngine(config(checkpoint_every=2), tmp_path).run(run_id="pointer")
    directory = generation(tmp_path, "pointer", 2).parent
    assert json.loads((directory / "latest.json").read_text())["step"] == 0
    matched, _, note = training_checkpoint.resolve_latest_verified_generation(directory)
    assert matched.name == "step_000002"
    assert note


def test_oom_after_optimizer_mutation_replays_with_odd_batch_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = config()

    def early_oom(step, index):
        if (step, index) == (2, 1) and not early_oom.triggered:
            early_oom.triggered = True
            raise torch.cuda.OutOfMemoryError("simulated before optimizer")

    early_oom.triggered = False
    RudraTrainingEngine(cfg, tmp_path, oom_injector=early_oom).run(run_id="early")
    original = torch.optim.AdamW.step
    calls = 0

    def late_oom(optimizer, *args, **kwargs):
        nonlocal calls
        result = original(optimizer, *args, **kwargs)
        calls += 1
        if calls == 2:
            random.random()
            np.random.random()
            torch.rand(1)
            raise torch.cuda.OutOfMemoryError("simulated after optimizer")
        return result

    monkeypatch.setattr(torch.optim.AdamW, "step", late_oom)
    summary = RudraTrainingEngine(cfg, tmp_path).run(run_id="late")
    assert summary["oom_recoveries"] == 1
    assert summary["samples_processed"] == 111
    assert summary["final_micro_batch_size"] == 5
    compare(tmp_path, "early", "late", 6)


@pytest.mark.parametrize("fault", ["features", "loss", "gradient", "norm", "parameters", "optimizer_state"])
def test_nonfinite_updates_rejected(fault: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class FaultModel(ExperimentalMLP):
        def forward(self, x):
            result = super().forward(x)
            if not self.training:
                return result
            if fault == "loss":
                return result * float("nan")
            if fault in {"gradient", "norm"}:
                scale = float("inf") if fault == "gradient" else 1e30
                result.register_hook(lambda grad: grad * scale)
            return result

    engine = RudraTrainingEngine(config(), tmp_path)
    monkeypatch.setattr(type(engine.task), "build_model", lambda self, spec: FaultModel(spec))
    if fault == "features":
        original = StreamingBatchProvider.iter_accumulation_windows

        def windows(provider):
            for window in original(provider):
                window[0].features[0, 0] = float("nan")
                yield window

        monkeypatch.setattr(StreamingBatchProvider, "iter_accumulation_windows", windows)
    if fault in {"parameters", "optimizer_state"}:
        update = torch.optim.AdamW.step

        def step(optimizer, *args, **kwargs):
            result = update(optimizer, *args, **kwargs)
            param = optimizer.param_groups[0]["params"][0]
            tensor = param if fault == "parameters" else optimizer.state[param]["exp_avg"]
            with torch.no_grad():
                tensor.flatten()[0] = float("inf")
            return result

        monkeypatch.setattr(torch.optim.AdamW, "step", step)
    with pytest.raises(RuntimeError, match="(?i)non-finite"):
        engine.run(run_id=fault)
    assert not generation(tmp_path, fault, 1).exists()
    assert training_checkpoint.verify_generation_directory(generation(tmp_path, fault, 0))["status"] == "PASS"


def test_resume_rejects_changed_sample_beyond_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from indian_ai_lab.data import synthetic

    cfg = config()
    RudraTrainingEngine(cfg, tmp_path).run(run_id="fingerprint", stop_after_steps=1)
    sample = synthetic._sample_split

    def resample(*args, **kwargs):
        x, y = sample(*args, **kwargs)
        if len(x) > 65:
            x[65, 0] += 1
        return x, y

    monkeypatch.setattr(synthetic, "_sample_split", resample)
    with pytest.raises(RuntimeError, match="fingerprint mismatch"):
        RudraTrainingEngine(cfg, tmp_path).run(resume_from_run_id="fingerprint")


def test_resume_republishes_across_corrupt_generation(tmp_path: Path) -> None:
    cfg = config(checkpoint_every=2)
    engine = RudraTrainingEngine(cfg, tmp_path)
    engine.run(run_id="reference")
    engine.run(run_id="corrupt", stop_after_steps=4)
    corrupt = generation(tmp_path, "corrupt", 4) / "model.safetensors"
    corrupt.write_bytes(b"damaged")
    result = engine.run(resume_from_run_id="corrupt")
    assert result["resumed_from_generation"] == "step_000002"
    assert corrupt.read_bytes() == b"damaged"
    assert len(list(corrupt.parent.parent.glob("step_000004_recovery_*"))) == 1
    compare(tmp_path, "reference", "corrupt", 6)


def assert_fresh_process_resume(tmp_path: Path, device: str) -> None:
    environment = {**os.environ, "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}
    for mode in ("continuous", "partial", "resume"):
        worker = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), str(tmp_path), device, mode],
            env=environment, capture_output=True, text=True, timeout=120,
        )
        assert worker.returncode == 0, worker.stderr
    for step in (5, 6):
        compare(tmp_path, "continuous", "partial", step)
    for checkpoint_step in (5, 6):
        names = (f"continuous_{checkpoint_step}.json", f"resume_{checkpoint_step}.json")
        assert (tmp_path / names[0]).read_bytes() == (tmp_path / names[1]).read_bytes()


def test_fresh_process_cpu_dropout(tmp_path: Path) -> None:
    assert_fresh_process_resume(tmp_path, "cpu")


@pytest.mark.cuda
def test_fresh_process_cuda_dropout(tmp_path: Path) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    assert_fresh_process_resume(tmp_path, "cuda")


if __name__ == "__main__":
    from indian_ai_lab.training.callbacks import TrainingCallback

    root, device, mode = sys.argv[1:]

    class SaveValidation(TrainingCallback):
        def on_eval_end(self, evaluation):
            if evaluation["step"] >= 5:
                path = Path(root) / f"{mode}_{evaluation['step']}.json"
                path.write_text(json.dumps(evaluation["validation_metrics"], sort_keys=True), encoding="utf-8")

    engine = RudraTrainingEngine(config(device), Path(root), callbacks=[SaveValidation()])
    if mode == "resume":
        engine.run(resume_from_run_id="partial")
    else:
        engine.run(run_id=mode, stop_after_steps=3 if mode == "partial" else None)
