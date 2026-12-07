"""Failure-injection tests for Phase 01 immutable checkpoint generations."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from indian_ai_lab.data.batch_provider import StreamingBatchProvider
from indian_ai_lab.data.sampler import DeterministicEpochSampler
from indian_ai_lab.storage.run_registry import initialize_run_dir
from indian_ai_lab.storage.training_checkpoint import (
    resolve_latest_verified_generation,
    restore_training_generation,
    save_training_generation,
    verify_generation_directory,
)
from indian_ai_lab.training.config import ModelSpec, TrainingSpec
from indian_ai_lab.training.engine import ExperimentalMLP
from indian_ai_lab.training.optimizer import build_optimizer
from indian_ai_lab.training.scheduler import build_scheduler


def _create_dummy_generation(tmp_path: Path, step: int = 10) -> tuple[Path, dict[str, object], str, ExperimentalMLP, torch.optim.AdamW, object]:
    m_spec = ModelSpec(input_dim=8, hidden_dims=(16,), num_classes=2)
    t_spec = TrainingSpec(device="cpu", micro_batch_size=8, gradient_accumulation_steps=1, max_epochs=2, max_steps=20, eval_every_steps=5, checkpoint_every_steps=5)
    model = ExperimentalMLP(m_spec)
    opt = build_optimizer(model, t_spec)
    sched = build_scheduler(opt, t_spec)

    x = torch.randn(16, 8)
    y = torch.randint(0, 2, (16,))
    opt.zero_grad()
    torch.nn.functional.cross_entropy(model(x), y).backward()
    opt.step()
    sched.step()

    sampler = DeterministicEpochSampler(16, seed=42)
    sampler.start_epoch(1)
    sampler.next_indices(8)
    provider = StreamingBatchProvider(x, y, sampler, micro_batch_size=8, accumulation_steps=1)

    run_ckpt_dir = tmp_path / "ckpt_run"
    fp = "abc123fingerprint"
    save_training_generation(
        run_ckpt_dir=run_ckpt_dir,
        model=model,
        optimizer=opt,
        scheduler=sched,
        device=torch.device("cpu"),
        step=step,
        epoch=1,
        micro_batch_count=1,
        samples_processed=8,
        batch_cursor=provider.state_dict(),
        dataset_fingerprint=fp,
        model_config=m_spec.to_dict(),
        training_config=t_spec.to_dict(),
        precision_mode="float32",
    )
    return run_ckpt_dir, m_spec.to_dict(), fp, model, opt, sched


def test_checkpoint_failure_injections_all_rejected(tmp_path: Path) -> None:
    run_ckpt_dir, m_cfg, fp, model, opt, sched = _create_dummy_generation(tmp_path, step=10)
    gen_dir = run_ckpt_dir / "step_000010"

    # 1. Incorrect checksum
    manifest_p = gen_dir / "manifest.json"
    orig_manifest = manifest_p.read_text(encoding="utf-8")
    tampered_m = json.loads(orig_manifest)
    tampered_m["files"]["model.safetensors"]["sha256"] = "0" * 64
    manifest_p.write_text(json.dumps(tampered_m), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256"):
        verify_generation_directory(gen_dir, m_cfg, fp)
    manifest_p.write_text(orig_manifest, encoding="utf-8")

    # 2. Missing model / optimizer file
    model_p = gen_dir / "model.safetensors"
    model_bytes = model_p.read_bytes()
    model_p.unlink()
    with pytest.raises(FileNotFoundError):
        verify_generation_directory(gen_dir, m_cfg, fp)
    model_p.write_bytes(model_bytes)

    opt_p = gen_dir / "optimizer.safetensors"
    opt_bytes = opt_p.read_bytes()
    opt_p.unlink()
    with pytest.raises(FileNotFoundError):
        verify_generation_directory(gen_dir, m_cfg, fp)
    opt_p.write_bytes(opt_bytes)

    # 3. Invalid JSON (manifest.json -> JSONDecodeError; state.json -> size/hash/JSON rejection)
    manifest_p.write_text("{broken json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        verify_generation_directory(gen_dir, m_cfg, fp)
    manifest_p.write_text(orig_manifest, encoding="utf-8")

    state_p = gen_dir / "state.json"
    orig_state = state_p.read_text(encoding="utf-8")
    state_p.write_text("{broken json", encoding="utf-8")
    with pytest.raises(ValueError, match="File size mismatch"):
        verify_generation_directory(gen_dir, m_cfg, fp)
    state_p.write_text(orig_state, encoding="utf-8")

    # 4. Incompatible model config & dataset fingerprint
    bad_cfg = dict(m_cfg)
    bad_cfg["input_dim"] = 99
    with pytest.raises(ValueError, match="Incompatible model_config"):
        verify_generation_directory(gen_dir, bad_cfg, fp)
    with pytest.raises(ValueError, match="Dataset fingerprint"):
        verify_generation_directory(gen_dir, m_cfg, "wrong_fp")

    # 5. Oversized checkpoint
    with pytest.raises(ValueError, match="exceeds limit"):
        verify_generation_directory(gen_dir, m_cfg, fp, max_total_bytes=64)

    # 6. Wrong tensor shape / dtype / NaN inside model.safetensors (with updated manifest hash to test deep check)
    orig_tensors = load_file(str(model_p))
    bad_tensors = {k: v.clone() for k, v in orig_tensors.items()}
    bad_tensors["net.0.weight"][0, 0] = float("nan")
    save_file(bad_tensors, str(model_p))
    from indian_ai_lab.storage.manifest import compute_sha256

    m2 = json.loads(orig_manifest)
    m2["files"]["model.safetensors"]["sha256"] = compute_sha256(model_p)
    m2["files"]["model.safetensors"]["size_bytes"] = model_p.stat().st_size
    manifest_p.write_text(json.dumps(m2), encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite"):
        verify_generation_directory(gen_dir, m_cfg, fp)

    # Restore valid model.safetensors + manifest, test wrong shape & dtype
    save_file({**orig_tensors, "net.0.weight": torch.zeros(1, 1)}, str(model_p))
    m3 = json.loads(orig_manifest)
    m3["files"]["model.safetensors"]["sha256"] = compute_sha256(model_p)
    m3["files"]["model.safetensors"]["size_bytes"] = model_p.stat().st_size
    manifest_p.write_text(json.dumps(m3), encoding="utf-8")
    with pytest.raises(ValueError, match="Wrong model tensor shape"):
        verify_generation_directory(gen_dir, m_cfg, fp)

    save_file({**orig_tensors, "net.0.weight": orig_tensors["net.0.weight"].to(torch.float16)}, str(model_p))
    m4 = json.loads(orig_manifest)
    m4["files"]["model.safetensors"]["sha256"] = compute_sha256(model_p)
    m4["files"]["model.safetensors"]["size_bytes"] = model_p.stat().st_size
    manifest_p.write_text(json.dumps(m4), encoding="utf-8")
    with pytest.raises(ValueError, match="Wrong model tensor dtype"):
        verify_generation_directory(gen_dir, m_cfg, fp)

    # Restore valid model & manifest, test unknown parameter mapping
    model_p.write_bytes(model_bytes)
    manifest_p.write_text(orig_manifest, encoding="utf-8")
    st_bad_map = json.loads(orig_state)
    st_bad_map["optimizer"]["param_mapping"][0]["param_name"] = "nonexistent.weight"
    state_p.write_text(json.dumps(st_bad_map), encoding="utf-8")
    m5 = json.loads(orig_manifest)
    m5["files"]["state.json"]["sha256"] = compute_sha256(state_p)
    m5["files"]["state.json"]["size_bytes"] = state_p.stat().st_size
    manifest_p.write_text(json.dumps(m5), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown parameter mapping"):
        restore_training_generation(gen_dir, model, opt, sched, torch.device("cpu"), m_cfg, fp)


def test_crash_before_publish_and_corrupted_latest_recovery(tmp_path: Path) -> None:
    run_ckpt_dir, m_cfg, fp, model, opt, sched = _create_dummy_generation(tmp_path, step=10)
    sampler = DeterministicEpochSampler(16, seed=42)
    sampler.start_epoch(1)
    provider = StreamingBatchProvider(torch.randn(16, 8), torch.randint(0, 2, (16,)), sampler, 8, 1)
    t_cfg = TrainingSpec(device="cpu", micro_batch_size=8, gradient_accumulation_steps=1, max_epochs=2, max_steps=20, eval_every_steps=5, checkpoint_every_steps=5).to_dict()

    # Crash before generation publication: step 20 must NOT exist, step 10 intact.
    with pytest.raises(RuntimeError, match="before checkpoint generation publication"):
        save_training_generation(
            run_ckpt_dir=run_ckpt_dir, model=model, optimizer=opt, scheduler=sched,
            device=torch.device("cpu"), step=20, epoch=1, micro_batch_count=2, samples_processed=16,
            batch_cursor=provider.state_dict(), dataset_fingerprint=fp,
            model_config=m_cfg, training_config=t_cfg, precision_mode="float32",
            simulate_crash_before_publish=True,
        )
    assert not (run_ckpt_dir / "step_000020").exists()

    # Crash before latest.json update: step 20 exists, latest still points to step 10.
    with pytest.raises(RuntimeError, match="before latest.json"):
        save_training_generation(
            run_ckpt_dir=run_ckpt_dir, model=model, optimizer=opt, scheduler=sched,
            device=torch.device("cpu"), step=20, epoch=1, micro_batch_count=2, samples_processed=16,
            batch_cursor=provider.state_dict(), dataset_fingerprint=fp,
            model_config=m_cfg, training_config=t_cfg, precision_mode="float32",
            simulate_crash_before_latest=True,
        )
    assert (run_ckpt_dir / "step_000020").is_dir()

    # Untrusted path traversal in latest.json falls back cleanly to verified generation.
    (run_ckpt_dir / "latest.json").write_text(json.dumps({"latest_generation": "../escape"}), encoding="utf-8")
    recovered_dir, info, note = resolve_latest_verified_generation(run_ckpt_dir, m_cfg, fp)
    assert recovered_dir.name == "step_000020"
    assert info["status"] == "PASS"
    assert note is not None

    # Corrupted latest.json + corrupted step 20 recovers to step 10!
    (run_ckpt_dir / "latest.json").write_text("{corrupt", encoding="utf-8")
    (run_ckpt_dir / "step_000020" / "model.safetensors").unlink()
    rec2, info2, _ = resolve_latest_verified_generation(run_ckpt_dir, m_cfg, fp)
    assert rec2.name == "step_000010"
    assert info2["status"] == "PASS"


def test_run_id_isolation_refuses_overwrite(tmp_path: Path) -> None:
    initialize_run_dir("run_unique_1", {"a": 1}, project_root=tmp_path)
    with pytest.raises(FileExistsError):
        initialize_run_dir("run_unique_1", {"a": 2}, project_root=tmp_path)
