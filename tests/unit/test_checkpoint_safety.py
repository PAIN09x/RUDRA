"""Unit tests for SafeTensors checkpoint safety, checksum verification, and tamper rejection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from indian_ai_lab.storage.checkpoint import (
    save_weights_checkpoint,
    verify_and_load_weights_checkpoint,
)
from indian_ai_lab.training.smoke_model import SmokeMLP


def test_checkpoint_save_reload_and_inference_parity(tmp_path: Path) -> None:
    torch.manual_seed(11)
    model = SmokeMLP(input_dim=16, hidden_dims=[32, 32], num_classes=4)
    ckpt_dir = tmp_path / "ckpt"

    saved = save_weights_checkpoint(
        model=model,
        checkpoint_dir=ckpt_dir,
        model_config=model.model_config,
        step=50,
        dataset_name="test_ds",
        dataset_seed=42,
    )
    assert Path(saved["weights_path"]).is_file()
    assert Path(saved["manifest_path"]).is_file()

    reloaded = SmokeMLP(input_dim=16, hidden_dims=[32, 32], num_classes=4)
    res = verify_and_load_weights_checkpoint(
        model=reloaded,
        checkpoint_dir=ckpt_dir,
        expected_model_config=reloaded.model_config,
    )
    assert res["status"] == "PASS"

    x = torch.randn(8, 16)
    model.eval()
    reloaded.eval()
    with torch.no_grad():
        assert torch.allclose(model(x), reloaded(x), atol=1e-7)


def test_checkpoint_rejects_checksum_mismatch(tmp_path: Path) -> None:
    model = SmokeMLP(input_dim=16, hidden_dims=[32], num_classes=4)
    ckpt_dir = tmp_path / "ckpt_tamper"
    save_weights_checkpoint(
        model=model,
        checkpoint_dir=ckpt_dir,
        model_config=model.model_config,
        step=10,
        dataset_name="test_ds",
        dataset_seed=1,
    )
    manifest_path = ckpt_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    target = SmokeMLP(input_dim=16, hidden_dims=[32], num_classes=4)
    with pytest.raises(ValueError, match="SHA-256"):
        verify_and_load_weights_checkpoint(target, ckpt_dir, target.model_config)


def test_checkpoint_rejects_invalid_shape_and_config(tmp_path: Path) -> None:
    model = SmokeMLP(input_dim=16, hidden_dims=[32], num_classes=4)
    ckpt_dir = tmp_path / "ckpt_shape"
    save_weights_checkpoint(
        model=model,
        checkpoint_dir=ckpt_dir,
        model_config=model.model_config,
        step=10,
        dataset_name="test_ds",
        dataset_seed=1,
    )

    wrong_model = SmokeMLP(input_dim=16, hidden_dims=[64], num_classes=4)
    with pytest.raises(ValueError, match="Incompatible model configuration"):
        verify_and_load_weights_checkpoint(wrong_model, ckpt_dir, wrong_model.model_config)

    # Also test shape mismatch directly even when config matches manifest.
    with pytest.raises(ValueError, match="Tensor shape mismatch"):
        verify_and_load_weights_checkpoint(wrong_model, ckpt_dir, model.model_config)


def test_checkpoint_rejects_nonfinite_weights_and_preserves_prior_good_checkpoint(
    tmp_path: Path,
) -> None:
    good = SmokeMLP(input_dim=16, hidden_dims=[32], num_classes=4)
    ckpt_dir = tmp_path / "ckpt_atomic"
    first = save_weights_checkpoint(
        model=good,
        checkpoint_dir=ckpt_dir,
        model_config=good.model_config,
        step=5,
        dataset_name="test_ds",
        dataset_seed=1,
    )

    corrupted = SmokeMLP(input_dim=16, hidden_dims=[32], num_classes=4)
    with torch.no_grad():
        corrupted.net[0].weight[0, 0] = float("nan")

    with pytest.raises(ValueError, match="Non-finite"):
        save_weights_checkpoint(
            model=corrupted,
            checkpoint_dir=ckpt_dir,
            model_config=corrupted.model_config,
            step=6,
            dataset_name="test_ds",
            dataset_seed=1,
        )

    # Prior valid checkpoint must remain intact.
    reloaded = SmokeMLP(input_dim=16, hidden_dims=[32], num_classes=4)
    verified = verify_and_load_weights_checkpoint(reloaded, ckpt_dir, reloaded.model_config)
    assert verified["sha256"] == first["sha256"]

    # Also verify tampered safetensors containing NaN is rejected on load.
    bad_dir = tmp_path / "ckpt_nan_file"
    bad_dir.mkdir()
    bad_state = {k: v.clone() for k, v in good.state_dict().items()}
    bad_state["net.0.weight"][0, 0] = float("inf")
    save_file(bad_state, str(bad_dir / "model.safetensors"))
    # Even if manifest matches hash, finite validation must reject it.
    save_weights_checkpoint(
        model=good,
        checkpoint_dir=tmp_path / "tmp_m",
        model_config=good.model_config,
        step=1,
        dataset_name="ds",
        dataset_seed=1,
    )
    from indian_ai_lab.storage.manifest import build_weight_manifest

    manifest = build_weight_manifest(
        weights_path=bad_dir / "model.safetensors",
        model_config=good.model_config,
        tensor_specs={k: {"shape": list(v.shape), "dtype": "float32"} for k, v in bad_state.items()},
        step=1,
        dataset_name="ds",
        dataset_seed=1,
    )
    (bad_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Non-finite"):
        verify_and_load_weights_checkpoint(reloaded, bad_dir, reloaded.model_config)
