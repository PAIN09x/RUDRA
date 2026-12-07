"""Normal CLI paths and fresh-process checkpoint continuation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from indian_ai_lab.storage.training_checkpoint import verify_generation_directory


def model_cli(root, *args):
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "indian_ai_lab.cli", "model", *map(str, args),
         "--project-root", str(root)],
        capture_output=True, encoding="utf-8", timeout=60,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def compare_checkpoints(a, b):
    a_info, b_info = verify_generation_directory(a), verify_generation_directory(b)
    assert a_info["state"] == b_info["state"]
    for name in ("model.safetensors", "optimizer.safetensors"):
        tensors_a = load_file(a / name)
        tensors_b = load_file(b / name)
        assert set(tensors_a) == set(tensors_b)
        assert all(torch.equal(tensor, tensors_b[key]) for key, tensor in tensors_a.items())


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=[
        pytest.mark.cuda, pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires real CUDA"),
    ]),
])
def test_decoder_cli_fresh_process_resume(tmp_path, device):
    source = tmp_path / "artifacts"
    spec = model_cli(
        tmp_path, "init", "--output", source, "--device", device, "--preset", "debug",
        "--steps", 3, "--dropout", 0.1, "--context", 9,
    )
    config = source / "config.json"
    assert model_cli(tmp_path, "inspect", "--config", config)["parameter_count"] == spec["parameter_count"]
    full = model_cli(tmp_path, "train", "--config", config, "--run-id", "full", "--json-only")
    partial = model_cli(
        tmp_path, "train", "--config", config, "--run-id", "split", "--stop-after-steps", 1, "--json-only",
    )
    assert partial["steps_completed"] == 1
    resumed = model_cli(tmp_path, "resume", "--run-id", "split", "--json-only")
    assert full["probe"]["valid_targets"] > 0
    assert full["device_used"].split(":")[0] == device
    assert full["steps_completed"] == resumed["steps_completed"] == 3
    assert full["valid_tokens_processed"] == resumed["valid_tokens_processed"]
    checkpoint = Path(full["checkpoint"])
    resume_checkpoint = Path(resumed["checkpoint"])
    compare_checkpoints(checkpoint.parent / "step_000002", resume_checkpoint.parent / "step_000002")
    compare_checkpoints(checkpoint, resume_checkpoint)
    if device == "cpu":
        test = model_cli(tmp_path, "evaluate", "--config", config, "--checkpoint", checkpoint, "--split", "test")
        assert test["valid_tokens"] > 0 and test["perplexity"] > 0
        kwargs = [
            "generate", "--checkpoint", checkpoint, "--tokenizer", source / "tokenizer.json", "--prompt", "નદી",
            "--max-new-tokens", 4, "--temperature", 0.8, "--top-k", 8, "--seed", 5,
        ]
        generated = model_cli(tmp_path, *kwargs)
        assert generated == model_cli(tmp_path, *kwargs)
        assert 1 <= len(generated["token_ids"]) <= 4
        assert generated["checkpoint_step"] == 3
