"""Unit tests for package imports, configuration validation, and safe path rules."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

import indian_ai_lab
from indian_ai_lab.utils.validation import (
    ensure_within_project,
    get_project_root,
    load_json_config,
    validate_finite_tensors,
    validate_positive_int,
)


def test_package_imports_and_metadata() -> None:
    assert indian_ai_lab.__version__ == "0.2.0"
    assert indian_ai_lab.__phase__ == "Phase 01"
    assert indian_ai_lab.__team__ == "TEAM HIND"
    assert indian_ai_lab.__platform__ == "RUDRA"


def test_project_configs_are_valid_json() -> None:
    root = get_project_root()
    hw_cfg = load_json_config(root / "configs" / "hardware_limits.json")
    train_cfg = load_json_config(root / "configs" / "training_smoke.json")
    assert hw_cfg["profile_name"] == "workstation_gtx1650_8gb_ram"
    assert validate_positive_int(train_cfg["training"]["batch_size"], "batch_size") == 64


def test_config_validation_rejects_bad_inputs(tmp_path: Path) -> None:
    missing = tmp_path / "missing.json"
    with pytest.raises(FileNotFoundError):
        load_json_config(missing)

    bad_list = tmp_path / "list.json"
    bad_list.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
    with pytest.raises(ValueError):
        load_json_config(bad_list)

    with pytest.raises(ValueError):
        validate_positive_int(0, "steps")
    with pytest.raises(ValueError):
        validate_positive_int(True, "steps")


def test_validate_finite_tensors_rejects_nan_and_inf() -> None:
    validate_finite_tensors({"w": torch.tensor([1.0, -2.0])})
    with pytest.raises(ValueError):
        validate_finite_tensors({"w": torch.tensor([1.0, float("nan")])})
    with pytest.raises(ValueError):
        validate_finite_tensors({"w": torch.tensor([1.0, float("inf")])})


def test_ensure_within_project_blocks_traversal(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    inside = root / "reports" / "out.json"
    assert ensure_within_project(inside, project_root=root) == inside.resolve()
    outside = tmp_path / "other" / "secret.txt"
    with pytest.raises(PermissionError):
        ensure_within_project(outside, project_root=root)
