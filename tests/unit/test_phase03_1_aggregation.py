"""Verify weighted aggregation, checkpoint identity, and bounded payloads."""

from __future__ import annotations

from pathlib import Path

import pytest

from indian_ai_lab.data_factory.config import canonical, sha256
from indian_ai_lab.distributed.artifacts import (
    decode,
    generation,
    publish_generation,
    verified_pair,
    verify_generation,
)
from indian_ai_lab.distributed.training import (
    AGGREGATION,
    Contribution,
    RunConfig,
    compute,
    optimizer_step,
    reference,
)


@pytest.mark.parametrize("round_number", [1, 2, 3])
def test_partitioned_gradients_match_one_complete_batch(round_number: int) -> None:
    config = RunConfig("cluster", "run", "linear_fp64", 3)
    state = config.initial_state()
    ranges = config.ranges(round_number)
    parts = [Contribution(config.names, *compute(config, state["parameters"], start, count), count) for start, count in ranges]
    aggregate, loss, count = AGGREGATION.aggregate(parts)
    gradient, full_loss = compute(config, state["parameters"], ranges[0][0], count)
    assert aggregate == pytest.approx([value / count for value in gradient], abs=1e-14)
    assert loss == pytest.approx(full_loss / count, abs=1e-14)
    assert count == sum(size for _, size in ranges)
    assert ranges[0][0] + ranges[0][1] == ranges[1][0]


def test_optimizer_clips_aggregated_gradient_and_steps_once() -> None:
    config = RunConfig("cluster", "run", "linear_fp64", 1)
    state = config.initial_state()
    updated = optimizer_step(state, [3.0, 4.0], 512)
    assert updated["momentum"] == pytest.approx([0.6, 0.8])
    assert updated["parameters"] == pytest.approx([state["parameters"][0] - 0.09, state["parameters"][1] - 0.12])
    assert updated["step"] == 1
    assert updated["cursor"] == 512
    expected, _ = reference(config)
    assert updated["next_learning_rate"] == expected["next_learning_rate"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, "1", 2_000_000])
def test_reject_nonfinite_wrong_dtype_and_out_of_budget_gradients(value: object) -> None:
    config = RunConfig("cluster", "run", "linear_fp64", 1)
    with pytest.raises(ValueError):
        Contribution.parse({"names": list(config.names), "count": 1, "loss_sum": 0.0, "gradient_sum": [value, 0]}, config, 1)


def test_reject_invalid_shapes_counts_and_empty_aggregation() -> None:
    config = RunConfig("cluster", "run", "linear_fp64", 1)
    with pytest.raises(ValueError, match="Zero-total"):
        AGGREGATION.aggregate([])
    with pytest.raises(ValueError, match="shape"):
        Contribution.parse({"names": list(config.names), "count": 1, "loss_sum": 0.0, "gradient_sum": [1]}, config, 1)
    with pytest.raises(ValueError, match="count"):
        Contribution.parse({"names": list(config.names), "count": 2, "loss_sum": 0.0, "gradient_sum": [1, 1]}, config, 1)
    with pytest.raises(ValueError, match="count"):
        Contribution.parse({"names": ["weight", "wrong"], "count": 1, "loss_sum": 0.0, "gradient_sum": [1, 1]}, config, 1)


def test_json_duplicate_keys_and_checkpoint_identity(tmp_path: Path) -> None:
    config = RunConfig("cluster", "run", "linear_fp64", 1)
    with pytest.raises(ValueError, match="Duplicate"):
        decode(b'{"version":1,"version":2}')
    initial = config.initial_state()
    checksum, size = publish_generation(tmp_path, "host_a", config, initial, 1)
    raw, verified = verified_pair(tmp_path, "host_a", config, 0, checksum, size)
    assert verified["state"] == initial
    different = RunConfig("cluster", "another_run", "linear_fp64", 1)
    with pytest.raises(ValueError, match="incompatible"):
        verify_generation(raw, different, 0, checksum, size)
    modified = canonical({**decode(generation(config, initial, 1)), "state": {**initial, "cursor": 9}})
    with pytest.raises(ValueError, match="cursor"):
        verify_generation(modified, config, 0, sha256(modified), len(modified))
    (tmp_path / "replicas" / f"round_0000_{checksum}.json").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="replica"):
        verified_pair(tmp_path, "host_a", config, 0, checksum, size)
