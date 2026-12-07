"""Trusted tasks, bounded numeric messages, and synchronous gradient aggregation."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any, Protocol

from indian_ai_lab.data_factory.config import digest, identifier

SCHEMA = 1
DECODER_TASK = "causal_decoder_fp32"
MAX_ROUNDS = 1000
MAX_WORKER_SAMPLES = 16_384
TASKS = {
    "linear_fp64": ("weight", "bias"),
    "torch_mlp_fp32": tuple(f"parameter_{i}" for i in range(7)),
}
BATCH_PLANS = {
    "linear_fp64": ((8192, 8192), (12288, 6144), (6144, 1025)),
    "torch_mlp_fp32": ((16, 16), (20, 8), (7, 3)),
}


def integer(value: Any, low: int, high: int) -> int:
    if type(value) is not int or not low <= value <= high:
        raise ValueError("Integer field is outside its contract")
    return value


def scalar(value: Any, limit: float = 1e6) -> float:
    if type(value) not in {float, int} or not -limit <= value <= limit:
        raise ValueError("Invalid or nonfinite scalar")
    return float(value)


def vector(value: Any, width: int) -> list[float]:
    if not isinstance(value, list) or len(value) != width:
        raise ValueError("Wrong parameter shape")
    return [scalar(item) for item in value]


@dataclass(frozen=True)
class RunConfig:
    cluster_id: str
    run_id: str
    task: str
    rounds: int
    seed: int = 101
    schema_version: int = SCHEMA

    def __post_init__(self) -> None:
        identifier(self.cluster_id)
        identifier(self.run_id)
        if not isinstance(self.task, str) or self.task not in TASKS:
            raise ValueError("Task must be a registered local implementation")
        integer(self.rounds, 1, MAX_ROUNDS)
        integer(self.seed, 0, 2**32 - 1)
        integer(self.schema_version, SCHEMA, SCHEMA)

    @property
    def names(self) -> tuple[str, ...]:
        return TASKS[self.task]

    @property
    def identity(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id, "run_id": self.run_id, "model_id": self.task,
            "architecture_fingerprint": digest([self.task, SCHEMA, self.names]),
            "dataset_fingerprint": digest(["deterministic_regression_rows_v1", self.seed, self.task, BATCH_PLANS[self.task]]),
            "tokenizer_fingerprint": None,
        }

    @property
    def settings(self) -> dict[str, Any]:
        return asdict(self)

    def initial_state(self) -> dict[str, Any]:
        rng = random.Random(self.seed)
        return {
            "parameters": [rng.uniform(-0.15, 0.15) for _ in self.names],
            "momentum": [0.0] * len(self.names), "step": 0, "cursor": 0,
            "next_learning_rate": learning_rate(0), "data_seed": self.seed,
        }

    def ranges(self, round_number: int) -> list[tuple[int, int]]:
        """Partition a fixed stream into two disjoint ranges, including a partial batch."""
        plans = BATCH_PLANS[self.task]
        turn = round_number - 1
        cycles, remaining = divmod(turn, len(plans))
        start = cycles * sum(map(sum, plans)) + sum(map(sum, plans[:remaining]))
        left, right = plans[remaining]
        return [(start, left), (start + left, right)]


def sample(seed: int, index: int) -> tuple[float, float]:
    x = ((index * 37 + seed) % 257 - 128) / 128
    return x, 0.75 * x - 0.2 + ((index * 13 + seed) % 19 - 9) / 512


def compute(config: RunConfig, parameters: list[float], start: int, count: int) -> tuple[list[float], float]:
    if config.task == "torch_mlp_fp32":
        return torch_compute(config.seed, parameters, start, count)
    errors = []
    slopes = []
    for index in range(start, start + count):
        x, target = sample(config.seed, index)
        error = parameters[0] * x + parameters[1] - target
        errors.append(error)
        slopes.append(error * x)
    return [math.fsum(slopes), math.fsum(errors)], 0.5 * math.fsum(error * error for error in errors)


def torch_compute(seed: int, parameters: list[float], start: int, count: int) -> tuple[list[float], float]:
    import torch
    from torch.nn.functional import linear

    rows = [sample(seed, index) for index in range(start, start + count)]
    inputs, targets = torch.tensor(rows, dtype=torch.float32).unbind(dim=1)
    weights = torch.tensor(parameters, dtype=torch.float32, requires_grad=True)
    hidden = torch.tanh(linear(inputs[:, None], weights[:2].reshape(2, 1), weights[2:4]))
    outputs = linear(hidden, weights[4:6].reshape(1, 2), weights[6:]).squeeze(1)
    loss = 0.5 * (outputs - targets).square().sum()
    gradient, = torch.autograd.grad(loss, weights)
    return gradient.tolist(), float(loss.detach())


@dataclass(frozen=True)
class Contribution:
    names: tuple[str, ...]
    gradient_sum: list[float]
    loss_sum: float
    count: int

    @classmethod
    def parse(cls, body: dict[str, Any], config: RunConfig, count: int) -> Contribution:
        if body["names"] != list(config.names) or integer(body["count"], 1, MAX_WORKER_SAMPLES) != count:
            raise ValueError("Gradient parameters or valid sample count do not match the assignment")
        loss = scalar(body["loss_sum"])
        if loss < 0:
            raise ValueError("Loss sum must be nonnegative")
        return cls(config.names, vector(body["gradient_sum"], len(config.names)), loss, count)


class AggregationStrategy(Protocol):
    strategy_id: str

    def aggregate(self, contributions: Sequence[Contribution]) -> tuple[list[float], float, int]: ...


class SampleWeighted:
    """Workers submit sums. Divide once by the total valid count in fixed slot order."""

    strategy_id = "sample_weighted_sum_v1"

    def aggregate(self, contributions: Sequence[Contribution]) -> tuple[list[float], float, int]:
        if not contributions:
            raise ValueError("Zero-total-weight round")
        names = contributions[0].names
        for item in contributions:
            if item.names != names:
                raise ValueError("Incompatible gradient names")
            vector(item.gradient_sum, len(names))
            integer(item.count, 1, MAX_WORKER_SAMPLES)
            scalar(item.loss_sum)
        total = sum(item.count for item in contributions)
        gradient = [math.fsum(item.gradient_sum[i] for item in contributions) / total for i in range(len(names))]
        return gradient, math.fsum(item.loss_sum for item in contributions) / total, total


AGGREGATION: AggregationStrategy = SampleWeighted()


def learning_rate(step: int) -> float:
    return 0.15 / (1 + step / 40)


def optimizer_step(state: dict[str, Any], gradient: list[float], count: int) -> dict[str, Any]:
    # Clip the global gradient after aggregation, then update once with momentum SGD.
    norms = math.sqrt(math.fsum(component * component for component in gradient))
    clip = 1.0 / max(1.0, norms)
    momentum = [
        0.65 * prior + component * clip for prior, component in zip(state["momentum"], gradient, strict=True)
    ]
    step = state["step"] + 1
    return {
        "parameters": [
            parameter - state["next_learning_rate"] * velocity
            for parameter, velocity in zip(state["parameters"], momentum, strict=True)
        ],
        "momentum": momentum, "step": step, "cursor": state["cursor"] + count,
        "next_learning_rate": learning_rate(step), "data_seed": state["data_seed"],
    }


def validate_state(state: Any, config: RunConfig, step: int) -> None:
    if not isinstance(state, dict) or set(state) != set(config.initial_state()):
        raise ValueError("Invalid training state fields")
    vector(state["parameters"], len(config.names))
    vector(state["momentum"], len(config.names))
    integer(state["step"], step, step)
    integer(state["data_seed"], config.seed, config.seed)
    integer(state["cursor"], 0, 2 * MAX_ROUNDS * MAX_WORKER_SAMPLES)
    start, _ = config.ranges(step + 1)[0]
    if state["cursor"] != start or scalar(state["next_learning_rate"]) != learning_rate(step):
        raise ValueError("Checkpoint scheduler or data cursor is inconsistent")


def reference(config: RunConfig) -> tuple[dict[str, Any], list[list[float]]]:
    """Evaluate each complete batch in one process with one optimizer and scheduler."""
    state = config.initial_state()
    gradients = []
    for step in range(1, config.rounds + 1):
        ranges = config.ranges(step)
        start = ranges[0][0]
        count = sum(item[1] for item in ranges)
        partial, _ = compute(config, state["parameters"], start, count)
        gradient = [component / count for component in partial]
        gradients.append(gradient)
        state = optimizer_step(state, gradient, count)
    return state, gradients
