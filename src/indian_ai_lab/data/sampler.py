"""Deterministic epoch sampler with explicit cursor and exact state restoration."""

from __future__ import annotations

from typing import Any

import torch


class DeterministicEpochSampler:
    """Deterministic per-epoch permutation sampler with explicit epoch and cursor state."""

    def __init__(self, num_samples: int, seed: int) -> None:
        if num_samples <= 0:
            raise ValueError(f"num_samples must be positive, got {num_samples}")
        self.num_samples = int(num_samples)
        self.seed = int(seed)
        self.epoch = 0
        self.cursor = 0
        self._order: list[int] = self._generate_order(self.epoch)

    def _generate_order(self, epoch: int) -> list[int]:
        gen = torch.Generator(device="cpu").manual_seed(self.seed + epoch * 1009)
        return torch.randperm(self.num_samples, generator=gen).tolist()

    def start_epoch(self, epoch: int) -> None:
        """Initialize sample ordering for a specific epoch starting at cursor 0."""
        self.epoch = int(epoch)
        self.cursor = 0
        self._order = self._generate_order(self.epoch)

    def remaining_in_epoch(self) -> int:
        return max(0, self.num_samples - self.cursor)

    def next_indices(self, count: int) -> list[int]:
        """Return up to `count` sample indices from the current epoch and advance cursor."""
        if count <= 0:
            raise ValueError(f"count must be positive, got {count}")
        end = min(self.cursor + count, self.num_samples)
        batch = self._order[self.cursor : end]
        self.cursor = end
        return batch

    def peek_epoch_order(self) -> list[int]:
        return list(self._order)

    def state_dict(self) -> dict[str, Any]:
        return {
            "num_samples": self.num_samples,
            "seed": self.seed,
            "epoch": self.epoch,
            "cursor": self.cursor,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if int(state["num_samples"]) != self.num_samples:
            raise ValueError(
                f"Sampler num_samples mismatch: expected {self.num_samples}, got {state['num_samples']}"
            )
        if int(state["seed"]) != self.seed:
            raise ValueError(
                f"Sampler seed mismatch: expected {self.seed}, got {state['seed']}"
            )
        self.epoch = int(state["epoch"])
        self.cursor = int(state["cursor"])
        if self.cursor < 0 or self.cursor > self.num_samples:
            raise ValueError(f"Invalid sampler cursor {self.cursor} for {self.num_samples} samples.")
        self._order = self._generate_order(self.epoch)
