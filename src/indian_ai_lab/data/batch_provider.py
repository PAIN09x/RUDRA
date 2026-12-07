"""Streaming-compatible micro-batch provider supporting unequal and partial windows."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from indian_ai_lab.data.sampler import DeterministicEpochSampler


@dataclass(frozen=True)
class MicroBatch:
    """One micro-batch paired with exact accumulation-window sample accounting."""

    features: torch.Tensor
    targets: torch.Tensor
    num_samples: int
    window_total_samples: int
    is_window_end: bool
    epoch: int
    cursor_after: int


class BatchProvider(Protocol):
    """Replayable accumulation windows with a checkpointable cursor."""

    @property
    def sampler(self) -> DeterministicEpochSampler: ...

    @property
    def micro_batch_size(self) -> int: ...

    @property
    def accumulation_steps(self) -> int: ...

    @property
    def effective_batch_size(self) -> int: ...

    def reconfigure_batching(
        self, micro_batch_size: int, accumulation_steps: int, *, effective_batch_size: int | None = None,
    ) -> None: ...

    def iter_accumulation_windows(self) -> Iterator[list[MicroBatch]]: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: dict[str, Any]) -> None: ...


class StreamingBatchProvider:
    """Yields micro-batches grouped into optimizer-step accumulation windows.

    Correctly computes `window_total_samples` before yielding the window so
    partial final epoch windows or dynamically resized micro-batches (e.g., after OOM
    recovery) receive exact sample-weighted gradient scaling.
    """

    def __init__(
        self,
        features: torch.Tensor,
        targets: torch.Tensor,
        sampler: DeterministicEpochSampler,
        micro_batch_size: int,
        accumulation_steps: int,
        num_workers: int = 0,
    ) -> None:
        if features.shape[0] != targets.shape[0]:
            raise ValueError("features and targets must have matching sample count.")
        if micro_batch_size <= 0 or accumulation_steps <= 0:
            raise ValueError("micro_batch_size and accumulation_steps must be positive.")
        if num_workers != 0:
            raise ValueError("Phase 01 defaults Windows data loading to num_workers=0.")

        self.features = features
        self.targets = targets
        self.sampler = sampler
        self.micro_batch_size = int(micro_batch_size)
        self.accumulation_steps = int(accumulation_steps)
        self.effective_batch_size = self.micro_batch_size * self.accumulation_steps
        self.num_workers = int(num_workers)

    def reconfigure_batching(
        self, micro_batch_size: int, accumulation_steps: int, *, effective_batch_size: int | None = None
    ) -> None:
        """Update micro-batch size and accumulation steps safely (e.g., on OOM retry)."""
        if micro_batch_size <= 0 or accumulation_steps <= 0:
            raise ValueError("micro_batch_size and accumulation_steps must be positive.")
        capacity = micro_batch_size * accumulation_steps
        effective = capacity if effective_batch_size is None else effective_batch_size
        if type(effective) is not int or not 0 < effective <= capacity:
            raise ValueError("Effective batch size must be positive and within window capacity.")
        self.micro_batch_size = int(micro_batch_size)
        self.accumulation_steps = int(accumulation_steps)
        self.effective_batch_size = effective

    def iter_accumulation_windows(self) -> Iterator[list[MicroBatch]]:
        """Yield lists of MicroBatch objects forming one optimizer step window."""
        while self.sampler.remaining_in_epoch() > 0:
            window_indices: list[list[int]] = []
            remaining = min(self.effective_batch_size, self.sampler.remaining_in_epoch())
            while remaining:
                indices = self.sampler.next_indices(min(self.micro_batch_size, remaining))
                window_indices.append(indices)
                remaining -= len(indices)

            if not window_indices:
                break

            window_total = sum(len(chunk) for chunk in window_indices)
            micro_batches: list[MicroBatch] = []
            # Reconstruct cursor positions cleanly for exact visibility.
            cursor_end = self.sampler.cursor
            running_cursor = cursor_end - window_total
            for idx_pos, chunk in enumerate(window_indices):
                running_cursor += len(chunk)
                idx_tensor = torch.tensor(chunk, dtype=torch.long)
                micro_batches.append(
                    MicroBatch(
                        features=self.features[idx_tensor],
                        targets=self.targets[idx_tensor],
                        num_samples=len(chunk),
                        window_total_samples=window_total,
                        is_window_end=(idx_pos == len(window_indices) - 1),
                        epoch=self.sampler.epoch,
                        cursor_after=running_cursor,
                    )
                )
            yield micro_batches

    def state_dict(self) -> dict[str, Any]:
        return {
            "micro_batch_size": self.micro_batch_size,
            "accumulation_steps": self.accumulation_steps,
            "effective_batch_size": self.effective_batch_size,
            "sampler": self.sampler.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.reconfigure_batching(
            int(state["micro_batch_size"]), int(state["accumulation_steps"]),
            effective_batch_size=state.get("effective_batch_size"),
        )
        self.sampler.load_state_dict(state["sampler"])
