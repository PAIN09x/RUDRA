"""Explicit lifecycle states and progress counters for the RUDRA training engine."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class TrainingState(StrEnum):
    """Explicit lifecycle states displayed in the RUDRA monitor and event logs."""

    INITIALIZING = "INITIALIZING"
    RUNNING = "RUNNING"
    VALIDATING = "VALIDATING"
    CHECKPOINTING = "CHECKPOINTING"
    STOPPING = "STOPPING"
    INTERRUPTED = "INTERRUPTED"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass
class RunProgress:
    """Mutable step, epoch, micro-batch, and recovery counters for a training run."""

    step: int = 0
    epoch: int = 0
    micro_batch_count: int = 0
    samples_processed: int = 0
    last_checkpoint_step: int | None = None
    last_checkpoint_generation: str | None = None
    oom_recoveries: int = 0
    state: TrainingState = TrainingState.INITIALIZING
