"""Callback hook interfaces for monitoring, metrics logging, and checkpointing."""

from __future__ import annotations

from typing import Any


class TrainingCallback:
    """Base callback interface invoked at deterministic training engine boundaries."""

    def on_run_start(self, context: dict[str, Any]) -> None:
        pass

    def on_step_end(self, record: dict[str, Any]) -> None:
        pass

    def on_eval_end(self, record: dict[str, Any]) -> None:
        pass

    def on_checkpoint(self, ckpt_info: dict[str, Any]) -> None:
        pass

    def on_state_change(self, state: str, detail: str = "") -> None:
        pass

    def on_run_end(self, summary: dict[str, Any]) -> None:
        pass
