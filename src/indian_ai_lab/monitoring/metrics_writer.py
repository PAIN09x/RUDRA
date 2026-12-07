"""Structured JSONL metrics and lifecycle event writer inside runs/<RUN_ID>/."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from indian_ai_lab.training.callbacks import TrainingCallback


class MetricsWriterCallback(TrainingCallback):
    """Appends step metrics and lifecycle events to JSONL files."""

    def __init__(self) -> None:
        self.run_dir: Path | None = None

    def _append_jsonl(self, filename: str, payload: dict[str, Any]) -> None:
        if self.run_dir is None:
            return
        path = self.run_dir / filename
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload) + "\n")

    def on_run_start(self, context: dict[str, Any]) -> None:
        self.run_dir = Path(context["run_dir"])
        self._append_jsonl(
            "events.jsonl",
            {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "event": "run_start",
                "run_id": context["run_id"],
                "device": context["device"],
                "resumed_from": context.get("resumed_from"),
            },
        )

    def on_state_change(self, state: str, detail: str = "") -> None:
        self._append_jsonl(
            "events.jsonl",
            {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "event": "state_change",
                "state": state,
                "detail": detail,
            },
        )

    def on_eval_end(self, record: dict[str, Any]) -> None:
        self._append_jsonl(
            "events.jsonl",
            {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "event": "eval_end",
                **record,
            },
        )

    def on_checkpoint(self, ckpt_info: dict[str, Any]) -> None:
        self._append_jsonl(
            "events.jsonl",
            {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "event": "checkpoint_saved",
                "generation": ckpt_info.get("generation"),
                "step": ckpt_info.get("step"),
                "total_size_bytes": ckpt_info.get("total_size_bytes"),
            },
        )

    def on_step_end(self, record: dict[str, Any]) -> None:
        self._append_jsonl("metrics.jsonl", record)

    def on_run_end(self, summary: dict[str, Any]) -> None:
        self._append_jsonl(
            "events.jsonl",
            {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "event": "run_end",
                "status": summary.get("status"),
                "steps_completed": summary.get("steps_completed"),
                "runtime_seconds": summary.get("runtime_seconds"),
            },
        )
