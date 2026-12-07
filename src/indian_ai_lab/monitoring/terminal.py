"""Lightweight terminal monitor displaying TEAM HIND / RUDRA live training telemetry."""

from __future__ import annotations

from typing import Any

from indian_ai_lab.training.callbacks import TrainingCallback


class TerminalMonitorCallback(TrainingCallback):
    """Readable, low-overhead terminal monitor for Phase 01 local training."""

    def __init__(self, print_every_steps: int = 10, quiet: bool = False) -> None:
        self.print_every_steps = max(1, int(print_every_steps))
        self.quiet = bool(quiet)
        self.current_state = "INITIALIZING"
        self.last_checkpoint = "none"
        self.max_steps = 0

    def on_state_change(self, state: str, detail: str = "") -> None:
        self.current_state = state

    def on_run_start(self, context: dict[str, Any]) -> None:
        self.max_steps = int(context.get("max_steps", 0))
        self.last_checkpoint = str(context.get("resumed_from") or "none")
        if self.quiet:
            return
        print("=" * 76)
        print("TEAM HIND")
        print("RUDRA — Local Training Engine (Built in India. Powered by its people.)")
        print("=" * 76)
        print(
            f"Run ID    : {context['run_id']} | Model: {context['model_type']} "
            f"({context['parameter_count']:,} params)"
        )
        print(
            f"Device    : {context['device']} ({context['precision']}) | "
            f"Resumed: {context.get('resumed_from') or 'fresh-start'}"
        )
        warnings = context.get("preflight_warnings") or []
        if warnings:
            print(f"Warnings  : {', '.join(warnings)}")
        print("-" * 76)

    def on_checkpoint(self, ckpt_info: dict[str, Any]) -> None:
        self.last_checkpoint = str(ckpt_info.get("generation", "unknown"))
        if not self.quiet:
            print(
                f"[CHECKPOINT] Saved {self.last_checkpoint} "
                f"({ckpt_info.get('total_size_bytes', 0):,} bytes) | state={self.current_state}"
            )

    def on_step_end(self, record: dict[str, Any]) -> None:
        if self.quiet:
            return
        step = int(record["step"])
        if step != 1 and step % self.print_every_steps != 0 and step != self.max_steps:
            return
        res = record["resources"]
        vram_free = res.get("vram_free_mb", "n/a")
        peak_vram = res.get("peak_vram_allocated_mb")
        temp = res.get("gpu_temperature_c", "n/a")
        vram_str = (
            f"VRAM free={vram_free}MiB peak={peak_vram}MiB temp={temp}C"
            if peak_vram is not None
            else "CPU-mode"
        )
        throughput = (
            f"{record['tokens_per_sec']:>7.1f} tok/s" if "tokens_per_sec" in record
            else f"{record['samples_per_sec']:>7.1f} samp/s"
        )
        print(
            f"[{self.current_state:<10}] Step {step:>4}/{self.max_steps:<4} | "
            f"Ep {record['epoch']:>2} | MB {record['micro_batches']:>4} | "
            f"Loss {record['train_loss']:.4f} | Val {record['val_loss']:.4f} | "
            f"LR {record['learning_rate']:.5f} | {throughput} | "
            f"RAM {res['system_ram_percent_used']}% | {vram_str} | "
            f"Ckpt {self.last_checkpoint} | {record['elapsed_seconds']:.1f}s"
        )

    def on_run_end(self, summary: dict[str, Any]) -> None:
        if self.quiet:
            return
        print("-" * 76)
        count_label = "Valid tokens" if "valid_tokens_processed" in summary else "Samples"
        print(
            f"State: {summary['status']} | Steps: {summary['steps_completed']} | "
            f"{count_label}: {summary['samples_processed']} | Time: {summary['runtime_seconds']}s"
        )
        for label, field in (("Final Val", "final_val"), ("Final Test", "final_test")):
            metrics = summary[field]
            if metrics:
                print(f"{label}: " + " ".join(f"{name}={value}" for name, value in metrics.items()))
        print(f"Last Verified Checkpoint: {summary.get('last_checkpoint_generation')}")
        print("=" * 76)
