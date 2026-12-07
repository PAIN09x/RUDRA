"""Modular local RUDRA training engine with exact accumulation, OOM recovery, and resume."""

from __future__ import annotations

import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn as nn

from indian_ai_lab.data.batch_provider import BatchProvider
from indian_ai_lab.hardware.device_manager import DeviceManager
from indian_ai_lab.hardware.memory_budget import (
    ResourceBudgetExceeded,
    check_resource_budget,
    is_cuda_oom_error,
)
from indian_ai_lab.hardware.resource_monitor import sample_resource_usage
from indian_ai_lab.storage.run_registry import (
    create_run_id,
    get_checkpoints_root,
    initialize_run_dir,
    load_run_details,
)
from indian_ai_lab.storage.state_serialization import capture_rng_state, restore_rng_state
from indian_ai_lab.storage.training_checkpoint import (
    resolve_latest_verified_generation,
    restore_training_generation,
    save_training_generation,
)
from indian_ai_lab.training.callbacks import TrainingCallback
from indian_ai_lab.training.config import ModelSpec, Phase01Config
from indian_ai_lab.training.optimizer import build_optimizer
from indian_ai_lab.training.scheduler import build_scheduler
from indian_ai_lab.training.state import RunProgress, TrainingState
from indian_ai_lab.training.task import ClassificationTask, TaskData, TrainingTask
from indian_ai_lab.utils.validation import (
    atomic_write_json,
    get_project_root,
    validate_finite_tensors,
)

if TYPE_CHECKING:
    from indian_ai_lab.training.language_model import LMRunConfig


class ExperimentalMLP(nn.Module):
    """Scratch-initialized MLP with optional dropout for Phase 01 engine verification."""

    def __init__(self, spec: ModelSpec) -> None:
        super().__init__()
        act_name = spec.activation.upper()
        if act_name == "GELU":
            act_cls: type[nn.Module] = nn.GELU
        elif act_name == "RELU":
            act_cls = nn.ReLU
        else:
            raise ValueError(f"Unsupported activation {spec.activation!r}")

        layers: list[nn.Module] = []
        in_dim = spec.input_dim
        for width in spec.hidden_dims:
            layers.append(nn.Linear(in_dim, width))
            layers.append(act_cls())
            if spec.dropout > 0.0:
                layers.append(nn.Dropout(p=spec.dropout))
            in_dim = width
        layers.append(nn.Linear(in_dim, spec.num_classes))

        self.net = nn.Sequential(*layers)
        self.spec = spec
        self._init_random_weights()

    def _init_random_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.kaiming_normal_(mod.weight, nonlinearity="relu")
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model_from_spec(spec: ModelSpec) -> nn.Module:
    """Instantiate a randomly initialized model from validated config."""
    return ExperimentalMLP(spec)


def seed_all_rngs(seed: int, device: torch.device) -> None:
    """Seed Python, NumPy, PyTorch CPU, and CUDA RNGs deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class StepBoundary:
    cursor: dict[str, Any]
    rng: dict[str, Any]
    epoch: int


@dataclass
class StepResult:
    samples: int
    loss_weight: int
    micro_batches: int
    loss: float
    accuracy: float | None
    grad_norm: float


class RudraTrainingEngine:
    """Reusable local training engine supporting deterministic accumulation, recovery, and resume."""

    def __init__(
        self,
        config: Phase01Config | LMRunConfig,
        project_root: Path | None = None,
        callbacks: list[TrainingCallback] | None = None,
        step_hook: Callable[[int], None] | None = None,
        oom_injector: Callable[[int, int], None] | None = None,
        task: TrainingTask | None = None,
        memory_estimate: dict[str, int] | None = None,
    ) -> None:
        self.config = config
        self.project_root = project_root or get_project_root()
        self.callbacks = callbacks or []
        self.step_hook = step_hook
        self.oom_injector = oom_injector
        self.task = task or ClassificationTask(build_model_from_spec)
        self.memory_estimate = memory_estimate

    def _update_window(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        batches: BatchProvider,
        dev_mgr: DeviceManager,
        epoch: int,
        before_update: Callable[[], None],
        next_step: int | None = None,
    ) -> StepResult:
        if batches.sampler.epoch != epoch:
            batches.sampler.start_epoch(epoch)
        window = next(batches.iter_accumulation_windows())
        weights = [self.task.weight(batch) for batch in window]
        weight = sum(weights)
        if weight <= 0 or min(weights) < 0:
            raise ValueError("The accumulation window requires positive loss weight.")

        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        correct: int | None = None
        for index, batch in enumerate(window):
            if next_step is not None and self.oom_injector is not None:
                self.oom_injector(next_step, index)
            features = batch.features.to(dev_mgr.device)
            targets = batch.targets.to(dev_mgr.device)
            validate_finite_tensors({"features": features, "targets": targets})
            if weights[index] == 0:
                continue
            loss, batch_correct = self.task.loss(model, features, targets)
            loss_value = float(loss.detach().item())
            if not math.isfinite(loss_value):
                raise ValueError("Non-finite training loss")
            (loss / weight).backward()
            loss_sum += loss_value
            if batch_correct is not None:
                correct = (correct or 0) + batch_correct

        gradients = {name: param.grad for name, param in model.named_parameters() if param.grad is not None}
        validate_finite_tensors(gradients)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(
            model.parameters(), self.config.training.max_grad_norm or float("inf"), error_if_nonfinite=True,
        ).item())

        before_update()
        optimizer.step()
        scheduler.step()
        validate_finite_tensors(model.state_dict())
        validate_finite_tensors({
            f"optimizer.{name}.{field}": value
            for name, param in model.named_parameters()
            for field, value in optimizer.state.get(param, {}).items()
            if isinstance(value, torch.Tensor)
        })
        dev_mgr.synchronize()

        return StepResult(
            window[0].window_total_samples, weight, len(window), round(loss_sum / weight, 6),
            None if correct is None else round(correct / weight, 6), grad_norm,
        )

    @staticmethod
    def _evaluate(
        task_data: TaskData, model: nn.Module, split: str, device: torch.device,
    ) -> dict[str, float]:
        rng = capture_rng_state(device)
        try:
            metrics = task_data.evaluate(model, split, device)
            if "loss" not in metrics or any(not math.isfinite(value) for value in metrics.values()):
                raise ValueError(f"Invalid {split} metrics")
            return metrics
        finally:
            restore_rng_state(rng, device)

    def _notify_state(self, state: TrainingState, detail: str = "") -> None:
        for cb in self.callbacks:
            cb.on_state_change(state.value, detail)

    def _run_preflight(self, dev_mgr: DeviceManager) -> tuple[dict[str, Any], list[str]]:
        snap = sample_resource_usage(dev_mgr.device, target_path=self.project_root)
        warnings = check_resource_budget(snap, self.config.resources, dev_mgr.device.type)
        if self.memory_estimate is not None:
            budget = self.config.resources
            host_mb = self.memory_estimate["host_bytes"] / 1024**2
            device_mb = self.memory_estimate["device_bytes"] / 1024**2
            if host_mb + budget.min_free_ram_mb > snap["system_ram_available_mb"]:
                raise ResourceBudgetExceeded("Estimated workload exceeds available RAM above the safety floor")
            vram = snap["vram_free_mb"]
            if dev_mgr.device.type == "cuda" and (
                not isinstance(vram, (int, float)) or device_mb + budget.min_free_vram_mb > vram
            ):
                raise ResourceBudgetExceeded("Estimated workload exceeds available VRAM above the safety floor")
        return snap, warnings

    def run(
        self,
        run_id: str | None = None,
        resume_from_run_id: str | None = None,
        stop_after_steps: int | None = None,
        include_model_snapshot: bool = True,
    ) -> dict[str, Any]:
        """Execute a complete or resumed Phase 01 training run."""
        cfg = self.config
        progress = RunProgress(state=TrainingState.INITIALIZING)
        self._notify_state(TrainingState.INITIALIZING, "Initializing device and resources")

        dev_mgr = DeviceManager(
            requested_device=cfg.training.device,
            precision=cfg.training.precision,
            max_cpu_threads=cfg.resources.max_cpu_threads,
            deterministic=cfg.training.deterministic,
        )
        dev_mgr.reset_peak_memory()
        preflight_snap, preflight_warnings = self._run_preflight(dev_mgr)

        # Resolve run ID and directories
        if resume_from_run_id is not None:
            active_run_id = resume_from_run_id
            details = load_run_details(active_run_id, self.project_root)
            run_dir = Path(details["run_dir"])
        else:
            active_run_id = run_id or create_run_id("rudra")
            run_dir = initialize_run_dir(active_run_id, cfg.to_dict(), self.project_root)

        run_ckpt_dir = get_checkpoints_root(self.project_root) / active_run_id

        seed_all_rngs(cfg.training.seed, dev_mgr.device)
        dataset = self.task.build_data(cfg)
        model_identity = self.task.checkpoint_identity(cfg.model)
        model = self.task.build_model(cfg.model).to(dev_mgr.device)
        optimizer = build_optimizer(model, cfg.training)
        scheduler = build_scheduler(optimizer, cfg.training)
        batch_provider = dataset.batches
        sampler = batch_provider.sampler

        def restore(gen_dir: Path) -> RunProgress:
            restored = restore_training_generation(
                gen_dir, model, optimizer, scheduler, dev_mgr.device, model_identity,
                dataset.fingerprint, cfg.resources.max_checkpoint_bytes,
                expected_training_config=cfg.training.to_dict() if dataset.count_unit == "tokens" else None,
            )
            batch_provider.load_state_dict(restored["batch_cursor"])
            step = int(restored["step"])
            return RunProgress(
                step=step, epoch=int(restored["epoch"]),
                micro_batch_count=int(restored["micro_batch_count"]),
                samples_processed=int(restored["samples_processed"]),
                oom_recoveries=int(restored.get("oom_recoveries", 0)),
                last_checkpoint_step=step, last_checkpoint_generation=gen_dir.name,
            )

        resumed_from_generation: str | None = None
        resume_fallback_note: str | None = None

        if resume_from_run_id is not None:
            gen_dir, _, resume_fallback_note = resolve_latest_verified_generation(
                run_ckpt_dir=run_ckpt_dir,
                expected_model_config=model_identity,
                expected_dataset_fingerprint=dataset.fingerprint,
                max_total_bytes=cfg.resources.max_checkpoint_bytes,
            )
            progress = restore(gen_dir)
            resumed_from_generation = gen_dir.name

        param_count = sum(p.numel() for p in model.parameters())
        baseline_val = self._evaluate(dataset, model, "validation", dev_mgr.device)
        baseline_test = (
            self._evaluate(dataset, model, "test", dev_mgr.device) if dataset.evaluate_test_during_run else {}
        )
        starting_count = progress.samples_processed
        last_result: StepResult | None = None
        probe_metrics = None

        context = {
            "run_id": active_run_id,
            "run_dir": str(run_dir),
            "checkpoint_dir": str(run_ckpt_dir),
            "model_type": cfg.model.model_type,
            "parameter_count": param_count,
            "device": str(dev_mgr.device),
            "precision": cfg.training.precision,
            "max_steps": cfg.training.max_steps,
            "resumed_from": resumed_from_generation,
            "preflight_warnings": preflight_warnings,
            "preflight_snapshot": preflight_snap,
        }
        for cb in self.callbacks:
            cb.on_run_start(context)

        target_step_cap = (
            min(cfg.training.max_steps, int(stop_after_steps))
            if stop_after_steps is not None
            else cfg.training.max_steps
        )
        t_start = time.perf_counter()
        peak_rss_mb = float(preflight_snap["process_rss_mb"])
        last_val = dict(baseline_val)
        failure_reason: str | None = None

        progress.state = TrainingState.RUNNING
        self._notify_state(TrainingState.RUNNING, f"Starting from step {progress.step}")

        journal: list[StepBoundary] = []
        state_verified = True

        def publish() -> None:
            self._save_checkpoint(
                run_ckpt_dir, model, optimizer, scheduler, dev_mgr.device,
                progress, batch_provider, dataset.fingerprint, model_identity,
            )
            journal.clear()

        try:
            if progress.last_checkpoint_step is None:
                publish()
                if self.memory_estimate is not None:
                    # Use the real update and restore the committed zero generation before training.
                    probe = self._update_window(model, optimizer, scheduler, batch_provider, dev_mgr, 1, lambda: None)
                    probe_snap = sample_resource_usage(dev_mgr.device, target_path=self.project_root)
                    check_resource_budget(probe_snap, cfg.resources, dev_mgr.device.type)
                    peak_rss_mb = max(peak_rss_mb, float(probe_snap["process_rss_mb"]))
                    probe_metrics = {"loss": probe.loss, "grad_norm": probe.grad_norm, "valid_targets": probe.loss_weight}
                    assert progress.last_checkpoint_generation is not None
                    restore(run_ckpt_dir / progress.last_checkpoint_generation)
                    optimizer.zero_grad(set_to_none=True)
                    t_start = time.perf_counter()

            while progress.step < target_step_cap:
                epoch = max(1, sampler.epoch + (sampler.remaining_in_epoch() == 0))
                if epoch > cfg.training.max_epochs:
                    break

                boundary = StepBoundary(
                    batch_provider.state_dict(), capture_rng_state(dev_mgr.device), epoch,
                )
                buffers = [(buffer, buffer.detach().clone()) for buffer in model.buffers()]
                mutation_started = False
                attempt_error: BaseException | None = None
                previous = progress

                def before_update() -> None:
                    nonlocal mutation_started
                    mutation_started = True

                try:
                    state_verified = False
                    result = self._update_window(
                        model, optimizer, scheduler, batch_provider, dev_mgr, epoch,
                        before_update, progress.step + 1,
                    )
                    last_result = result
                    journal.append(boundary)
                    progress = replace(
                        progress, step=progress.step + 1, epoch=epoch,
                        micro_batch_count=progress.micro_batch_count + result.micro_batches,
                        samples_processed=progress.samples_processed + (
                            result.loss_weight if dataset.count_unit == "tokens" else result.samples
                        ),
                    )
                    state_verified = True
                except BaseException as exc:
                    if progress is not previous:
                        raise
                    if journal and journal[-1] is boundary:
                        journal.pop()
                    attempt_error = exc
                    # Release the failed window's activations before freeing the CUDA cache.
                    exc.__traceback__ = None

                if attempt_error is not None:
                    optimizer.zero_grad(set_to_none=True)
                    oom = is_cuda_oom_error(attempt_error)
                    if oom and dev_mgr.device.type == "cuda":
                        torch.cuda.empty_cache()
                    if mutation_started:
                        assert progress.last_checkpoint_generation is not None
                        anchor = restore(run_ckpt_dir / progress.last_checkpoint_generation)
                        if not cfg.training.deterministic and journal:
                            progress = anchor
                            journal.clear()
                            state_verified = True
                            if isinstance(attempt_error, KeyboardInterrupt):
                                raise attempt_error
                            raise RuntimeError(
                                "Failed update rolled back to the durable checkpoint; "
                                "replay requires deterministic training."
                            ) from attempt_error
                        for entry in journal:
                            batch_provider.load_state_dict(entry.cursor)
                            restore_rng_state(entry.rng, dev_mgr.device)
                            self._update_window(
                                model, optimizer, scheduler, batch_provider, dev_mgr,
                                entry.epoch, lambda: None,
                            )
                    else:
                        with torch.no_grad():
                            for buffer, saved in buffers:
                                buffer.copy_(saved)
                    optimizer.zero_grad(set_to_none=True)
                    batch_provider.load_state_dict(boundary.cursor)
                    restore_rng_state(boundary.rng, dev_mgr.device)
                    state_verified = True
                    if not oom:
                        raise attempt_error
                    if (
                        progress.oom_recoveries >= cfg.training.max_oom_retries
                        or batch_provider.micro_batch_size <= 1
                    ):
                        raise RuntimeError(
                            f"CUDA OOM recovery exhausted after {progress.oom_recoveries} retries "
                            f"(micro_batch_size={batch_provider.micro_batch_size})."
                        ) from attempt_error
                    progress.oom_recoveries += 1
                    effective = batch_provider.effective_batch_size
                    new_batch_size = batch_provider.micro_batch_size // 2
                    batch_provider.reconfigure_batching(
                        new_batch_size, math.ceil(effective / new_batch_size),
                        effective_batch_size=effective,
                    )
                    continue

                elapsed = max(1e-6, time.perf_counter() - t_start)
                res_snap = sample_resource_usage(dev_mgr.device, target_path=self.project_root)
                peak_rss_mb = max(peak_rss_mb, float(res_snap["process_rss_mb"]))
                check_resource_budget(res_snap, cfg.resources, dev_mgr.device.type)

                if progress.step % cfg.training.eval_every_steps == 0 or progress.step == target_step_cap:
                    self._notify_state(TrainingState.VALIDATING, f"step={progress.step}")
                    last_val = self._evaluate(dataset, model, "validation", dev_mgr.device)
                    for cb in self.callbacks:
                        cb.on_eval_end({
                            "step": progress.step, "epoch": progress.epoch,
                            "val_loss": last_val["loss"], "val_accuracy": last_val.get("accuracy"),
                            "validation_metrics": last_val,
                        })
                    self._notify_state(TrainingState.RUNNING)

                step_record = {
                    "step": progress.step,
                    "epoch": progress.epoch,
                    "micro_batches": progress.micro_batch_count,
                    "samples_processed": progress.samples_processed,
                    "effective_batch_size": result.samples,
                    "micro_batch_size": batch_provider.micro_batch_size,
                    "accumulation_steps": batch_provider.accumulation_steps,
                    "train_loss": result.loss,
                    "train_accuracy": result.accuracy,
                    "val_loss": last_val["loss"],
                    "val_accuracy": last_val.get("accuracy"),
                    "learning_rate": float(optimizer.param_groups[0]["lr"]),
                    "grad_norm": round(result.grad_norm, 6),
                    "samples_per_sec": round(progress.samples_processed / elapsed, 2),
                    "elapsed_seconds": round(elapsed, 3),
                    "resources": res_snap,
                }
                if dataset.count_unit == "tokens":
                    step_record.update(
                        valid_tokens_processed=progress.samples_processed,
                        valid_tokens_in_step=result.loss_weight,
                        tokens_per_sec=round((progress.samples_processed - starting_count) / elapsed, 2),
                        train_perplexity=math.exp(result.loss) if result.loss < 709 else None,
                    )
                for cb in self.callbacks:
                    cb.on_step_end(step_record)

                if progress.step % cfg.training.checkpoint_every_steps == 0:
                    publish()
                if self.step_hook is not None:
                    self.step_hook(progress.step)

            if progress.last_checkpoint_step != progress.step:
                publish()
            progress.state = TrainingState.COMPLETED
            self._notify_state(TrainingState.COMPLETED, f"Completed step {progress.step}")

        except KeyboardInterrupt:
            if not state_verified:
                assert progress.last_checkpoint_generation is not None
                progress = restore(run_ckpt_dir / progress.last_checkpoint_generation)
            progress.state = TrainingState.INTERRUPTED
            optimizer.zero_grad(set_to_none=True)
            if progress.last_checkpoint_step != progress.step:
                # A rename may have succeeded even if latest.json was interrupted.
                try:
                    verified_dir, verified, _ = resolve_latest_verified_generation(
                        run_ckpt_dir, model_identity, dataset.fingerprint, cfg.resources.max_checkpoint_bytes,
                    )
                except RuntimeError:
                    verified = {}
                if verified.get("step") == progress.step:
                    progress.last_checkpoint_generation = verified_dir.name
                    progress.last_checkpoint_step = progress.step
                else:
                    publish()
            self._notify_state(
                TrainingState.INTERRUPTED, f"Interrupted at completed step {progress.step}",
            )
        except Exception as exc:
            progress.state = TrainingState.FAILED
            failure_reason = f"{type(exc).__name__}: {exc}"
            self._notify_state(TrainingState.FAILED, failure_reason)

        dev_mgr.synchronize()
        runtime_s = round(max(1e-6, time.perf_counter() - t_start), 4)
        final_snap = sample_resource_usage(dev_mgr.device, target_path=self.project_root)
        peak_rss_mb = max(peak_rss_mb, float(final_snap["process_rss_mb"]))

        final_val = self._evaluate(dataset, model, "validation", dev_mgr.device) if not failure_reason else {}
        final_test = (
            self._evaluate(dataset, model, "test", dev_mgr.device)
            if not failure_reason and dataset.evaluate_test_during_run else {}
        )

        summary: dict[str, Any] = {
            "schema_version": "1.0.0",
            "team": "TEAM HIND",
            "platform": "RUDRA",
            "run_id": active_run_id,
            "experiment_name": cfg.experiment_name,
            "status": progress.state.value,
            "failure_reason": failure_reason,
            "device_used": str(dev_mgr.device),
            "precision": cfg.training.precision,
            "model_type": cfg.model.model_type,
            "parameter_count": param_count,
            "dataset": dataset.metadata,
            "steps_completed": progress.step,
            "epochs_completed": progress.epoch,
            "micro_batch_count": progress.micro_batch_count,
            "samples_processed": progress.samples_processed,
            "final_micro_batch_size": batch_provider.micro_batch_size,
            "final_accumulation_steps": batch_provider.accumulation_steps,
            "oom_recoveries": progress.oom_recoveries,
            "runtime_seconds": runtime_s,
            "samples_per_sec": round(progress.samples_processed / runtime_s, 2),
            "baseline_val": baseline_val,
            "baseline_test": baseline_test,
            "final_val": final_val,
            "final_test": final_test,
            "peak_process_rss_mb": round(peak_rss_mb, 2),
            "peak_vram_allocated_mb": final_snap["peak_vram_allocated_mb"],
            "peak_vram_reserved_mb": final_snap["peak_vram_reserved_mb"],
            "last_checkpoint_step": progress.last_checkpoint_step,
            "last_checkpoint_generation": progress.last_checkpoint_generation,
            "resumed_from_generation": resumed_from_generation,
            "resume_fallback_note": resume_fallback_note,
            "preflight_warnings": preflight_warnings,
            "model_state_snapshot": (
                {k: v.detach().cpu() for k, v in model.state_dict().items()}
                if include_model_snapshot and not failure_reason else {}
            ),
        }

        if dataset.count_unit == "tokens":
            summary.update(
                valid_tokens_processed=progress.samples_processed,
                tokens_per_sec=round((progress.samples_processed - starting_count) / max(runtime_s, 1e-6), 2),
                final_train_loss=last_result.loss if last_result else None,
                learning_rate=float(optimizer.param_groups[0]["lr"]),
                memory_estimate=self.memory_estimate,
                probe=probe_metrics,
                preflight_available_ram_mb=preflight_snap["system_ram_available_mb"],
                preflight_available_vram_mb=preflight_snap["vram_free_mb"],
            )

        summary_to_disk = {k: v for k, v in summary.items() if k != "model_state_snapshot"}
        atomic_write_json(run_dir / "summary.json", summary_to_disk)
        for cb in self.callbacks:
            cb.on_run_end(summary_to_disk)

        if progress.state == TrainingState.FAILED:
            raise RuntimeError(failure_reason or "Training failed.")
        return summary

    def _save_checkpoint(
        self,
        run_ckpt_dir: Path,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        device: torch.device,
        progress: RunProgress,
        batch_provider: BatchProvider,
        dataset_fingerprint: str,
        model_identity: dict[str, Any],
    ) -> None:
        self._notify_state(TrainingState.CHECKPOINTING, f"step={progress.step}")
        saved = save_training_generation(
            run_ckpt_dir=run_ckpt_dir,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            step=progress.step,
            epoch=progress.epoch,
            micro_batch_count=progress.micro_batch_count,
            samples_processed=progress.samples_processed,
            batch_cursor=batch_provider.state_dict(),
            dataset_fingerprint=dataset_fingerprint,
            model_config=model_identity,
            training_config=self.config.training.to_dict(),
            precision_mode=self.config.training.precision,
            max_total_bytes=self.config.resources.max_checkpoint_bytes,
            oom_recoveries=progress.oom_recoveries,
            recover_corrupt=True,
        )
        progress.last_checkpoint_generation = saved["generation"]
        progress.last_checkpoint_step = progress.step
        for cb in self.callbacks:
            cb.on_checkpoint(saved)
        self._notify_state(TrainingState.RUNNING)
