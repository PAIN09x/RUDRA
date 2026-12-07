"""Modular local RUDRA training engine with exact accumulation, OOM recovery, and resume."""

from __future__ import annotations

import copy
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from indian_ai_lab.data.batch_provider import StreamingBatchProvider
from indian_ai_lab.data.sampler import DeterministicEpochSampler
from indian_ai_lab.data.synthetic import build_synthetic_dataset
from indian_ai_lab.hardware.device_manager import DeviceManager
from indian_ai_lab.hardware.memory_budget import (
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
from indian_ai_lab.storage.training_checkpoint import (
    resolve_latest_verified_generation,
    restore_training_generation,
    save_training_generation,
)
from indian_ai_lab.training.callbacks import TrainingCallback
from indian_ai_lab.training.config import ModelSpec, Phase01Config
from indian_ai_lab.training.metrics import (
    compute_grad_norm,
    compute_weighted_microbatch_loss,
    evaluate_split,
)
from indian_ai_lab.training.optimizer import build_optimizer
from indian_ai_lab.training.scheduler import build_scheduler
from indian_ai_lab.training.state import RunProgress, TrainingState
from indian_ai_lab.utils.validation import (
    atomic_write_json,
    get_project_root,
    validate_finite_tensors,
)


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


class RudraTrainingEngine:
    """Reusable local training engine supporting deterministic accumulation, recovery, and resume."""

    def __init__(
        self,
        config: Phase01Config,
        project_root: Path | None = None,
        callbacks: list[TrainingCallback] | None = None,
        step_hook: Callable[[int], None] | None = None,
        oom_injector: Callable[[int, int], None] | None = None,
    ) -> None:
        self.config = config
        self.project_root = project_root or get_project_root()
        self.callbacks = callbacks or []
        self.step_hook = step_hook
        self.oom_injector = oom_injector

    def _notify_state(self, state: TrainingState, detail: str = "") -> None:
        for cb in self.callbacks:
            cb.on_state_change(state.value, detail)

    def _run_preflight(self, dev_mgr: DeviceManager) -> tuple[dict[str, Any], list[str]]:
        snap = sample_resource_usage(dev_mgr.device, target_path=self.project_root)
        warnings = check_resource_budget(snap, self.config.resources, dev_mgr.device.type)
        return snap, warnings

    def run(
        self,
        run_id: str | None = None,
        resume_from_run_id: str | None = None,
        stop_after_steps: int | None = None,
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

        # Seed before model + dataset creation
        seed_all_rngs(cfg.training.seed, dev_mgr.device)
        dataset = build_synthetic_dataset(
            dataset_name=cfg.data.dataset_name,
            seed=cfg.data.seed,
            num_classes=cfg.data.num_classes,
            input_dim=cfg.data.input_dim,
            train_samples=cfg.data.train_samples,
            val_samples=cfg.data.val_samples,
            test_samples=cfg.data.test_samples,
            noise_std=cfg.data.noise_std,
        )

        model = build_model_from_spec(cfg.model).to(dev_mgr.device)
        optimizer = build_optimizer(model, cfg.training)
        scheduler = build_scheduler(optimizer, cfg.training)

        sampler = DeterministicEpochSampler(num_samples=len(dataset.x_train), seed=cfg.data.seed)
        batch_provider = StreamingBatchProvider(
            features=dataset.x_train,
            targets=dataset.y_train,
            sampler=sampler,
            micro_batch_size=cfg.training.micro_batch_size,
            accumulation_steps=cfg.training.gradient_accumulation_steps,
            num_workers=cfg.resources.dataloader_num_workers,
        )

        resumed_from_generation: str | None = None
        resume_fallback_note: str | None = None

        if resume_from_run_id is not None:
            gen_dir, _, resume_fallback_note = resolve_latest_verified_generation(
                run_ckpt_dir=run_ckpt_dir,
                expected_model_config=cfg.model.to_dict(),
                expected_dataset_fingerprint=dataset.fingerprint,
                max_total_bytes=cfg.resources.max_checkpoint_bytes,
            )
            restored = restore_training_generation(
                gen_dir=gen_dir,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                device=dev_mgr.device,
                expected_model_config=cfg.model.to_dict(),
                expected_dataset_fingerprint=dataset.fingerprint,
                max_total_bytes=cfg.resources.max_checkpoint_bytes,
            )
            batch_provider.load_state_dict(restored["batch_cursor"])
            progress.step = int(restored["step"])
            progress.epoch = int(restored["epoch"])
            progress.micro_batch_count = int(restored["micro_batch_count"])
            progress.samples_processed = int(restored["samples_processed"])
            progress.last_checkpoint_step = progress.step
            progress.last_checkpoint_generation = gen_dir.name
            resumed_from_generation = gen_dir.name

        param_count = sum(p.numel() for p in model.parameters())
        baseline_val = evaluate_split(model, dataset.x_val, dataset.y_val, dev_mgr.device)
        baseline_test = evaluate_split(model, dataset.x_test, dataset.y_test, dev_mgr.device)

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

        try:
            start_epoch = progress.epoch if progress.epoch > 0 else 1
            for epoch_idx in range(start_epoch, cfg.training.max_epochs + 1):
                if progress.step >= target_step_cap:
                    break
                if epoch_idx != sampler.epoch or (progress.epoch == 0 and sampler.cursor == 0):
                    sampler.start_epoch(epoch_idx)
                progress.epoch = epoch_idx

                while sampler.remaining_in_epoch() > 0 and progress.step < target_step_cap:
                    # Capture exact pre-step boundary snapshot for bounded OOM retry.
                    pre_model_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                    pre_opt_state = copy.deepcopy(optimizer.state_dict())
                    pre_sched_state = copy.deepcopy(scheduler.state_dict())
                    pre_provider_state = copy.deepcopy(batch_provider.state_dict())

                    step_succeeded = False
                    while not step_succeeded:
                        try:
                            windows = batch_provider.iter_accumulation_windows()
                            window = next(windows, None)
                            if window is None:
                                step_succeeded = True
                                break

                            model.train()
                            optimizer.zero_grad(set_to_none=True)
                            window_loss_sum = 0.0
                            window_correct = 0
                            window_samples = window[0].window_total_samples

                            for mb_idx, mb in enumerate(window):
                                if self.oom_injector is not None:
                                    self.oom_injector(progress.step + 1, mb_idx)

                                xb = mb.features.to(dev_mgr.device)
                                yb = mb.targets.to(dev_mgr.device)
                                logits = model(xb)
                                scaled_loss, raw_loss_sum, correct = compute_weighted_microbatch_loss(
                                    logits=logits,
                                    targets=yb,
                                    window_total_samples=window_samples,
                                )
                                scaled_loss.backward()
                                window_loss_sum += raw_loss_sum
                                window_correct += correct

                            if cfg.training.max_grad_norm > 0.0:
                                torch.nn.utils.clip_grad_norm_(
                                    model.parameters(), cfg.training.max_grad_norm
                                )
                            grad_norm = compute_grad_norm(model)

                            validate_finite_tensors(
                                {k: v for k, v in model.state_dict().items()}
                            )

                            optimizer.step()
                            scheduler.step()
                            dev_mgr.synchronize()

                            progress.step += 1
                            progress.micro_batch_count += len(window)
                            progress.samples_processed += window_samples
                            step_succeeded = True

                            train_loss = round(window_loss_sum / max(1, window_samples), 6)
                            train_acc = round(window_correct / max(1, window_samples), 6)
                            current_lr = float(optimizer.param_groups[0]["lr"])
                            elapsed = max(1e-6, time.perf_counter() - t_start)

                            res_snap = sample_resource_usage(dev_mgr.device, target_path=self.project_root)
                            peak_rss_mb = max(peak_rss_mb, float(res_snap["process_rss_mb"]))
                            check_resource_budget(
                                res_snap, cfg.resources, dev_mgr.device.type
                            )

                            if progress.step % cfg.training.eval_every_steps == 0 or progress.step == target_step_cap:
                                self._notify_state(TrainingState.VALIDATING, f"step={progress.step}")
                                last_val = evaluate_split(
                                    model, dataset.x_val, dataset.y_val, dev_mgr.device
                                )
                                for cb in self.callbacks:
                                    cb.on_eval_end(
                                        {
                                            "step": progress.step,
                                            "epoch": progress.epoch,
                                            "val_loss": last_val["loss"],
                                            "val_accuracy": last_val["accuracy"],
                                        }
                                    )
                                self._notify_state(TrainingState.RUNNING)

                            step_record = {
                                "step": progress.step,
                                "epoch": progress.epoch,
                                "micro_batches": progress.micro_batch_count,
                                "samples_processed": progress.samples_processed,
                                "effective_batch_size": window_samples,
                                "micro_batch_size": batch_provider.micro_batch_size,
                                "accumulation_steps": batch_provider.accumulation_steps,
                                "train_loss": train_loss,
                                "train_accuracy": train_acc,
                                "val_loss": last_val["loss"],
                                "val_accuracy": last_val["accuracy"],
                                "learning_rate": current_lr,
                                "grad_norm": round(grad_norm, 6),
                                "samples_per_sec": round(progress.samples_processed / elapsed, 2),
                                "elapsed_seconds": round(elapsed, 3),
                                "resources": res_snap,
                            }
                            for cb in self.callbacks:
                                cb.on_step_end(step_record)

                            if (
                                progress.step % cfg.training.checkpoint_every_steps == 0
                                and progress.step < target_step_cap
                            ):
                                self._save_checkpoint(
                                    run_ckpt_dir=run_ckpt_dir,
                                    model=model,
                                    optimizer=optimizer,
                                    scheduler=scheduler,
                                    device=dev_mgr.device,
                                    progress=progress,
                                    batch_provider=batch_provider,
                                    dataset_fingerprint=dataset.fingerprint,
                                )

                            if self.step_hook is not None:
                                self.step_hook(progress.step)

                        except Exception as exc:
                            if not is_cuda_oom_error(exc):
                                raise

                            optimizer.zero_grad(set_to_none=True)
                            if dev_mgr.device.type == "cuda" and torch.cuda.is_available():
                                torch.cuda.empty_cache()

                            if (
                                progress.oom_recoveries >= cfg.training.max_oom_retries
                                or batch_provider.micro_batch_size <= 1
                            ):
                                raise RuntimeError(
                                    f"CUDA OOM recovery exhausted after {progress.oom_recoveries} retries "
                                    f"(micro_batch_size={batch_provider.micro_batch_size})."
                                ) from exc

                            progress.oom_recoveries += 1
                            model.load_state_dict(pre_model_state)
                            optimizer.load_state_dict(pre_opt_state)
                            scheduler.load_state_dict(pre_sched_state)
                            batch_provider.load_state_dict(pre_provider_state)

                            new_mb = max(1, batch_provider.micro_batch_size // 2)
                            new_accum = batch_provider.accumulation_steps * 2
                            batch_provider.reconfigure_batching(new_mb, new_accum)

            if progress.state != TrainingState.INTERRUPTED:
                if progress.step > 0 and progress.last_checkpoint_step != progress.step:
                    self._save_checkpoint(
                        run_ckpt_dir=run_ckpt_dir,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        device=dev_mgr.device,
                        progress=progress,
                        batch_provider=batch_provider,
                        dataset_fingerprint=dataset.fingerprint,
                    )
                progress.state = TrainingState.COMPLETED
                self._notify_state(TrainingState.COMPLETED, f"Completed step {progress.step}")

        except KeyboardInterrupt:
            progress.state = TrainingState.INTERRUPTED
            self._notify_state(
                TrainingState.INTERRUPTED,
                f"Interrupted by user at completed step {progress.step}",
            )
            optimizer.zero_grad(set_to_none=True)
            if progress.step > 0 and progress.last_checkpoint_step != progress.step:
                self._save_checkpoint(
                    run_ckpt_dir=run_ckpt_dir,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    device=dev_mgr.device,
                    progress=progress,
                    batch_provider=batch_provider,
                    dataset_fingerprint=dataset.fingerprint,
                )
        except Exception as exc:
            progress.state = TrainingState.FAILED
            failure_reason = f"{type(exc).__name__}: {exc}"
            self._notify_state(TrainingState.FAILED, failure_reason)

        dev_mgr.synchronize()
        runtime_s = round(max(1e-6, time.perf_counter() - t_start), 4)
        final_snap = sample_resource_usage(dev_mgr.device, target_path=self.project_root)
        peak_rss_mb = max(peak_rss_mb, float(final_snap["process_rss_mb"]))

        final_val = evaluate_split(model, dataset.x_val, dataset.y_val, dev_mgr.device)
        final_test = evaluate_split(model, dataset.x_test, dataset.y_test, dev_mgr.device)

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
            "dataset": dataset.metadata(),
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
            "model_state_snapshot": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }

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
        batch_provider: StreamingBatchProvider,
        dataset_fingerprint: str,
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
            model_config=self.config.model.to_dict(),
            training_config=self.config.training.to_dict(),
            precision_mode=self.config.training.precision,
            max_total_bytes=self.config.resources.max_checkpoint_bytes,
        )
        progress.last_checkpoint_step = progress.step
        progress.last_checkpoint_generation = saved["generation"]
        for cb in self.callbacks:
            cb.on_checkpoint(saved)
        self._notify_state(TrainingState.RUNNING)
