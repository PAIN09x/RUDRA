"""Scratch-initialized MLP training loop, evaluation, plotting, and checkpoint check."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from indian_ai_lab.hardware.compatibility import (
    assess_hardware_compatibility,
    resolve_compute_device,
)
from indian_ai_lab.hardware.gpu_info import collect_gpu_info
from indian_ai_lab.hardware.system_info import collect_system_info
from indian_ai_lab.storage.checkpoint import (
    save_weights_checkpoint,
    verify_and_load_weights_checkpoint,
)
from indian_ai_lab.training.smoke_model import SmokeMLP, generate_synthetic_splits
from indian_ai_lab.utils.validation import atomic_write_json, get_project_root, load_json_config


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    """Evaluate cross-entropy loss and classification accuracy without gradient tracking."""
    model.eval()
    x = features.to(device)
    y = labels.to(device)
    logits = model(x)
    loss = float(nn.functional.cross_entropy(logits, y).item())
    preds = logits.argmax(dim=-1)
    accuracy = float((preds == y).float().mean().item())
    return {"loss": round(loss, 6), "accuracy": round(accuracy, 6)}


def render_training_loss_chart(history: list[dict[str, Any]], output_path: Path) -> Path:
    """Plot measured training and validation loss curves from training history."""
    epochs = [row["epoch"] for row in history]
    train_losses = [row["train_loss"] for row in history]
    val_losses = [row["val_loss"] for row in history]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.0, 4.5), dpi=140)
    ax.plot(epochs, train_losses, marker="o", linewidth=2.0, label="Train Loss (FP32)")
    ax.plot(epochs, val_losses, marker="s", linewidth=2.0, label="Validation Loss (FP32)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("INDIAN AI LAB Phase 00 — Scratch MLP Training Smoke Test")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def run_smoke_training(
    device_mode: str | None = None,
    max_epochs_override: int | None = None,
    seed_override: int | None = None,
    save_outputs: bool = True,
    checkpoint_dir_override: Path | None = None,
    report_dir_override: Path | None = None,
) -> dict[str, Any]:
    """Train a scratch-initialized MLP on deterministic synthetic splits and verify checkpointing."""
    root = get_project_root()
    cfg = load_json_config(root / "configs" / "training_smoke.json")

    seed = int(seed_override if seed_override is not None else cfg["seed"])
    ds_cfg = cfg["dataset"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    ckpt_cfg = cfg["checkpoint"]

    requested_device = device_mode if device_mode is not None else str(train_cfg["device"])
    system_info = collect_system_info(root)
    gpu_info = collect_gpu_info()
    assessment = assess_hardware_compatibility(system_info, gpu_info)
    device = resolve_compute_device(requested_device, assessment=assessment)

    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats(0)

    splits = generate_synthetic_splits(
        seed=seed,
        num_classes=int(ds_cfg["num_classes"]),
        input_dim=int(ds_cfg["input_dim"]),
        train_samples=int(ds_cfg["train_samples"]),
        val_samples=int(ds_cfg["val_samples"]),
        test_samples=int(ds_cfg["test_samples"]),
        noise_std=float(ds_cfg["noise_std"]),
        dataset_name=str(ds_cfg["name"]),
    )

    model = SmokeMLP(
        input_dim=int(model_cfg["input_dim"]),
        hidden_dims=[int(w) for w in model_cfg["hidden_dims"]],
        num_classes=int(model_cfg["num_classes"]),
        activation=str(model_cfg["activation"]),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["learning_rate"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )

    baseline_val = evaluate_classifier(model, splits.x_val, splits.y_val, device)
    baseline_test = evaluate_classifier(model, splits.x_test, splits.y_test, device)

    max_epochs = int(max_epochs_override if max_epochs_override is not None else train_cfg["max_epochs"])
    max_steps = int(train_cfg["max_steps"])
    batch_size = int(train_cfg["batch_size"])

    history: list[dict[str, Any]] = []
    global_step = 0
    interrupted = False
    t_start = time.perf_counter()

    try:
        for epoch in range(1, max_epochs + 1):
            model.train()
            epoch_gen = torch.Generator(device="cpu").manual_seed(seed + epoch)
            perm = torch.randperm(splits.x_train.shape[0], generator=epoch_gen)
            running_loss = 0.0
            batch_count = 0

            for start_idx in range(0, splits.x_train.shape[0], batch_size):
                if global_step >= max_steps:
                    break
                idx = perm[start_idx : start_idx + batch_size]
                xb = splits.x_train[idx].to(device)
                yb = splits.y_train[idx].to(device)

                optimizer.zero_grad(set_to_none=True)
                logits = model(xb)
                loss = nn.functional.cross_entropy(logits, yb)
                loss.backward()
                optimizer.step()

                running_loss += float(loss.item())
                batch_count += 1
                global_step += 1

            train_loss_avg = round(running_loss / max(batch_count, 1), 6)
            val_metrics = evaluate_classifier(model, splits.x_val, splits.y_val, device)
            history.append(
                {
                    "epoch": epoch,
                    "step": global_step,
                    "train_loss": train_loss_avg,
                    "val_loss": val_metrics["loss"],
                    "val_accuracy": val_metrics["accuracy"],
                }
            )
            if global_step >= max_steps:
                break
    except KeyboardInterrupt:
        interrupted = True

    if device.type == "cuda":
        torch.cuda.synchronize()
    runtime_seconds = round(time.perf_counter() - t_start, 4)

    final_val = evaluate_classifier(model, splits.x_val, splits.y_val, device)
    final_test = evaluate_classifier(model, splits.x_test, splits.y_test, device)
    learned = (
        final_val["loss"] < baseline_val["loss"] and final_val["accuracy"] > baseline_val["accuracy"]
    )

    checkpoint_info: dict[str, Any] = {"status": "SKIPPED"}
    reload_parity: dict[str, Any] = {"status": "SKIPPED"}

    if save_outputs:
        ckpt_dir = (
            checkpoint_dir_override
            if checkpoint_dir_override is not None
            else (root / str(ckpt_cfg["output_dir"]))
        )
        max_bytes = int(ckpt_cfg["max_file_size_bytes"])
        saved = save_weights_checkpoint(
            model=model,
            checkpoint_dir=ckpt_dir,
            model_config=model.model_config,
            step=global_step,
            dataset_name=splits.dataset_name,
            dataset_seed=splits.seed,
            max_file_size_bytes=max_bytes,
        )

        # Reload into a brand-new randomly initialized instance and verify exact inference parity.
        reloaded = SmokeMLP(**{k: v for k, v in model.model_config.items() if k != "architecture"})
        verified = verify_and_load_weights_checkpoint(
            model=reloaded,
            checkpoint_dir=ckpt_dir,
            expected_model_config=model.model_config,
            max_file_size_bytes=max_bytes,
        )
        reloaded.eval()
        model.eval()
        with torch.no_grad():
            sample_batch = splits.x_test[:16]
            orig_out = model(sample_batch.to(device))
            reloaded_same_dev = reloaded.to(device)(sample_batch.to(device))
            same_device_diff = float((orig_out - reloaded_same_dev).abs().max().item())

            reloaded_cpu = reloaded.cpu()(sample_batch)
            cross_device_diff = float((orig_out.cpu() - reloaded_cpu).abs().max().item())

        checkpoint_info = {**saved, "verification": verified}
        reload_parity = {
            "status": "PASS" if same_device_diff < 1e-6 and cross_device_diff < 1e-4 else "FAIL",
            "same_device_max_logit_diff": same_device_diff,
            "cross_device_cpu_max_logit_diff": cross_device_diff,
        }

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(0) / (1024**2), 3) if device.type == "cuda" else None
    )

    metrics_payload: dict[str, Any] = {
        "schema_version": "1.0.0",
        "experiment_name": cfg["experiment_name"],
        "device_used": str(device),
        "dtype": "float32",
        "seed": seed,
        "interrupted": interrupted,
        "learned": learned,
        "steps_completed": global_step,
        "epochs_completed": len(history),
        "runtime_seconds": runtime_seconds,
        "peak_vram_allocated_mb": peak_vram_mb,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "baseline_val": baseline_val,
        "baseline_test": baseline_test,
        "final_val": final_val,
        "final_test": final_test,
        "history": history,
        "checkpoint": checkpoint_info,
        "reload_parity": reload_parity,
    }

    if save_outputs:
        report_dir = (
            report_dir_override
            if report_dir_override is not None
            else (root / "reports" / "phase00")
        )
        atomic_write_json(report_dir / "training_metrics.json", metrics_payload)
        if history:
            render_training_loss_chart(history, report_dir / "training_loss.png")

    return metrics_payload
