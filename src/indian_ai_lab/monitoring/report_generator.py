"""Offline PNG chart and self-contained HTML experiment report generator."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from indian_ai_lab.hardware.compatibility import build_hardware_report
from indian_ai_lab.storage.run_registry import load_run_details
from indian_ai_lab.utils.validation import get_project_root


def _save_single_series_chart(
    x: list[Any],
    y: list[float],
    title: str,
    xlabel: str,
    ylabel: str,
    color: str,
    out_path: Path,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=130)
    if x and y:
        ax.plot(x, y, color=color, linewidth=2.0, marker="o", markersize=3.0)
    else:
        ax.text(0.5, 0.5, "No recorded datapoints", ha="center", va="center")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _save_resource_chart(metrics: list[dict[str, Any]], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    steps = [m["step"] for m in metrics]
    rss = [m["resources"]["process_rss_mb"] for m in metrics]
    vram = [
        m["resources"]["peak_vram_allocated_mb"]
        for m in metrics
        if m["resources"].get("peak_vram_allocated_mb") is not None
    ]

    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=130)
    if steps:
        ax.plot(steps, rss, color="#2b6cb0", linewidth=2.0, label="Process RSS (MiB)")
        if len(vram) == len(steps):
            ax.plot(steps, vram, color="#2f855a", linewidth=2.0, label="Peak VRAM Allocated (MiB)")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "No resource datapoints", ha="center", va="center")
    ax.set_title("RUDRA — Memory Usage Over Training Steps")
    ax.set_xlabel("Optimizer Step")
    ax.set_ylabel("Memory (MiB)")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _encode_png_data_uri(path: Path) -> str:
    raw = path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def generate_run_report(
    run_id: str,
    output_html: Path | None = None,
    charts_dir: Path | None = None,
    resume_verification: dict[str, Any] | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    """Generate PNG charts and an offline self-contained HTML report from recorded metrics."""
    root = project_root or get_project_root()
    details = load_run_details(run_id, root)
    summary = details["summary"] or {}
    metrics = details["metrics"]
    config = details["config"]
    generations = details["checkpoint_generations"]

    report_dir = charts_dir or (root / "reports" / "phase01" / "charts")
    html_path = output_html or (root / "reports" / "phase01" / "RUDRA_TRAINING_REPORT.html")

    steps = [m["step"] for m in metrics]
    train_losses = [m["train_loss"] for m in metrics]
    val_losses = [m["val_loss"] for m in metrics]
    lrs = [m["learning_rate"] for m in metrics]

    train_png = _save_single_series_chart(
        steps, train_losses, "Training Loss", "Optimizer Step", "Cross-Entropy Loss",
        "#c53030", report_dir / "rudra_training_loss.png",
    )
    val_png = _save_single_series_chart(
        steps, val_losses, "Validation Loss", "Optimizer Step", "Cross-Entropy Loss",
        "#2b6cb0", report_dir / "rudra_val_loss.png",
    )
    lr_png = _save_single_series_chart(
        steps, lrs, "Learning Rate Schedule", "Optimizer Step", "Learning Rate",
        "#805ad5", report_dir / "rudra_learning_rate.png",
    )
    res_png = _save_resource_chart(metrics, report_dir / "rudra_resource_usage.png")

    hw = build_hardware_report(root)
    sys_info = hw["system"]
    gpu_info = hw["gpu"]["torch_device"]

    resume_block = (
        f"<pre>{html.escape(json.dumps(resume_verification, indent=2))}</pre>"
        if resume_verification is not None
        else "<p>No external resume-comparison metadata attached to this single-run snapshot.</p>"
    )

    ckpt_items = "".join(f"<li><code>{html.escape(g)}</code></li>" for g in generations) or "<li>None</li>"

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>RUDRA by TEAM HIND — Completed Run Report ({html.escape(run_id)})</title>
  <style>
    body {{ font-family: Segoe UI, Arial, sans-serif; margin: 24px auto; max-width: 1040px; color: #1a202c; background: #f7fafc; }}
    header {{ background: #1a365d; color: #fff; padding: 20px 24px; border-radius: 8px; }}
    .badge {{ display: inline-block; background: #2f855a; padding: 4px 10px; border-radius: 4px; font-size: 12px; font-weight: bold; }}
    .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 18px 20px; margin-top: 18px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(440px, 1fr)); gap: 16px; }}
    img {{ max-width: 100%; border: 1px solid #edf2f7; border-radius: 4px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 8px; }}
    th, td {{ text-align: left; padding: 8px; border-bottom: 1px solid #e2e8f0; font-size: 14px; }}
    pre {{ background: #edf2f7; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 12px; }}
    .notice {{ background: #fefcbf; border-left: 4px solid #d69e2e; padding: 10px 14px; margin-top: 12px; font-size: 13px; }}
  </style>
</head>
<body>
  <header>
    <div><strong>TEAM HIND — RUDRA</strong> | <em>Built in India. Powered by its people.</em></div>
    <h1 style="margin:8px 0 6px 0;">Experiment Report: {html.escape(run_id)}</h1>
    <span class="badge">OFFLINE COMPLETED-RUN REPORT (NOT A LIVE DASHBOARD)</span>
  </header>

  <div class="notice">
    <strong>Scope Notice:</strong> All figures below reflect actual measured data from a local synthetic training run.
    RUDRA is currently a verified local training foundation (Phase 01), not a Coding LLM or production WAN cluster.
  </div>

  <div class="card">
    <h2>1. Hardware Summary &amp; Run Results</h2>
    <table>
      <tr><th>Run Status</th><td>{html.escape(str(summary.get("status")))}</td><th>Device / Precision</th><td>{html.escape(str(summary.get("device_used")))} / {html.escape(str(summary.get("precision")))}</td></tr>
      <tr><th>Model Identifier</th><td>{html.escape(str(summary.get("model_type")))} ({summary.get("parameter_count", 0):,} params)</td><th>Steps / Samples</th><td>{summary.get("steps_completed")} steps / {summary.get("samples_processed")} samples</td></tr>
      <tr><th>Baseline Val Loss / Acc</th><td>{summary.get("baseline_val", {}).get("loss")} / {summary.get("baseline_val", {}).get("accuracy")}</td><th>Final Val Loss / Acc</th><td>{summary.get("final_val", {}).get("loss")} / {summary.get("final_val", {}).get("accuracy")}</td></tr>
      <tr><th>Final Test Loss / Acc</th><td>{summary.get("final_test", {}).get("loss")} / {summary.get("final_test", {}).get("accuracy")}</td><th>Runtime / Throughput</th><td>{summary.get("runtime_seconds")} s / {summary.get("samples_per_sec")} samples/s</td></tr>
      <tr><th>Peak Process RSS</th><td>{summary.get("peak_process_rss_mb")} MiB</td><th>Peak CUDA VRAM</th><td>{summary.get("peak_vram_allocated_mb")} MiB alloc / {summary.get("peak_vram_reserved_mb")} MiB reserved</td></tr>
      <tr><th>Host CPU / RAM</th><td>{html.escape(str(sys_info["cpu"]["model"]))} ({sys_info["cpu"]["physical_cores"]}C/{sys_info["cpu"]["logical_cores"]}T), {sys_info["memory"]["total_gb"]} GiB RAM</td><th>Host GPU</th><td>{html.escape(str(gpu_info["name"]))} (CC {html.escape(str(gpu_info["compute_capability"]))})</td></tr>
    </table>
  </div>

  <div class="card">
    <h2>2. Measured Training Curves</h2>
    <div class="grid">
      <div><img src="{_encode_png_data_uri(train_png)}" alt="Training Loss" /></div>
      <div><img src="{_encode_png_data_uri(val_png)}" alt="Validation Loss" /></div>
      <div><img src="{_encode_png_data_uri(lr_png)}" alt="Learning Rate" /></div>
      <div><img src="{_encode_png_data_uri(res_png)}" alt="Resource Usage" /></div>
    </div>
  </div>

  <div class="card">
    <h2>3. Checkpoint Generations</h2>
    <ul>{ckpt_items}</ul>
  </div>

  <div class="card">
    <h2>4. Resume Verification</h2>
    {resume_block}
  </div>

  <div class="card">
    <h2>5. Configuration &amp; Known Limitations</h2>
    <ul>
      <li>GTX 1650 (<code>sm_75</code>) has no Tensor Cores and no native BF16/FP8/FP4/FlashAttention-2; FP32 is used as baseline.</li>
      <li>Host 8 GB RAM operates under memory pressure; Windows DataLoader workers default to 0.</li>
      <li>Checkpoints are committed at completed optimizer-step boundaries; mid-micro-batch resumption is unsupported.</li>
    </ul>
    <pre>{html.escape(json.dumps(config, indent=2))}</pre>
  </div>
</body>
</html>
"""

    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html_doc, encoding="utf-8")
    return {
        "html_report": str(html_path),
        "charts": [str(train_png), str(val_png), str(lr_png), str(res_png)],
    }
