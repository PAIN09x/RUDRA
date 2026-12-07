"""Render a self-contained offline Phase 04 experiment report."""

from __future__ import annotations

import base64
import io
from html import escape
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def fmt(value: float | int | None) -> str:
    if value is None:
        return "—"
    return f"{value:,}" if isinstance(value, int) else f"{value:,.4f}"


def plot(experiments: dict[str, Any]) -> str:
    figure = Figure(figsize=(8, 3.6), layout="constrained")
    canvas = FigureCanvasAgg(figure)
    axis = figure.add_subplot()
    for index, (device, run) in enumerate(experiments.items()):
        curve = run["learning_curve"]
        steps = [row["step"] for row in curve]
        color = ("#145a86", "#a23d21")[index]
        axis.plot(steps, [row["train_loss"] for row in curve], color=color, label=f"{device.upper()} training")
        interval = run["config"]["training"]["eval_every_steps"]
        validation = [row for row in curve if row["step"] % interval == 0 or row["step"] == steps[-1]]
        axis.plot([0, *(row["step"] for row in validation)],
                  [run["initial_validation"]["loss"], *(row["val_loss"] for row in validation)],
                  color=color, linestyle="--", marker=".", label=f"{device.upper()} validation")
    axis.set(xlabel="Committed optimizer step", ylabel="Next-token cross-entropy (nats)")
    axis.grid(alpha=0.18)
    axis.legend()
    buffer = io.BytesIO()
    canvas.print_png(buffer)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def write_html(path: Path, summary: dict[str, Any]) -> None:
    title = "RUDRA Phase 04 · Scratch decoder"
    experiments = summary["experiments"]
    training_rows = []
    generations = []
    for device, run in experiments.items():
        values = [
            device.upper(), fmt(run["parameter_count"]), fmt(run["steps_completed"]),
            fmt(run["valid_tokens_processed"]), fmt(run["tokens_per_sec"]),
            fmt(run["initial_train"]["loss"]), fmt(run["final_train"]["loss"]),
            fmt(run["final_validation"]["loss"]), fmt(run["held_out_test"]["loss"]),
            fmt(run["held_out_test"]["perplexity"]), fmt(run["peak_process_rss_mb"]),
            fmt(run["peak_vram_allocated_mb"]), fmt(run["peak_vram_reserved_mb"]),
        ]
        training_rows.append("<tr>" + "".join(f"<td>{escape(value)}</td>" for value in values) + "</tr>")
        for result in run["generations"]:
            generations.append(
                f"<h3>{device.upper()} · {escape(result['prompt'])}</h3>"
                f"<pre>{escape(result['completion']) or '(EOS)'}</pre>"
            )
    partition_rows = "".join(
        f"<tr><td>{escape(split)}</td><td>{size['documents']}</td><td>{size['utf8_bytes']:,}</td></tr>"
        for split, size in summary["corpus"]["partitions"].items()
    )
    resume_rows = "".join(
        f"<tr><td>{device.upper()}</td><td>{run['resume']['model_max_abs_delta']:.3g}</td>"
        f"<td>{run['resume']['optimizer_max_abs_delta']:.3g}</td>"
        f"<td>{run['resume']['next_step_loss_abs_delta']:.3g}</td>"
        f"<td>{run['resume']['metadata_exact']}</td></tr>"
        for device, run in experiments.items()
    )
    overfit = summary["overfit"]
    bridge = summary["shared_tensor_bridge"]
    html = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
body {{max-width:1100px;margin:2rem auto;padding:0 1rem;font:16px/1.55 system-ui;color:#152639;background:#f8fafc}}
h1,h2,h3 {{line-height:1.2}} h2 {{margin-top:2rem}} section {{overflow:auto}}
img {{display:block;max-width:100%;height:auto}} table {{border-collapse:collapse;background:white;width:100%}}
th,td {{padding:.5rem;border:1px solid #dae0e7;text-align:left}}
pre {{white-space:pre-wrap;overflow-wrap:anywhere;background:#edf2f6;padding:1rem}}
</style>
<p>TEAM HIND</p><h1>{title}</h1>
<p>FP32 autoregressive next-token training on an experimental corpus. Training tokens count repeated exposures.
The validation and test splits are small and the generations illustrate model behavior on fixed prompts.</p>
<h2>Corpus and tokenizer</h2><table><tr><th>Split</th><th>Documents</th><th>UTF-8 bytes</th></tr>
{partition_rows}</table><p>{summary['tokenizer']['vocab_size']} vocabulary IDs. Byte BPE fitted on pretraining train only.</p>
<h2>Training and held-out evaluation</h2><section><table>
<tr><th>Device</th><th>Parameters</th><th>Steps</th><th>Valid tokens</th><th>Tokens/s</th>
<th>Initial train CE</th><th>Final train CE</th><th>Final val CE</th><th>Test CE</th><th>Test PPL</th>
<th>Sampled RSS MiB</th><th>CUDA allocated MiB</th><th>CUDA reserved MiB</th></tr>
{''.join(training_rows)}</table></section>
<img alt="Training and held-out validation cross-entropy by optimizer step" src="data:image/png;base64,{plot(experiments)}">
<h2>Fresh-process resume</h2><table><tr><th>Device</th><th>Max weight delta</th><th>Max optimizer delta</th>
<th>Next-step loss delta</th><th>Exact metadata</th></tr>{resume_rows}</table>
<h2>Controlled memorization</h2>
<p>One training document. Loss changed from {overfit['initial_train_loss']:.4f} to {overfit['final_train_loss']:.4f}.
Held-out validation loss was {overfit['held_out_validation_loss']:.4f}.</p>
<h2>Local tensor exchange</h2><p>Two sequential independent CPU workers contributed
{escape(str(bridge['valid_tokens']))} valid targets. Maximum gradient difference from the single-process
reference was {bridge['max_abs_gradient_delta']:.3g}. The comparison used local file chunks.
Transformer migration through the durable coordinator remains pending.</p>
<h2>Generated completions</h2>{''.join(generations)}
</html>
"""
    path.write_text(html, encoding="utf-8")
