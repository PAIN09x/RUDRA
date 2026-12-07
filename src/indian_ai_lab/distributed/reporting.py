"""Render sanitized measurements from completed shared training runs."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def overview(result: dict[str, Any]) -> dict[str, Any]:
    summary = {key: value for key, value in result.items() if key not in {"continuous", "migrated", "pytorch"}}
    for name in ("continuous", "migrated"):
        summary[name] = _run_overview(result[name])
    torch = result["pytorch"]
    summary["pytorch"] = {key: value for key, value in torch.items() if key != "run"}
    if "run" in torch:
        summary["pytorch"]["run"] = _run_overview(torch["run"])
    return summary


def _run_overview(run: dict[str, Any]) -> dict[str, Any]:
    selected = ("cluster_id", "run_id", "model_id", "architecture_fingerprint", "dataset_fingerprint",
                "worker_mode", "processes", "resources", "traffic", "epoch", "transfers", "duration_seconds",
                "overlapping_compute_rounds")
    rounds = run["rounds"]
    return {
        **{key: run[key] for key in selected}, "committed_rounds": [row["round"] for row in rounds],
        "committed_samples": sum(row["count"] for row in rounds),
        "applied_updates": sum(len(row["updates"]) for row in rounds),
        "loss_by_round": [row["loss"] for row in rounds],
        "checkpoint_sizes": [row["bytes"] for row in rounds],
        "worker_counts_by_round": [[job["result"]["count"] for job in row["updates"]] for row in rounds],
        "events": [event for event in run["events"] if event["kind"] != "job_assigned"],
    }


def render_report(path: Path, result: dict[str, Any]) -> None:
    runs = [(label, result[label]) for label in ("continuous", "migrated")]
    if "run" in result["pytorch"]:
        runs.append(("PyTorch CPU", result["pytorch"]["run"]))
    rows = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(cell))}</td>" for cell in (
            label, len(run["committed_rounds"]), run["committed_samples"], run["applied_updates"], run["epoch"],
            run["worker_mode"], run["overlapping_compute_rounds"], run["resources"]["peak_tree_rss_mib"],
            sum(run["traffic"].values()),
        )) + "</tr>"
        for label, run in runs
    )
    width, height = 700, 220
    points = result["migrated"]["loss_by_round"]
    maximum = max(points) or 1
    graph = " ".join(
        f"{35 + i * (width - 55) / max(len(points)-1, 1):.2f},{height-35 - value * (height-60) / maximum:.2f}"
        for i, value in enumerate(points)
    )
    markers = "".join(
        f'<text x="{35 + (item["round"]-1) * (width-55) / max(len(points)-1, 1):.1f}" y="15">'
        f'{html.escape(item["source"])} → {html.escape(item["target"])}</text>'
        for item in result["migrated"]["transfers"]
    )
    details = html.escape(json.dumps({
        "reference": result["reference"], "migrated_reference": result["migrated_reference"],
        "migrated_and_continuous_bitwise_equal": result["migration_bitwise_equal"],
        "host_transfers": result["migrated"]["transfers"], "recovery": result["recovery"],
        "pytorch": {key: val for key, val in result["pytorch"].items() if key != "run"},
    }, indent=2))
    document = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RUDRA Shared Training</title><style>
body{{color:#162b39;background:#f4f7f8;font:16px system-ui,sans-serif;margin:2rem auto;padding:0 1rem;max-width:1050px}}
table{{border-collapse:collapse;width:100%;font-size:0.9rem}} td,th{{padding:.65rem;text-align:left;border-bottom:1px solid #ccd7da}}
svg,pre{{max-width:100%;background:white;border:1px solid #ccd7da}} svg{{height:auto}} pre{{overflow:auto;padding:1rem}}
</style><h1>RUDRA Shared Training</h1><p>TEAM HIND · Phase 03.1 · local processes</p>
<table><thead><tr><th>Run</th><th>Rounds</th><th>Samples</th><th>Updates</th><th>Epoch</th><th>Worker mode</th>
<th>Compute overlap rounds</th><th>Peak tree RSS (MiB)</th><th>Loopback bytes</th></tr></thead><tbody>{rows}</tbody></table>
<h2>Migrated training loss by committed round</h2>
<svg viewBox="0 0 {width} {height}" role="img" aria-label="Measured training loss by committed round">
<path d="M35 25 V185 H680" fill="none" stroke="#53636b"/><text x="5" y="35">{maximum:.3f}</text>
<text x="12" y="185">0</text><text x="35" y="210">1</text><text x="660" y="210">{len(points)}</text>
<polyline points="{graph}" fill="none" stroke="#09696a" stroke-width="3"/>{markers}</svg>
<h2>Reference, migration and recovery evidence</h2><pre>{details}</pre></html>
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")
