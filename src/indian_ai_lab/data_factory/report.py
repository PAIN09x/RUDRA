"""Build an offline quality report from verified artifacts and measured telemetry."""

from __future__ import annotations

import base64
import html
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from indian_ai_lab.data_factory.artifacts import load_json, read_manifest, verify
from indian_ai_lab.data_factory.config import safe_path


def _table(labels: tuple[str, ...], rows: list[tuple[Any, ...]]) -> str:
    header = "".join(f"<th>{html.escape(str(label))}</th>" for label in labels)
    contents = "".join("<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{header}</tr></thead><tbody>{contents}</tbody></table>"


def _plot(path: Path, title: str, counts: dict[str, int], xlabel: str) -> str:
    fig = Figure(figsize=(7.5, max(2.6, 1.6 + len(counts) * 0.3)), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.set_title(title, loc="left", fontweight="bold", color="#18304a")
    if counts:
        names = list(counts)
        bars = ax.barh(names, [counts[name] for name in names], color="#327f76")
        ax.bar_label(bars, padding=4)
        ax.set_xlim(0, max(1, max(counts.values())) * 1.2)
        ax.invert_yaxis()
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel(xlabel)
    else:
        ax.text(0.5, 0.5, "No records in this category", transform=ax.transAxes, ha="center")
        ax.set_axis_off()
    fig.savefig(path, dpi=150, facecolor="white")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img alt="{html.escape(title)}" src="data:image/png;base64,{encoded}">'


def generate_report(root: Path, output: Path) -> dict[str, Any]:
    proof = verify(root)
    manifest = read_manifest(root, proof["fingerprint"])
    stats = load_json(safe_path(root, "statistics.json"))
    measurements = load_json(safe_path(root, "measurements.json"))
    charts_dir = output.parent / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)
    charts = [
        ("sources", "Retained files by source", stats["retained_source_counts"], "Files"),
        ("licenses", "Retained files by license", stats["license_counts"], "Files"),
        ("rejections", "Rejection reasons", stats["rejection_reasons"], "Files"),
        ("code_lengths", "Source file lengths", stats["line_buckets"], "Files per line-count range"),
        ("splits", "Records by dataset split", stats["split_counts"], "Records"),
    ]
    images = "\n".join(_plot(charts_dir / f"{name}.png", title, counts, units) for name, title, counts, units in charts)
    source_rows = [
        (row["source_id"], row["revision"], row["license_id"], stats["input_source_counts"][row["source_id"]]["processed"],
         stats["retained_source_counts"].get(row["source_id"], 0)) for row in manifest["sources"]
    ]
    summary = [
        ("Verification", proof["status"]), ("Parser", manifest["parser"]),
        ("Accepted", stats["accepted_count"]), ("Rejected", stats["rejected_count"]),
        ("Quarantined", stats["quarantined_count"]), ("Exact duplicates removed", stats["exact_duplicates"]),
        ("Near duplicates removed", stats["near_duplicates"]),
        ("Input bytes read", measurements["input_bytes_read"]), ("Export bytes checked", proof["total_bytes"]),
        ("Build seconds", measurements["seconds"]), ("Processed files per second", measurements["processed_files_per_second"]),
        ("Peak sampled process RSS (MiB)", measurements["peak_rss_mib"]),
        ("Private references screened", measurements["private_references_checked"]),
    ]
    split_rows = [
        (name, count, stats["split_group_counts"][name], f"{stats['split_ratios'][name]:.1%}")
        for name, count in stats["split_counts"].items()
    ]
    output.write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>TEAM HIND — RUDRA Dataset Factory</title>
<style>
body{{max-width:1050px;margin:44px auto;padding:0 22px;background:#f1f5f4;color:#19304a;font:16px system-ui}}
h1,h2{{line-height:1.2}}code{{overflow-wrap:anywhere}}table{{border-collapse:collapse;background:white;width:100%;margin-bottom:26px}}
th,td{{text-align:left;padding:9px 12px;border-bottom:1px solid #d8e4e1;overflow-wrap:anywhere}}th{{background:#d8e8e4}}
.plots{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:18px}}
img{{display:block;width:100%;height:auto;border:1px solid #d8e4e1}}
</style>
<header><h1>TEAM HIND — RUDRA Dataset Factory</h1>
<p>{html.escape(manifest['dataset_id'])} · {html.escape(manifest['dataset_version'])}</p>
<p>Dataset SHA-256 <code>{proof['fingerprint']}</code></p></header>
<main><h2>Build and verification</h2>{_table(('Measure', 'Value'), summary)}
<h2>Source and license provenance</h2>{_table(('Source', 'Revision', 'License', 'Processed', 'Retained'), source_rows)}
<h2>Group-isolated splits</h2>{_table(('Split', 'Records', 'Groups', 'Share'), split_rows)}
<div class="plots">{images}</div>
<h2>Limits of this pilot</h2>
<p>The small held-out splits exercise the pipeline. Quality and confidentiality checks use static heuristics.
Near-duplicate discovery searches bounded MinHash candidates with a Jaccard threshold of
{manifest['near_duplicate_settings']['jaccard_percent']}%. Dataset sizes are measured in files, lines and bytes.</p>
</main></html>
""", encoding="utf-8")
    return {"html_report": str(output), "charts": [str(charts_dir / f"{name}.png") for name, *_ in charts], **proof}
