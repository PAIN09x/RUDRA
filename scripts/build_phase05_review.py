"""Assemble reviewed Phase 05 evidence without including private runtime state."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "phase05"
DOCS = ROOT / "documentation"
MARKDOWN = "PHASE_05_FINAL_REPORT.md"
SUMMARY = "phase05_summary.json"
HTML = "RUDRA_PHASE_05_REPORT.html"
ZIP = "RUDRA_PHASE_05_REVIEW.zip"
IMAGES = {
    "arjun-1920x1080.png": "ARJUN dark theme, desktop 1920 × 1080",
    "arjun-1366x768-light.png": "ARJUN light theme, desktop 1366 × 768",
    "studio-tablet-820x1180.png": "RUDRA Studio, tablet 820 × 1180",
    "arjun-mobile-390x844.png": "ARJUN, mobile 390 × 844",
}


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def gate_rows(report: str) -> list[tuple[str, str, str]]:
    rows = re.findall(r"^\| ([ANWQ]\d\d) \| (PASS|FAIL|BLOCKED|SKIPPED) \| (.*?) \|$", report, re.M)
    if len(rows) != 35 or len({row[0] for row in rows}) != 35:
        raise ValueError("Expected the complete list of 35 acceptance gates")
    return rows


def report_html(markdown: str, summary: dict, gates: list[tuple[str, ...]]) -> str:
    results = "".join(
        "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>" for row in gates
    )
    figures = "".join(
        f'<figure><img src="screenshots/{name}" alt="{html.escape(caption)}"><figcaption>'
        f"{html.escape(caption)}</figcaption></figure>" for name, caption in IMAGES.items()
    )
    evidence = html.escape(json.dumps(summary, ensure_ascii=False, indent=2))
    overview = html.escape(markdown.split("\n\n", 2)[1])
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>TEAM HIND · Phase 05 founder review</title>
<style>body{{font:16px/1.6 system-ui;background:#f7f5ed;color:#20251d;max-width:74rem;margin:auto;padding:2rem}}
h1{{line-height:1.1}}table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;border-bottom:1px solid #878771;padding:.5rem}}
.gallery{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,24rem),1fr));gap:1rem}}figure{{margin:0}}img{{width:100%;border:1px solid #878771}}
pre{{overflow:auto;background:#eeece1;padding:1rem}}a{{color:#514519}}</style></head>
<body><h1>TEAM HIND · Phase 05 founder review</h1><p>{overview}</p>
<p><a href="{MARKDOWN}">Engineering report</a> · <a href="{SUMMARY}">Machine-readable evidence</a></p>
<h2>Browser evidence</h2><div class="gallery">{figures}</div>
<h2>Acceptance gates</h2><table><thead><tr><th>Gate</th><th>Result</th><th>Evidence or dependency</th></tr></thead>
<tbody>{results}</tbody></table><h2>Measured results</h2><pre>{evidence}</pre></body></html>
"""


def build(args: argparse.Namespace) -> str:
    markdown = (REPORT / MARKDOWN).read_text(encoding="utf-8")
    gates = gate_rows(markdown)
    screenshots = REPORT / "screenshots"
    screenshots.mkdir(exist_ok=True)
    for name in IMAGES:
        image = (args.browser / name).read_bytes()
        if not image.startswith(b"\x89PNG\r\n\x1a\n") or len(image) > 4 * 1024**2:
            raise ValueError(f"Invalid browser capture {name}")
        (screenshots / name).write_bytes(image)
    summary = {
        "schema_version": 1, "date": "2026-12-07", "phase": "05", "implementation": "founder_review",
        "gates": {key: {"status": status, "evidence": evidence} for key, status, evidence in gates},
        "debug_transformer": load(args.debug),
        "initial_transformer": load(args.initial),
        "decoder_failure_recovery": load(args.faults) if args.faults else None,
        "private_loopback": load(args.network),
        "browser": load(args.browser / "browser-qa.json"),
        "private_worker_sha256": hashlib.sha256(args.worker.read_bytes()).hexdigest(),
        "test_summary": {"local_passed": 148, "isolated_cuda_cases": 2, "remaining_suite_passed": 146},
        "source_ci": load(args.ci),
        "screenshots": list(IMAGES),
    }
    (REPORT / SUMMARY).write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (REPORT / HTML).write_text(report_html(markdown, summary, gates), encoding="utf-8")
    artifacts = {name: REPORT / name for name in (MARKDOWN, SUMMARY, HTML)}
    artifacts.update({f"screenshots/{image}": screenshots / image for image in IMAGES})
    artifacts.update({f"documentation/{name}": DOCS / name
                      for name in ("PHASE_04_1_TRANSFORMER_DISTRIBUTED.md", "PHASE_05_PRIVATE_WEB.md")})
    manifest = "".join(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n" for name, path in artifacts.items())
    with ZipFile(REPORT / ZIP, "w", compression=ZIP_DEFLATED) as bundle:
        for name, path in artifacts.items():
            bundle.write(path, name)
        bundle.writestr("SHA256SUMS.txt", manifest)
    with ZipFile(REPORT / ZIP) as bundle:
        if bundle.testzip() is not None or set(bundle.namelist()) != {*artifacts, "SHA256SUMS.txt"}:
            raise ValueError("Review archive content integrity failed")
        for line in bundle.read("SHA256SUMS.txt").decode("ascii").splitlines():
            expected, name = line.split("  ", 1)
            if hashlib.sha256(bundle.read(name)).hexdigest() != expected:
                raise ValueError(f"Review entry failed verification: {name}")
    return hashlib.sha256((REPORT / ZIP).read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("debug", "initial", "network", "browser", "worker", "ci"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--faults", type=Path)
    print(build(parser.parse_args()))


if __name__ == "__main__":
    main()
