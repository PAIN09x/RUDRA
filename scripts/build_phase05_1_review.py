"""Build the Phase 05.1 source and sanitized evidence archive."""

from __future__ import annotations

import argparse
import hashlib
import html
import io
import json
import re
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports" / "phase05_1"
BASE = "03f8ab94a44b5cd39f0173873682213b108e7afb"
MARKDOWN = "PHASE_05_1_FINAL_REPORT.md"
SUMMARY = "phase05_1_summary.json"
REPORT_HTML = "RUDRA_PHASE_05_1_REPORT.html"
ARCHIVE = "RUDRA_PHASE_05_1_REVIEW.zip"
SCREENSHOTS = {
    "arjun-1920x1080": "ARJUN dark theme",
    "arjun-1366x768-light": "ARJUN light theme",
    "arjun-mobile-390x844": "ARJUN mobile",
    "studio-tablet-820x1180": "Studio overview",
    "studio-worker-network": "Worker network",
    "studio-host-management": "Host management",
    "studio-training-center": "Training center",
}


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT, timeout=30)


def source_files(tip: str) -> dict[str, bytes]:
    scope = ["src", "tests", "configs", "pyproject.toml", "requirements-ci.txt", ".github/workflows", "AGENTS.md", "PROJECT_RULES.md"]
    changed = git("diff", "--name-only", BASE, tip).decode().splitlines()
    scope.extend(name for name in changed if name.startswith(("scripts/", "documentation/")))
    scope.extend(("scripts/run_phase05.ps1", "scripts/run_phase05_tests.ps1", "scripts/start_arjun_web.ps1",
                  "scripts/stop_arjun_web.ps1", "scripts/verify_decoder_failures.py"))
    scope.extend(("documentation/ARCHITECTURE.md", "documentation/PHASE_04_1_TRANSFORMER_DISTRIBUTED.md",
                  "documentation/PHASE_05_PRIVATE_WEB.md"))
    scope.extend(("CURRENT_STATUS.md", "DEVELOPMENT_ROADMAP.md", "README.md"))
    with ZipFile(io.BytesIO(git("archive", "--format=zip", tip, "--", *scope))) as archive:
        return {name: archive.read(name) for name in archive.namelist() if not name.endswith("/")}


def build(args: argparse.Namespace) -> str:
    markdown = (REPORT / MARKDOWN).read_text(encoding="utf-8")
    summary = json.loads((REPORT / SUMMARY).read_text(encoding="utf-8"))
    gates = re.findall(r"^\| ([MHNWQ]\d\d) \| (PASS|FAIL|BLOCKED|SKIPPED) \| (.*?) \|$", markdown, re.M)
    expected = {f"{category}{index:02d}" for category, size in zip("MHNWQ", (8, 4, 8, 10, 7), strict=True)
                for index in range(1, size + 1)}
    if len(gates) != len(expected) or {gate for gate, _, _ in gates} != expected or any(
        summary["gates"][gate]["status"] != status for gate, status, _ in gates
    ):
        raise ValueError("Review the 37 acceptance gates in the report and summary")
    tip = git("rev-parse", "HEAD").decode().strip()
    artifacts = source_files(tip)
    for name in (MARKDOWN, SUMMARY):
        artifacts[name] = (REPORT / name).read_bytes()
    artifacts["evidence/git-log.txt"] = git("log", "--format=%H %s", f"{BASE}..{tip}")
    artifacts["evidence/git-diff-stat.txt"] = git("diff", "--stat", BASE, tip)
    artifacts["evidence/git-identities.txt"] = f"Phase 05 baseline {BASE}\nReview tree {tip}\n".encode("ascii")
    with ZipFile(args.worker) as worker:
        artifacts["evidence/worker-manifest.json"] = worker.read("manifest.json")
    for name, filename in args.evidence:
        if not re.fullmatch(r"[a-zA-Z0-9_.-]+\.json", name):
            raise ValueError("Evidence requires a simple JSON filename")
        data = json.loads(Path(filename).read_text(encoding="utf-8-sig"))
        artifacts[f"evidence/{name}"] = (json.dumps(data, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

    figures = []
    for name, caption in SCREENSHOTS.items():
        source = args.browser / f"{name}.png"
        if not source.is_file():
            if summary["gates"]["Q07"]["status"] == "PASS":
                raise ValueError(f"Required screenshot missing: {name}")
            continue
        payload = source.read_bytes()
        if not payload.startswith(b"\x89PNG\r\n\x1a\n") or len(payload) > 4 * 1024**2:
            raise ValueError(f"Unexpected screenshot format: {name}")
        relative = f"screenshots/{name}.png"
        destination = REPORT / relative
        destination.parent.mkdir(exist_ok=True)
        if not destination.exists():
            destination.write_bytes(payload)
        elif destination.read_bytes() != payload:
            raise ValueError(f"Screenshot already exists with different content: {name}")
        artifacts[relative] = payload
        figures.append(f'<figure><img src="{relative}" alt="{caption}"><figcaption>{caption}</figcaption></figure>')
    video = args.browser / "browser-walkthrough.webm"
    video_link = ""
    if video.is_file():
        if video.stat().st_size > 8 * 1024**2:
            raise ValueError("Browser walkthrough exceeds the review size limit")
        artifacts["browser-walkthrough.webm"] = video.read_bytes()
        local_video = REPORT / "browser-walkthrough.webm"
        if not local_video.exists():
            local_video.write_bytes(artifacts["browser-walkthrough.webm"])
        elif local_video.read_bytes() != artifacts["browser-walkthrough.webm"]:
            raise ValueError("The report already has a different walkthrough recording")
        video_link = '<p><a href="browser-walkthrough.webm">Browser walkthrough</a></p>'

    rows = "".join("<tr>" + "".join(f"<td>{html.escape(value)}</td>" for value in row) + "</tr>" for row in gates)
    page = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RUDRA Phase 05.1 founder review</title>
<style>body{{margin:auto;max-width:76rem;padding:2rem;background:#f7f5ed;color:#222719;font:16px/1.55 system-ui}}
table{{border-collapse:collapse;width:100%}}td,th{{text-align:left;padding:.5rem;border-bottom:1px solid #aaa}}
figure{{margin:0}}img{{width:100%;border:1px solid #aaa}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}
.gallery{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,24rem),1fr));gap:1rem}}</style>
<h1>RUDRA Phase 05.1 founder review</h1><p><a href="{MARKDOWN}">Engineering report</a> · <a href="{SUMMARY}">Machine-readable summary</a></p>
<h2>Browser captures</h2>{video_link}<div class="gallery">{''.join(figures)}</div>
<h2>Acceptance gates</h2><table><thead><tr><th>Gate</th><th>Status</th><th>Evidence</th></tr></thead><tbody>{rows}</tbody></table>
<h2>Measured results</h2><pre>{html.escape(json.dumps(summary, indent=2, ensure_ascii=False))}</pre></html>"""
    artifacts[REPORT_HTML] = page.encode("utf-8")
    (REPORT / REPORT_HTML).write_bytes(artifacts[REPORT_HTML])
    manifest = {name: hashlib.sha256(content).hexdigest() for name, content in sorted(artifacts.items())}
    archive = REPORT / ARCHIVE
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        for name, content in artifacts.items():
            bundle.writestr(name, content)
        bundle.writestr("SHA256SUMS", "".join(f"{value}  {key}\n" for key, value in manifest.items()))
    with ZipFile(archive) as bundle:
        if bundle.testzip() or set(bundle.namelist()) != {*manifest, "SHA256SUMS"} or any(
            hashlib.sha256(bundle.read(name)).hexdigest() != checksum for name, checksum in manifest.items()
        ):
            raise ValueError("Archive integrity verification failed")
    return hashlib.sha256(archive.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--browser", required=True, type=Path)
    parser.add_argument("--evidence", nargs=2, action="append", default=[], metavar=("NAME", "PATH"))
    print(build(parser.parse_args()))


if __name__ == "__main__":
    main()
