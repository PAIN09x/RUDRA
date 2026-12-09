"""Build the local Phase 06 source and sanitized-evidence archive."""

from __future__ import annotations

import hashlib
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = Path("reports/phase06")
BASE = "9be5902"
ARCHIVE = "RUDRA_PHASE_06_REVIEW.zip"


def build() -> None:
    git = subprocess.run(["git", "diff", "--name-only", "--diff-filter=AM", f"{BASE}..HEAD"],
                         cwd=ROOT, check=True, capture_output=True, text=True)
    paths = {
        Path(name) for name in git.stdout.splitlines()
        if name == "CURRENT_STATUS.md" or name.startswith(("src/", "scripts/", "tests/", "documentation/PHASE_06_"))
    }
    for pattern in ("*.md", "*.json", "screenshots/*.png"):
        paths.update(path.relative_to(ROOT) for path in (ROOT / REPORT).glob(pattern))
    for required in ("PHASE_06_FINAL_REPORT.md", "phase06_summary.json"):
        if REPORT / required not in paths:
            raise ValueError(f"The archive requires {required}")
    target = ROOT / REPORT / ARCHIVE
    stage = target.with_suffix(".tmp")
    expected = {}
    with zipfile.ZipFile(stage, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(paths):
            if path.suffix not in {".py", ".js", ".mjs", ".ps1", ".html", ".md", ".json", ".png"}:
                raise ValueError(f"Unexpected review artifact {path}")
            source = (ROOT / path).resolve()
            if not source.is_relative_to(ROOT):
                raise ValueError("Review input escapes the repository")
            name = path.as_posix()
            data = source.read_bytes()
            expected[name] = hashlib.sha256(data).hexdigest()
            bundle.writestr(name, data)
        manifest = "".join(f"{digest}  {name}\n" for name, digest in expected.items())
        bundle.writestr("SHA256SUMS.txt", manifest)
    with zipfile.ZipFile(stage) as bundle:
        if bundle.testzip() or set(bundle.namelist()) != {*expected, "SHA256SUMS.txt"}:
            raise ValueError("Review archive index failed verification")
        for name, digest in expected.items():
            if hashlib.sha256(bundle.read(name)).hexdigest() != digest:
                raise ValueError(f"Review archive SHA-256 mismatch for {name}")
    stage.replace(target)
    print(f"Verified {len(expected)} files in {target.name}")


if __name__ == "__main__":
    build()
