"""Archive committed Connect source and reviewed evidence with SHA-256 checks."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
BASE = "bd967e5404a5059ce77758ca0d938281d93d03ce"
REPORT = "reports/phase05_2"
ARCHIVE = ROOT / REPORT / "RUDRA_PHASE_05_2_REVIEW.zip"
EXTENSIONS = {".md", ".toml", ".py", ".js", ".mjs", ".css", ".html", ".cs", ".ps1", ".json", ".png"}


def git(*args: str) -> bytes:
    return subprocess.check_output(["git", *args], cwd=ROOT, timeout=30)


def sha(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def main() -> None:
    head = git("rev-parse", "HEAD").decode().strip()
    paths = git("diff", "--name-only", "--diff-filter=ACM", BASE, head).decode().splitlines()
    source = {}
    for name in paths:
        scoped = (name.startswith(("src/", "tests/", "scripts/", "documentation/", f"{REPORT}/"))
                  or name in {"CURRENT_STATUS.md", "pyproject.toml"})
        if not scoped or Path(name).suffix not in EXTENSIONS:
            raise ValueError(f"Unexpected review path {name}")
        source[name] = git("show", f"{head}:{name}")
    for name in ("PHASE_05_2_FINAL_REPORT.md", "phase05_2_summary.json", "native_package_manifest.json",
                 "chromium-evidence.json"):
        if f"{REPORT}/{name}" not in source:
            raise ValueError(f"Commit the required evidence file {name} before archiving.")
    source["evidence/git-history.txt"] = git("log", "--format=%H %s", f"{BASE}..{head}")
    source["evidence/git-revisions.txt"] = f"Baseline {BASE}\nReview tree {head}\n".encode("ascii")
    checksums = {name: sha(content) for name, content in sorted(source.items())}
    manifest = "".join(f"{checksum}  {name}\n" for name, checksum in checksums.items())
    with ZipFile(ARCHIVE, "x", compression=ZIP_DEFLATED) as archive:
        for name, content in source.items():
            archive.writestr(name, content)
        archive.writestr("SHA256SUMS", manifest)
    with ZipFile(ARCHIVE) as archive:
        if (archive.testzip() or set(archive.namelist()) != {*checksums, "SHA256SUMS"}
                or any(sha(archive.read(name)) != digest for name, digest in checksums.items())):
            raise ValueError("Review archive integrity check failed.")
    print(f"{len(checksums)} files verified; archive SHA-256 {sha(ARCHIVE.read_bytes())}")


if __name__ == "__main__":
    main()
