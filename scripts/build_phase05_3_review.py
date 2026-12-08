"""Bundle committed Phase 05.3 source, tests and reviewed evidence with SHA-256 checksums."""

import hashlib
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
BASE = "af97764"
REPORT = Path("reports/phase05_3")
OUTPUT = ROOT / REPORT / "RUDRA_PHASE_05_3_REVIEW.zip"


def git(*arguments: str) -> bytes:
    return subprocess.check_output(["git", *arguments], cwd=ROOT, timeout=30)


def main() -> None:
    paths = (git("diff", "--name-only", "--diff-filter=AM", BASE, "HEAD", "--", "CURRENT_STATUS.md",
                 "deployment/phase05_3", "documentation/PHASE_05_3_RUDRA_OWN_NETWORK.md", "scripts",
                 "src/indian_ai_lab", "tests", str(REPORT.as_posix())).decode("utf-8").splitlines())
    names = {(REPORT / "PHASE_05_3_FINAL_REPORT.md").as_posix(), (REPORT / "phase05_3_summary.json").as_posix()}
    if not names.issubset(paths):
        raise ValueError("Commit the report and measured evidence before building the review archive.")
    records = {path: git("show", f"HEAD:{path}") for path in paths}
    records["GIT_RECORD.txt"] = (
        b"Phase baseline\n" + git("rev-parse", BASE) + b"\nReview revision\n" + git("rev-parse", "HEAD")
        + b"\nPhase commits\n" + git("log", "--format=%h %s", f"{BASE}..HEAD")
        + b"\nFiles\n" + git("diff", "--name-status", BASE, "HEAD")
    )
    checksums = "".join(f"{hashlib.sha256(payload).hexdigest()}  {path}\n" for path, payload in sorted(records.items()))
    with ZipFile(OUTPUT, "x", compression=ZIP_DEFLATED) as archive:
        for path, payload in sorted(records.items()):
            archive.writestr(path, payload)
        archive.writestr("SHA256SUMS.txt", checksums)
    with ZipFile(OUTPUT) as archive:
        if archive.testzip() is not None or any(archive.read(path) != payload for path, payload in records.items()):
            raise ValueError("Review archive verification failed.")
    with OUTPUT.open("rb") as stream:
        print(f"{hashlib.file_digest(stream, 'sha256').hexdigest()}  {OUTPUT.name}")


if __name__ == "__main__":
    main()
