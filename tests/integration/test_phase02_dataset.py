"""Exercise dataset publication, provenance, isolation, and streaming end to end."""

from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from indian_ai_lab.cli import main
from indian_ai_lab.data_factory import cli as dataset_cli
from indian_ai_lab.data_factory.artifacts import (
    Cursor,
    DatasetReader,
    file_entry,
    jsonl,
    read_manifest,
    verify,
    write_json,
)
from indian_ai_lab.data_factory.config import (
    FIXTURE_LICENSE,
    SCHEMA_VERSION,
    FactoryConfig,
    Limits,
    Source,
    canonical,
    digest,
    sha256,
)
from indian_ai_lab.data_factory.pipeline import build
from indian_ai_lab.data_factory.sources import BudgetExceeded

ROUTE = b"""\
def count_runs(values):
    counts = {}
    previous = None
    for current in values:
        if current != previous:
            counts[current] = counts.get(current, 0) + 1
        previous = current
    return sorted(counts.items(), key=lambda pair: (pair[1], pair[0]), reverse=True)
"""
HEIGHT = b"""\
class Height:
    def __init__(self, centimeters):
        self.centimeters = centimeters

    @classmethod
    def from_meters(cls, meters):
        return cls(meters * 100)
"""
UNRELATED = b"""\
from math import isqrt

def walk_diagonal(offset):
    return tuple((n, offset - n) for n in range(isqrt(offset) + 1) if (n + offset) % 3)
"""


def source(root: Path, name: str, files: dict[str, bytes], *, license_id: str = FIXTURE_LICENSE) -> Source:
    folder = root / name
    folder.mkdir()
    review = b"Original fixture for Phase 02 tests\n"
    (folder / "NOTICE").write_bytes(review)
    for path, code in files.items():
        (folder / path).write_bytes(code)
    return Source(name, "fixture", name, f"fixture/{name}", "v1", name, license_id, "NOTICE", sha256(review),
                  dict.fromkeys(files, ""))


def small_config(root: Path) -> FactoryConfig:
    return FactoryConfig("pilot", "1.0.0", (
        source(root, "alpha", {"route.py": ROUTE}),
        source(root, "beta", {"copy.py": ROUTE.replace(b"\n", b"\r\n"), "height.py": HEIGHT}),
        source(root, "gamma", {"rename.py": ROUTE.replace(b"current", b"item"), "diagonal.py": UNRELATED}),
        source(root, "delta", {"word.py": b"def has_number(text):\n    return any(char.isdecimal() for char in text)\n"}),
        source(root, "epsilon", {"angles.py": b"\nfrom math import radians\nANGLES = tuple(map(radians, range(0, 360, 15)))\n"}),
    ), limits=Limits(shard_records=1))


def test_rebuild_dedup_leakage_and_reader_restart(tmp_path: Path) -> None:
    config = small_config(tmp_path)
    one = build(config, tmp_path, tmp_path / "one")
    two = build(config, tmp_path, tmp_path / "two")
    assert one["fingerprint"] == two["fingerprint"]
    assert one["statistics"]["exact_duplicates"] == 1
    assert one["statistics"]["near_duplicates"] == 1
    assert one["statistics"]["accepted_count"] == 5
    root = tmp_path / "one" / "pilot"
    assert (root / "manifest.json").read_bytes() == (tmp_path / "two/pilot/manifest.json").read_bytes()
    rows = list(jsonl(root / "attribution.jsonl"))
    connected = [row for row in rows if row["source_id"] in {"alpha", "beta", "gamma"}]
    assert len({row["split"] for row in connected}) == 1
    assert all(one["split_counts"].values())
    reader = DatasetReader(root, "train", one["fingerprint"])
    first, following = next(reader.iter_from())
    all_rows = list(reader)
    assert first == all_rows[0]
    assert [row for row, _ in reader.iter_from(following)] == all_rows[1:]
    with pytest.raises(ValueError, match="identity"):
        next(reader.iter_from(Cursor("0" * 64, "train")))


def test_filters_quarantine_and_redacted_output(tmp_path: Path) -> None:
    secret_marker = "phase02-sensitive-canary"
    fixtures = {
        "correct.py": ROUTE, "bad_encoding.py": b"\xff", "bad_syntax.py": b"def broken(:\n",
        "large.py": b"#" * 600, "binary.py": b"\x00", "empty.py": b"# only a comment\n",
        "credentials_example.py": f"access_token = {secret_marker!r}\n".encode(),
        "person.py": b"# contact me@private.invalid\nx = 1234\n", "unsafe.py": b"import os\nos.system('true')\n",
        "other.txt": b"skip me", "license.py": b"# SPDX-License-Identifier: GPL-3.0-only\nx = 1\n",
    }
    accepted = source(tmp_path, "approved", fixtures)
    unapproved = source(tmp_path, "unapproved", {"unknown.py": HEIGHT}, license_id="Unknown")
    missing = source(tmp_path, "missing", {"a.py": HEIGHT})
    (tmp_path / "missing/NOTICE").unlink()
    config = FactoryConfig("filters", "1.0.0", (accepted, missing, unapproved), limits=Limits(file_bytes=400))
    progress = []
    result = build(config, tmp_path, tmp_path / "out", progress.append)
    assert result["statistics"]["accepted_count"] == 1
    assert result["statistics"]["rejected_count"] == 12
    assert result["statistics"]["quarantined_count"] == 6
    assert set(result["statistics"]["rejection_reasons"]) == {
        "binary_content", "credential_assignment", "empty_python", "file_license_review", "invalid_encoding",
        "invalid_syntax", "license_policy", "manual_safety_review", "missing_license_evidence", "oversized",
        "potential_pii", "wrong_extension",
    }
    for artifact in (tmp_path / "out/filters").rglob("*"):
        if artifact.is_file():
            assert secret_marker.encode() not in artifact.read_bytes()
    assert secret_marker not in json.dumps(progress)


def test_private_references_are_excluded_even_when_copied(tmp_path: Path) -> None:
    private = tmp_path / "datasets/evaluation_private/solutions"
    private.mkdir(parents=True)
    (private / "solution.py").write_bytes(ROUTE)
    references = source(tmp_path, "public", {"copied_private.py": ROUTE, "other.py": HEIGHT})
    config = FactoryConfig("privacy", "1.0.0", (references,), private_reference_dir="datasets/evaluation_private/solutions")
    result = build(config, tmp_path, tmp_path / "out")
    assert result["statistics"]["accepted_count"] == 1
    assert result["statistics"]["rejection_reasons"] == {"private_reference_overlap": 1}
    manifest = read_manifest(tmp_path / "out/privacy")
    assert manifest["private_screening_enabled"]
    assert "evaluation_private" not in json.dumps(manifest)
    with pytest.raises(ValueError, match="excluded"):
        replace(references, location="datasets/evaluation_private/solutions")


def test_unsafe_paths_symlinks_and_budgets(tmp_path: Path) -> None:
    safe = source(tmp_path, "approved", {"file.py": ROUTE})
    for path in ("../file.py", "C:/escape.py", "../../escape.py", "outer\\escape.py", "aux.py"):
        with pytest.raises(ValueError):
            replace(safe, files={path: ""})
    with pytest.raises(BudgetExceeded, match="Raw input"):
        build(FactoryConfig("budget", "1.0.0", (safe,), limits=Limits(raw_bytes=80)), tmp_path, tmp_path / "out")
    assert not (tmp_path / "out/budget").exists()
    assert not list((tmp_path / "out").glob(".staging-*"))
    link = tmp_path / "approved/link.py"
    try:
        link.symlink_to(tmp_path / "approved/file.py")
    except OSError:
        return  # Windows may require administrator permission for fixture symlinks.
    symlink_config = FactoryConfig("links", "1.0.0", (replace(safe, files={"link.py": ""}),))
    result = build(symlink_config, tmp_path, tmp_path / "out")
    assert result["statistics"]["rejection_reasons"] == {"unsafe_or_unreadable_path": 1}


def test_stop_before_publication_and_restart(tmp_path: Path) -> None:
    config = small_config(tmp_path)
    target = tmp_path / "out"

    def stop(event):
        if event["stage"] == "publishing":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        build(config, tmp_path, target, stop)
    assert not list(target.iterdir())
    summary = build(config, tmp_path, target)
    assert verify(target / "pilot", summary["fingerprint"])["status"] == "PASS"
    assert build(config, tmp_path, target)["fingerprint"] == summary["fingerprint"]


@pytest.mark.parametrize("tamper", ["manifest", "shard", "missing", "rehashed_overlap", "rehashed_schema"])
def test_manifest_verifies_structure_as_well_as_hashes(tmp_path: Path, tamper: str) -> None:
    config = small_config(tmp_path)
    build(config, tmp_path, tmp_path / "out")
    root = tmp_path / "out/pilot"
    manifest = read_manifest(root)
    if tamper == "manifest":
        manifest["accepted_count"] += 1
    elif tamper in {"shard", "missing", "rehashed_schema"}:
        entry = next(item for item in manifest["artifacts"] if item["path"].startswith("train/"))
        artifact = root / entry["path"]
        if tamper == "missing":
            artifact.unlink()
        elif tamper == "shard":
            artifact.write_bytes(artifact.read_bytes().replace(b"python", b"hacked", 1))
        else:
            row = next(jsonl(artifact))
            row["schema_version"] = "2.0.0"
            artifact.write_bytes(canonical(row) + b"\n")
            entry.update(file_entry(root, entry["path"], records=1))
    else:
        entry = next(item for item in manifest["artifacts"] if item["path"] == "attribution.jsonl")
        artifact = root / entry["path"]
        rows = list(jsonl(artifact))
        row = next(row for row in rows if row["source_id"] == "beta")
        row["split"] = "test" if row["split"] == "train" else "train"
        artifact.write_bytes(b"".join(canonical(row) + b"\n" for row in rows))
        entry.update(file_entry(root, entry["path"], records=len(rows)))
    if tamper.startswith("rehashed"):
        manifest["total_bytes"] = sum(artifact["size_bytes"] for artifact in manifest["artifacts"])
        manifest.pop("fingerprint")
        manifest["fingerprint"] = digest(manifest)
    write_json(root / "manifest.json", manifest)
    with pytest.raises(ValueError):
        verify(root)


def test_dataset_cli_and_offline_report(tmp_path: Path, capsys: pytest.CaptureFixture, monkeypatch: pytest.MonkeyPatch) -> None:
    config = small_config(tmp_path)
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps({"schema_version": SCHEMA_VERSION, **asdict(config)}), encoding="utf-8")
    monkeypatch.setattr(dataset_cli, "get_project_root", lambda: tmp_path)
    assert main(["dataset", "sources", "--config", str(path)]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 5
    assert main(["dataset", "build", "--config", str(path)]) == 0
    capture = capsys.readouterr()
    assert "Dataset Factory" in capture.err
    assert json.loads(capture.out)["status"] == "PASS"
    for command in ("inspect", "verify", "stats", "report"):
        assert main(["dataset", command, "--dataset-id", "pilot"]) == 0
    capsys.readouterr()
    assert main(["dataset", "sample", "--dataset-id", "pilot", "--limit", "1"]) == 0
    assert json.loads(capsys.readouterr().out)["language"] == "python"
    assert main(["dataset", "inspect", "--dataset-id", "../escape"]) == 1
    report = tmp_path / "reports/phase02/RUDRA_DATASET_REPORT.html"
    assert "data:image/png;base64," in report.read_text(encoding="utf-8")
    assert len(list((report.parent / "charts").glob("*.png"))) == 5
