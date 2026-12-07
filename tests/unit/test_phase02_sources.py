"""Check source bounds, static similarity signals, and pinned local Git ingestion."""

from __future__ import annotations

import io
import subprocess
from pathlib import Path
from urllib.error import HTTPError

import pytest

from indian_ai_lab.data_factory.config import FactoryConfig, Limits, Source, sha256
from indian_ai_lab.data_factory.filtering import band_keys, lexical_shingles
from indian_ai_lab.data_factory.pipeline import build
from indian_ai_lab.data_factory.sources import (
    Budget,
    BudgetExceeded,
    Rejected,
    git_blob_id,
    read_python,
)
from indian_ai_lab.utils.validation import get_project_root


def test_structure_similarity_handles_spacing_renames_and_small_edits() -> None:
    fixture = get_project_root() / "fixtures/phase02/original"
    code = (fixture / "collections/breadth_first.py").read_text(encoding="utf-8")
    exact_structure, _ = lexical_shingles(code, 2000)
    for variant in (code, code.replace("origin", "anchor"), code.replace("elif ", "elif    ") + "\n# Extra notes\n"):
        assert lexical_shingles(variant, 2000)[0] == exact_structure
    small_edit, _ = lexical_shingles(code.replace("while frontier:", "while frontier and parents:"), 2000)
    unrelated, _ = lexical_shingles((fixture / "numerics/frequency.py").read_text(encoding="utf-8"), 2000)
    similarity = len(exact_structure & small_edit) / len(exact_structure | small_edit)
    assert 0.85 <= similarity < 1
    assert set(band_keys(exact_structure)) & set(band_keys(small_edit))
    assert len(exact_structure & unrelated) / len(exact_structure | unrelated) < 0.5


def test_read_bound_and_rate_limit_stop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from indian_ai_lab.data_factory import sources

    stage = tmp_path / "stage"
    stage.mkdir()

    class Reader(io.BytesIO):
        def read1(self, n=-1):
            assert 0 < n <= 16 * 1024
            return super().read1(n)

    budget = Budget(Limits(), stage)
    with pytest.raises(Rejected, match="oversized"):
        budget.read(Reader(b"#" * 200_000), 64_000)
    assert budget.raw_bytes == 64_001

    class RateLimited:
        def open(self, request, timeout):
            assert request.full_url.startswith("https://raw.githubusercontent.com/example/project/")
            assert 0 < timeout <= 2
            raise HTTPError(request.full_url, 429, "rate limited", {"Retry-After": "120"}, io.BytesIO())

    monkeypatch.setattr(sources, "build_opener", lambda *args: RateLimited())
    source = Source("example", "github", "example", "example/project", "1" * 40, "example/project",
                    "MIT", "LICENSE", "2" * 64, {"module.py": "3" * 40})
    with pytest.raises(BudgetExceeded, match="rate limit"):
        read_python(tmp_path, source, "module.py", Budget(Limits(seconds=2), stage))


def test_local_git_reads_pinned_blobs_without_worktree_code_execution(tmp_path: Path) -> None:
    repo = tmp_path / "local"
    repo.mkdir()
    code = b"def measure(distance):\n    return abs(distance)\n"
    notice = b"Reviewed test fixture notice\n"
    (repo / "module.py").write_bytes(code)
    (repo / "LICENSE").write_bytes(notice)

    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(repo), *args], check=True, text=True, capture_output=True).stdout.strip()

    git("init")
    git("add", "LICENSE", "module.py")
    git("-c", "user.name=RUDRA Test", "-c", "user.email=test@example.com", "-c", "core.autocrlf=false",
        "commit", "-m", "Controlled dataset source")
    revision = git("rev-parse", "HEAD")
    (repo / "module.py").write_bytes(b"raise RuntimeError('this working-tree file is deliberately excluded')\n")
    source = Source("local", "git", "local", "example/local", revision, "local", "MIT", "LICENSE", sha256(notice),
                    {"module.py": git_blob_id(code)})
    result = build(FactoryConfig("local_git", "1.0.0", (source,)), tmp_path, tmp_path / "out")
    assert result["split_counts"]["train"] == 1
    shard = tmp_path / "out/local_git/train/00000.jsonl"
    assert b"def measure" in shard.read_bytes()
    assert b"deliberately excluded" not in shard.read_bytes()
