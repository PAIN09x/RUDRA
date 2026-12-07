"""Read explicitly approved bytes without importing or executing source files."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import BinaryIO
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

import psutil

from indian_ai_lab.data_factory.config import (
    FIXTURE_LICENSE,
    LICENSES,
    Limits,
    Source,
    safe_path,
    sha256,
)


class Rejected(ValueError):
    """A sanitized rejection category suitable for aggregate logs."""

    def __init__(self, reason: str, quarantine: bool = False) -> None:
        super().__init__(reason)
        self.reason = reason
        self.quarantine = quarantine


class BudgetExceeded(RuntimeError):
    pass


class Budget:
    def __init__(self, limits: Limits, staging: Path) -> None:
        self.limits = limits
        self.staging = staging
        self.start = time.monotonic()
        self.raw_bytes = 0
        self.peak_rss = 0
        self.process = psutil.Process()

    def remaining(self) -> float:
        remaining = self.limits.seconds - (time.monotonic() - self.start)
        if remaining <= 0:
            raise BudgetExceeded("Dataset time budget exceeded")
        return remaining

    def check(self) -> None:
        self.remaining()
        working_bytes = sum(
            file.stat().st_size for folder in self.staging.iterdir()
            for file in ([folder] if folder.is_file() else folder.rglob("*")) if file.is_file()
        )
        if working_bytes > self.limits.work_bytes or shutil.disk_usage(self.staging).free < self.limits.min_disk_bytes:
            raise BudgetExceeded("Dataset disk budget exceeded")
        self.peak_rss = max(self.peak_rss, self.process.memory_info().rss)

    def read(self, stream: BinaryIO, cap: int) -> bytes:
        result = bytearray()
        read = getattr(stream, "read1", stream.read)
        while len(result) <= cap:
            self.remaining()
            block = read(min(16 * 1024, cap + 1 - len(result)))
            if not block:
                return bytes(result)
            self.raw_bytes += len(block)
            if self.raw_bytes > self.limits.raw_bytes:
                raise BudgetExceeded("Raw input byte budget exceeded")
            result.extend(block)
        raise Rejected("oversized")


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        fp.close()
        raise Rejected("unexpected_redirect", True)


def git_blob_id(content: bytes) -> str:
    identity = hashlib.sha1(usedforsecurity=False)
    identity.update(f"blob {len(content)}\0".encode("ascii"))
    identity.update(content)
    return identity.hexdigest()


def _read_github(source: Source, path: str, budget: Budget, cap: int) -> bytes:
    url = f"https://raw.githubusercontent.com/{source.repository}/{source.revision}/{path}"
    opener = build_opener(ProxyHandler({}), NoRedirect())
    request = Request(url, headers={"User-Agent": "TEAM-HIND-RUDRA-DatasetFactory/1", "Accept-Encoding": "identity"})
    for attempt in range(budget.limits.retries + 1):
        delay = float(2**attempt)
        try:
            with opener.open(request, timeout=min(budget.remaining(), budget.limits.network_timeout)) as stream:
                if stream.headers.get("Content-Encoding", "identity") != "identity":
                    raise Rejected("unexpected_content_encoding", True)
                return budget.read(stream, cap)
        except HTTPError as exc:
            exc.close()
            if exc.code == 404:
                raise Rejected("source_unavailable", True) from None
            if exc.code == 403 and not exc.headers.get("Retry-After"):
                raise BudgetExceeded("GitHub denied the request; build stopped") from None
            if exc.code in {403, 429}:
                retry = exc.headers.get("Retry-After", "")
                if not retry.isdigit() or int(retry) >= budget.remaining():
                    raise BudgetExceeded("GitHub rate limit; retry this build later") from None
                delay = max(delay, int(retry))
            elif exc.code < 500:
                raise Rejected("source_unavailable", True) from None
        except (URLError, TimeoutError, OSError):
            pass
        if attempt < budget.limits.retries:
            if delay >= budget.remaining():
                raise BudgetExceeded("Network retry would exceed dataset deadline")
            time.sleep(delay)
    raise BudgetExceeded("GitHub download retries exhausted; rerun the build")


def _read_git(root: Path, source: Source, path: str, budget: Budget, cap: int) -> bytes:
    repo = safe_path(root, source.location)
    command = ["git", "--no-replace-objects", "-C", str(repo)]

    def run(*args: str) -> bytes:
        try:
            result = subprocess.run(
                [*command, *args], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                timeout=min(budget.remaining(), budget.limits.network_timeout), check=True,
                env={**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"},
            )
        except (OSError, subprocess.SubprocessError):
            raise Rejected("git_object_unavailable", True) from None
        return result.stdout

    entry = run("ls-tree", source.revision, "--", path)
    if not entry.startswith((b"100644 blob ", b"100755 blob ")) or len(entry.splitlines()) != 1:
        raise Rejected("git_object_not_regular_file", True)
    reference = f"{source.revision}:{path}"
    if int(run("cat-file", "-s", reference)) > cap:
        raise Rejected("oversized")
    content = run("cat-file", "blob", reference)
    budget.raw_bytes += len(content)
    if budget.raw_bytes > budget.limits.raw_bytes:
        raise BudgetExceeded("Raw input byte budget exceeded")
    return content


def _read(root: Path, source: Source, path: str, budget: Budget, cap: int) -> bytes:
    if source.kind == "github":
        return _read_github(source, path, budget, cap)
    if source.kind == "git":
        return _read_git(root, source, path, budget, cap)
    try:
        file = safe_path(root, f"{source.location}/{path}")
        if not file.is_file():
            raise Rejected("missing_source", True)
        if file.stat().st_size > cap:
            raise Rejected("oversized")
        with file.open("rb") as handle:
            return budget.read(handle, cap)
    except (OSError, ValueError) as exc:
        if isinstance(exc, Rejected):
            raise
        raise Rejected("unsafe_or_unreadable_path", True) from None


def notice(root: Path, source: Source, budget: Budget) -> bytes:
    allowed = {FIXTURE_LICENSE} if source.kind == "fixture" else LICENSES
    if source.license_id not in allowed:
        raise Rejected("license_policy", True)
    try:
        content = _read(root, source, source.notice_path, budget, min(budget.limits.file_bytes, 32 * 1024))
    except Rejected:
        raise Rejected("missing_license_evidence", True) from None
    if not content.strip() or sha256(content) != source.notice_sha256:
        raise Rejected("license_evidence_mismatch", True)
    return content


def read_python(root: Path, source: Source, path: str, budget: Budget) -> bytes:
    parts = path.lower().split("/")
    if any(part.startswith(".") or part in {"evaluation_private", "quarantine", "secrets", "credentials"} for part in parts):
        raise Rejected("sensitive_path", True)
    if not path.endswith(".py"):
        raise Rejected("wrong_extension")
    content = _read(root, source, path, budget, budget.limits.file_bytes)
    expected = source.files[path]
    if source.kind == "fixture":
        actual = sha256(content)
    else:
        actual = git_blob_id(content)
    if expected and actual != expected:
        raise Rejected("source_hash_mismatch", True)
    return content
