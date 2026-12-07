"""Dataset configuration, canonical identities, and portable path validation."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

SCHEMA_VERSION = "1.0.0"
PIPELINE_VERSION = "1.0.0"
SPLITS = ("train", "validation", "test")
LICENSES = frozenset({"MIT", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0", "ISC"})
FIXTURE_LICENSE = "LicenseRef-TEAM-HIND-Original-Fixtures"
MAX_FILE_BYTES = 256 * 1024


def canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(value: Any) -> str:
    return sha256(canonical(value))


def is_hash(value: object, length: int = 64) -> bool:
    return isinstance(value, str) and len(value) == length and all(ch in "0123456789abcdef" for ch in value)


def identifier(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", value):
        raise ValueError("Invalid dataset or source identifier")
    if PureWindowsPath(value).is_reserved():
        raise ValueError("Reserved Windows identifier")
    return value


def relative_path(value: str) -> str:
    if not isinstance(value, str) or len(value) > 500:
        raise ValueError("Invalid relative path")
    for part in value.split("/"):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", part) or part in {".", ".."} or part.endswith("."):
            raise ValueError("Unsafe relative path")
        if PureWindowsPath(part).is_reserved():
            raise ValueError("Reserved Windows path component")
    return value


def safe_path(root: Path, value: str) -> Path:
    path = root
    for part in relative_path(value).split("/"):
        path = path / part
        if path.is_symlink() or path.is_junction():
            raise ValueError("Source or artifact path uses a symbolic link or junction")
    path.resolve().relative_to(root.resolve())
    return path


@dataclass(frozen=True)
class Limits:
    file_bytes: int = MAX_FILE_BYTES
    raw_bytes: int = 250 * 1024**2
    work_bytes: int = 1024**3
    min_disk_bytes: int = 128 * 1024**2
    max_records: int = 5_000
    max_files: int = 15_000
    seconds: int = 900
    shard_records: int = 128
    network_timeout: int = 10
    retries: int = 2
    max_lexical_tokens: int = 48_000
    near_candidates: int = 200

    def __post_init__(self) -> None:
        for key, value in asdict(self).items():
            if type(value) is not int or value < (0 if key in {"min_disk_bytes", "retries"} else 1):
                raise ValueError(f"Invalid limit {key}")
        if self.file_bytes > MAX_FILE_BYTES or self.raw_bytes > 250 * 1024**2 or self.retries > 4:
            raise ValueError("Configured input or retry limit exceeds the pilot ceiling")


@dataclass(frozen=True)
class Source:
    source_id: str
    kind: str
    family: str
    repository: str
    revision: str
    location: str
    license_id: str
    notice_path: str
    notice_sha256: str
    files: dict[str, str]

    def __post_init__(self) -> None:
        identifier(self.source_id)
        identifier(self.family)
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", self.repository):
            raise ValueError("Repository must have owner/name form")
        relative_path(self.repository)
        if self.kind not in {"fixture", "git", "github"}:
            raise ValueError("Unsupported source kind")
        if self.kind == "github":
            if self.location != self.repository:
                raise ValueError("GitHub location must match the approved repository")
        else:
            relative_path(self.location)
            if any(part.lower() in {"evaluation_private", "quarantine", ".git"} for part in self.location.split("/")):
                raise ValueError("Storage is excluded from ingestion")
        relative_path(self.notice_path)
        if not is_hash(self.notice_sha256):
            raise ValueError("A reviewed, pinned notice hash is required")
        if self.kind == "fixture":
            identifier(self.revision)
        elif not is_hash(self.revision, 40):
            raise ValueError("Repository revision must be a full Git commit ID")
        if not isinstance(self.files, dict) or not self.files:
            raise ValueError("An explicit file allowlist is required")
        for file, expected in self.files.items():
            relative_path(file)
            if self.kind != "fixture" and not is_hash(expected, 40):
                raise ValueError("Approved repository files require a pinned Git blob ID")
            if self.kind == "fixture" and expected and not is_hash(expected):
                raise ValueError("Invalid fixture SHA-256")

    @property
    def notice_ref(self) -> str:
        return f"LICENSE_NOTICES/{self.source_id}.txt"

    def provenance(self) -> dict[str, str]:
        return {
            "source_id": self.source_id, "kind": self.kind, "family": self.family,
            "repository": self.repository.lower(), "revision": self.revision,
            "license_id": self.license_id, "license_evidence": self.notice_ref,
            "notice_sha256": self.notice_sha256, "notice_url": self.url(self.notice_path),
        }

    def url(self, path: str) -> str:
        if self.kind == "fixture":
            return f"rudra-fixture://{self.source_id}/{self.revision}/{path}"
        return f"https://github.com/{self.repository.lower()}/blob/{self.revision}/{path}"


@dataclass(frozen=True)
class FactoryConfig:
    dataset_id: str
    version: str
    sources: tuple[Source, ...]
    limits: Limits = Limits()
    split_seed: int = 42
    near_threshold_percent: int = 85
    private_reference_dir: str | None = None

    def __post_init__(self) -> None:
        identifier(self.dataset_id)
        if not re.fullmatch(r"[0-9]+\.[0-9]+\.[0-9]+", self.version):
            raise ValueError("Dataset version must use major.minor.patch")
        if type(self.split_seed) is not int or type(self.near_threshold_percent) is not int:
            raise ValueError("Split seed and near-duplicate threshold must be integers")
        if not 60 <= self.near_threshold_percent <= 100:
            raise ValueError("Near-duplicate threshold must be between 60 and 100")
        ids = [source.source_id for source in self.sources]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("Source identifiers must be nonempty and unique")
        if self.private_reference_dir is not None:
            parts = relative_path(self.private_reference_dir).split("/")
            if parts[:2] != ["datasets", "evaluation_private"] or len(parts) < 3:
                raise ValueError("Private references must use a separate evaluation directory")

    @classmethod
    def read(cls, path: Path) -> FactoryConfig:
        with path.open("rb") as handle:
            raw = handle.read(MAX_FILE_BYTES + 1)
        if len(raw) > MAX_FILE_BYTES:
            raise ValueError("Factory configuration exceeds size limit")
        settings = json.loads(raw)
        version = settings.pop("schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError("Unsupported configuration schema version")
        sources = tuple(sorted((Source(**source) for source in settings.pop("sources")), key=lambda row: row.source_id))
        return cls(sources=sources, limits=Limits(**settings.pop("limits", {})), **settings)

    def identity(self) -> dict[str, Any]:
        settings = asdict(self)
        settings.pop("private_reference_dir")
        for source in settings["sources"]:
            source.pop("location")
        return settings
