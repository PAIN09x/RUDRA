"""Versioned sharded exports, manifest verification, and a resumable record reader."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from indian_ai_lab.data_factory.config import (
    FIXTURE_LICENSE,
    LICENSES,
    MAX_FILE_BYTES,
    PIPELINE_VERSION,
    SCHEMA_VERSION,
    SPLITS,
    canonical,
    digest,
    identifier,
    is_hash,
    relative_path,
    safe_path,
    sha256,
)

MAX_JSON_LINE = MAX_FILE_BYTES * 7
MAX_MANIFEST_BYTES = MAX_FILE_BYTES * 8
ATTRIBUTION_FIELDS = (
    "record_id", "source_id", "repository", "source_family", "source_url", "source_revision",
    "original_path", "license_id", "license_evidence", "raw_sha256", "normalized_sha256",
    "duplicate_group", "split_group", "split",
)
QUALITY_FIELDS = {"lines", "characters", "lexical_tokens", "functions", "classes", "docstrings"}
RECORD_FIELDS = {*ATTRIBUTION_FIELDS, "schema_version", "language", "attribution_ref", "byte_length", "code", "quality"}


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON keys in dataset artifact")
    return result


def load_json(path: Path) -> dict[str, Any]:
    with path.open("rb") as handle:
        data = handle.read(MAX_MANIFEST_BYTES + 1)
    if len(data) > MAX_MANIFEST_BYTES:
        raise ValueError("Dataset metadata exceeds size limit")
    result = json.loads(data, object_pairs_hook=_keys)
    if not isinstance(result, dict):
        raise ValueError("Dataset metadata must be a JSON object")
    return result


def jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("rb") as stream:
        while line := stream.readline(MAX_JSON_LINE + 1):
            if len(line) > MAX_JSON_LINE or not line.endswith(b"\n"):
                raise ValueError("JSONL record exceeds size limit or lacks a record terminator")
            result = json.loads(line, object_pairs_hook=_keys)
            if not isinstance(result, dict):
                raise ValueError("JSONL record must be an object")
            yield result


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_bytes(canonical(value) + b"\n")


def file_entry(root: Path, relative: str, *, records: int | None = None) -> dict[str, Any]:
    file = safe_path(root, relative)
    entry = {"path": relative, "size_bytes": file.stat().st_size, "sha256": file_sha256(file)}
    if records is not None:
        entry["records"] = records
    return entry


def _artifact(root: Path, entry: dict[str, Any]) -> Path:
    path = safe_path(root, entry["path"])
    if not path.is_file() or path.stat().st_size != entry["size_bytes"]:
        raise ValueError("Dataset artifact missing or unexpected size")
    if file_sha256(path) != entry["sha256"]:
        raise ValueError("Dataset artifact SHA-256 mismatch")
    return path


def record_id(row: dict[str, Any]) -> str:
    return digest([row[field] for field in ("source_id", "repository", "source_revision", "original_path", "raw_sha256")])


def _provenance(row: dict[str, Any], sources: dict[str, Any]) -> None:
    for field in ("record_id", "raw_sha256", "normalized_sha256", "duplicate_group", "split_group"):
        if not is_hash(row[field]):
            raise ValueError(f"Invalid record {field}")
    path = relative_path(row["original_path"])
    if row["split"] not in SPLITS or not path.endswith(".py") or row["record_id"] != record_id(row):
        raise ValueError("Invalid record identity")
    source = sources.get(row["source_id"])
    if source is None:
        raise ValueError("Missing record source provenance")
    pairs = (
        ("repository", "repository"), ("source_revision", "revision"), ("source_family", "family"),
        ("license_id", "license_id"), ("license_evidence", "license_evidence"),
    )
    if any(row[field] != source[key] for field, key in pairs):
        raise ValueError("Inconsistent record source provenance")
    expected = (
        f"rudra-fixture://{source['source_id']}/{source['revision']}/{path}"
        if source["kind"] == "fixture"
        else f"https://github.com/{source['repository']}/blob/{source['revision']}/{path}"
    )
    if not isinstance(row["source_url"], str) or row["source_url"] != expected:
        raise ValueError("Invalid source URL")


def validate_record(row: dict[str, Any], sources: dict[str, Any]) -> None:
    if set(row) != RECORD_FIELDS or row["schema_version"] != SCHEMA_VERSION or row["language"] != "python":
        raise ValueError("Unsupported or invalid source record schema")
    _provenance(row, sources)
    if row["attribution_ref"] != row["record_id"] or row["duplicate_group"] != row["record_id"]:
        raise ValueError("Record must refer to its own representative and attribution entry")
    if not isinstance(row["code"], str) or "\r" in row["code"] or "\0" in row["code"]:
        raise ValueError("Invalid normalized source text")
    code = row["code"].encode("utf-8")
    if sha256(code) != row["normalized_sha256"] or len(code) > MAX_FILE_BYTES:
        raise ValueError("Normalized record content mismatch")
    if type(row["byte_length"]) is not int or not len(code) <= row["byte_length"] <= MAX_FILE_BYTES:
        raise ValueError("Invalid raw record size")
    quality = row["quality"]
    if not isinstance(quality, dict) or set(quality) != QUALITY_FIELDS:
        raise ValueError("Unsupported quality fields")
    if any(type(value) is not int or value < 0 for value in quality.values()):
        raise ValueError("Invalid quality indicator")
    if quality["lines"] != len(row["code"].splitlines()) or quality["characters"] != len(row["code"]):
        raise ValueError("Inconsistent source length indicators")


def read_manifest(root: Path, expected_identity: str | None = None) -> dict[str, Any]:
    manifest = load_json(safe_path(root, "manifest.json"))
    for kind in ("schema_version", "pipeline_version"):
        if manifest.get(kind) != (SCHEMA_VERSION if kind == "schema_version" else PIPELINE_VERSION):
            raise ValueError("Unsupported manifest schema or pipeline version")
    identifier(manifest["dataset_id"])
    fingerprint = manifest.pop("fingerprint", None)
    if digest(manifest) != fingerprint or (expected_identity is not None and fingerprint != expected_identity):
        raise ValueError("Dataset manifest fingerprint mismatch")
    manifest["fingerprint"] = fingerprint
    if digest(manifest["configuration"]) != manifest["configuration_sha256"]:
        raise ValueError("Dataset configuration hash mismatch")
    return manifest


def _sources(manifest: dict[str, Any], artifacts: dict[str, dict[str, Any]]) -> dict[str, Any]:
    sources: dict[str, Any] = {}
    for row in manifest["sources"]:
        source = identifier(row["source_id"])
        if source in sources or row["kind"] not in {"fixture", "git", "github"}:
            raise ValueError("Invalid source provenance in manifest")
        relative_path(row["repository"])
        identifier(row["family"])
        if row["kind"] == "fixture":
            identifier(row["revision"])
            allowed = {FIXTURE_LICENSE}
        else:
            if not is_hash(row["revision"], 40):
                raise ValueError("Unpinned repository revision")
            allowed = LICENSES
        evidence = row["license_evidence"]
        if (row["license_id"] not in allowed or evidence != f"LICENSE_NOTICES/{source}.txt"
                or evidence not in artifacts or artifacts[evidence]["sha256"] != row["notice_sha256"]):
            raise ValueError("Missing or unapproved license provenance")
        sources[source] = row
    return sources


def verify(root: Path, expected_identity: str | None = None) -> dict[str, Any]:
    manifest = read_manifest(root, expected_identity)
    artifacts = {row["path"]: row for row in manifest["artifacts"]}
    if len(artifacts) != len(manifest["artifacts"]) or len(artifacts) > 20_000:
        raise ValueError("Duplicate or excessive manifest artifacts")
    if not {"statistics.json", "attribution.jsonl", "rejections.jsonl"} <= artifacts.keys():
        raise ValueError("Manifest is missing required index artifacts")
    bytes_on_disk = 0
    for path, meta in artifacts.items():
        if (type(meta["size_bytes"]) is not int or meta["size_bytes"] < 0 or not is_hash(meta["sha256"])
                or not (re.fullmatch(r"(train|validation|test)/\d{5}\.jsonl", path)
                        or re.fullmatch(r"LICENSE_NOTICES/[a-z0-9_-]+\.txt", path)
                        or path in {"statistics.json", "attribution.jsonl", "rejections.jsonl"})):
            raise ValueError("Invalid artifact entry")
        bytes_on_disk += meta["size_bytes"]
    if bytes_on_disk != manifest["total_bytes"] or bytes_on_disk > 1024**3:
        raise ValueError("Invalid dataset byte count or size ceiling exceeded")
    for entry in artifacts.values():
        _artifact(root, entry)
    sources = _sources(manifest, artifacts)
    counts = dict.fromkeys(SPLITS, 0)
    with tempfile.TemporaryDirectory(prefix="rudra-verify-") as work:
        db = sqlite3.connect(Path(work) / "verify.sqlite")
        try:
            db.executescript("""
                PRAGMA cache_size = -2048;
                CREATE TABLE groups (key TEXT PRIMARY KEY, split TEXT);
                CREATE TABLE attributions (id TEXT PRIMARY KEY, fingerprint TEXT, grp TEXT, split TEXT);
                CREATE TABLE representatives (id TEXT PRIMARY KEY, fingerprint TEXT, normalized TEXT UNIQUE, split TEXT);
            """)
            attribution_count = 0
            for row in jsonl(safe_path(root, "attribution.jsonl")):
                if set(row) != set(ATTRIBUTION_FIELDS):
                    raise ValueError("Invalid attribution schema")
                _provenance(row, sources)
                for field in ("repository", "source_family", "duplicate_group", "split_group", "normalized_sha256"):
                    key = f"{field}/{row[field]}"
                    db.execute("INSERT OR IGNORE INTO groups VALUES (?, ?)", (key, row["split"]))
                    if db.execute("SELECT split FROM groups WHERE key=?", (key,)).fetchone()[0] != row["split"]:
                        raise ValueError("Source or duplicate-group split overlap")
                db.execute("INSERT INTO attributions VALUES (?, ?, ?, ?)",
                           (row["record_id"], digest(row), row["duplicate_group"], row["split"]))
                attribution_count += 1

            for split in SPLITS:
                names = sorted(path for path in artifacts if path.startswith(f"{split}/"))
                for number, name in enumerate(names):
                    if name != f"{split}/{number:05d}.jsonl":
                        raise ValueError("Noncontiguous dataset shard sequence")
                    count = 0
                    for row in jsonl(safe_path(root, name)):
                        validate_record(row, sources)
                        if row["split"] != split:
                            raise ValueError("Record stored in the incorrect split")
                        attr = {field: row[field] for field in ATTRIBUTION_FIELDS}
                        db.execute("INSERT INTO representatives VALUES (?, ?, ?, ?)",
                                   (row["record_id"], digest(attr), row["normalized_sha256"], split))
                        count += 1
                    if count != artifacts[name]["records"] or count == 0:
                        raise ValueError("Incorrect shard record count")
                    counts[split] += count

            if db.execute("""SELECT a.id FROM attributions AS a LEFT JOIN representatives AS r ON a.grp=r.id
                             WHERE r.id IS NULL OR a.split<>r.split OR (a.id=r.id AND a.fingerprint<>r.fingerprint)
                             LIMIT 1""").fetchone() or db.execute("""
                SELECT r.id FROM representatives r LEFT JOIN attributions a ON a.id=r.id
                WHERE a.id IS NULL LIMIT 1
            """).fetchone():
                raise ValueError("Missing or inconsistent attribution or duplicate representative")
            split_groups = dict.fromkeys(SPLITS, 0)
            split_groups.update(db.execute("SELECT split, COUNT(*) FROM groups WHERE key LIKE 'split_group/%' GROUP BY split"))
        except sqlite3.IntegrityError:
            raise ValueError("Duplicate record or provenance key") from None
        finally:
            db.close()

    if counts != manifest["split_counts"] or sum(counts.values()) != manifest["accepted_count"]:
        raise ValueError("Dataset manifest record count mismatch")
    if split_groups != manifest["split_group_counts"]:
        raise ValueError("Dataset manifest split-group count mismatch")
    duplicate_count = manifest["exact_duplicates"] + manifest["near_duplicates"]
    if attribution_count != manifest["accepted_count"] + duplicate_count or artifacts.get("attribution.jsonl", {}).get("records") != attribution_count:
        raise ValueError("Dataset attribution count mismatch")
    reject_count = 0
    for row in jsonl(safe_path(root, "rejections.jsonl")):
        if (set(row) != {"candidate_id", "source_id", "reason", "decision"} or not is_hash(row["candidate_id"])
                or row["decision"] not in {"reject", "quarantine"} or not isinstance(row["reason"], str)
                or not re.fullmatch(r"[a-z][a-z_]{0,79}", row["reason"])):
            raise ValueError("Invalid sanitized dataset rejection")
        identifier(row["source_id"])
        reject_count += 1
    if reject_count != manifest["rejected_count"] or artifacts.get("rejections.jsonl", {}).get("records") != reject_count:
        raise ValueError("Dataset rejection count mismatch")
    stats = load_json(safe_path(root, "statistics.json"))
    for field in ("accepted_count", "rejected_count", "exact_duplicates", "near_duplicates", "split_counts", "split_group_counts"):
        if manifest[field] != stats.get(field):
            raise ValueError("Inconsistent dataset statistics")
    return {"status": "PASS", "dataset_id": manifest["dataset_id"], "fingerprint": manifest["fingerprint"],
            "split_counts": counts, "total_bytes": bytes_on_disk}


@dataclass(frozen=True)
class Cursor:
    fingerprint: str
    split: str
    shard: int = 0
    record: int = 0


class DatasetReader:
    def __init__(self, root: Path, split: str, expected_identity: str | None = None) -> None:
        if split not in SPLITS:
            raise ValueError("Unknown dataset split")
        verified = verify(root, expected_identity)
        self.root = root
        self.split = split
        self.identity = verified["fingerprint"]
        manifest = read_manifest(root, self.identity)
        self.shards = sorted((row for row in manifest["artifacts"] if row["path"].startswith(f"{split}/")),
                             key=lambda row: row["path"])

    def iter_from(self, cursor: Cursor | None = None) -> Iterator[tuple[dict[str, Any], Cursor]]:
        cursor = cursor or Cursor(self.identity, self.split)
        if cursor.fingerprint != self.identity or cursor.split != self.split:
            raise ValueError("Reader cursor dataset identity or split mismatch")
        if type(cursor.shard) is not int or type(cursor.record) is not int or not 0 <= cursor.shard <= len(self.shards):
            raise ValueError("Invalid dataset reader cursor")
        if not 0 <= cursor.record <= (self.shards[cursor.shard]["records"] if cursor.shard < len(self.shards) else 0):
            raise ValueError("Dataset reader cursor record offset is out of bounds")
        for shard in range(cursor.shard, len(self.shards)):
            meta = self.shards[shard]
            for offset, row in enumerate(jsonl(_artifact(self.root, meta))):
                if shard == cursor.shard and offset < cursor.record:
                    continue
                next_cursor = Cursor(self.identity, self.split, shard, offset + 1)
                if offset + 1 == meta["records"]:
                    next_cursor = Cursor(self.identity, self.split, shard + 1)
                yield row, next_cursor

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for row, _ in self.iter_from():
            yield row
