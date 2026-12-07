"""Build and read local, versioned corpora alongside the Phase 02 Python pipeline."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Protocol

import psutil

from indian_ai_lab.data_factory.artifacts import load_json
from indian_ai_lab.data_factory.config import (
    FIXTURE_LICENSE,
    LICENSES,
    SPLITS,
    canonical,
    digest,
    identifier,
    is_hash,
    relative_path,
    safe_path,
)
from indian_ai_lab.data_factory.filtering import inspect_python
from indian_ai_lab.data_factory.sources import BudgetExceeded
from indian_ai_lab.utils.validation import atomic_write_json

SCHEMA = 1
MAX_LINE = 64 * 1024
MAX_CORPUS_BYTES = 32 * 1024**2
MAX_SOURCES = 128
PURPOSES = ("pretraining", "instruction")
RECORD_TYPES = {
    "text": {"text"},
    "code": {"language", "text"},
    "conversation": {"messages"},
    "instruction": {"instruction", "response"},
    "math": {"problem", "answer", "verifier"},
}
ALLOWED_TYPES = {
    "pretraining": {"text", "code"},
    "instruction": {"conversation", "instruction", "math"},
    "private": set(RECORD_TYPES),
}


class DatasetAdapter(Protocol):
    """Return bounded, immutable documents from one explicitly selected partition."""

    @property
    def fingerprint(self) -> str: ...

    def documents(
        self, purpose: str, split: str, *, min_ram_bytes: int = 256 * 1024**2,
    ) -> Iterator[tuple[str, str]]: ...


def require_ram(min_bytes: int) -> None:
    if type(min_bytes) is not int or not 1 <= min_bytes <= 2**40:
        raise ValueError("RAM floor must be a positive byte count")
    if psutil.virtual_memory().available < min_bytes:
        raise BudgetExceeded("Available RAM is below the configured corpus floor")


def _keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON keys in corpus row")
    return result


def _rows(stream: BinaryIO, min_ram_bytes: int) -> Iterator[tuple[bytes, dict[str, Any]]]:
    total = 0
    while True:
        require_ram(min_ram_bytes)
        raw = stream.readline(MAX_LINE + 1)
        if not raw:
            return
        total += len(raw)
        if len(raw) > MAX_LINE or not raw.endswith(b"\n") or total > MAX_CORPUS_BYTES:
            raise ValueError("Corpus record or stream exceeds its size limit or lacks a terminator")
        row = json.loads(raw.decode("utf-8"), object_pairs_hook=_keys)
        if not isinstance(row, dict):
            raise ValueError("Corpus row must be a JSON object")
        yield raw, row


def _text(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Expected nonempty text")
    value.encode("utf-8", errors="strict")
    return value


def validate_record(row: dict[str, Any], purpose: str, license_id: str) -> str:
    """Return the lossless document text or canonical structured document."""
    kind = row.get("kind")
    if type(row.get("schema_version")) is not int or row["schema_version"] != SCHEMA:
        raise ValueError("Unsupported universal record schema")
    if not isinstance(kind, str) or kind not in ALLOWED_TYPES[purpose]:
        raise ValueError("Record kind is incompatible with corpus purpose")
    if set(row) != RECORD_TYPES[kind] | {"schema_version", "kind"}:
        raise ValueError("Unexpected fields in universal record")
    if kind in {"text", "code"}:
        text = _text(row["text"])
        if kind == "code" and identifier(row["language"]) == "python":
            inspect_python(text.encode("utf-8"), license_id, max_tokens=32_768)
        return text
    if kind == "conversation":
        messages = row["messages"]
        if not isinstance(messages, list) or not 2 <= len(messages) <= 128:
            raise ValueError("Conversation requires 2–128 messages")
        roles = []
        for message in messages:
            if not isinstance(message, dict) or set(message) != {"role", "content"}:
                raise ValueError("Invalid conversation message")
            _text(message["content"])
            roles.append(message["role"])
        if roles[0] == "system":
            roles = roles[1:]
        if len(roles) < 2 or any(role != ("user", "assistant")[i % 2] for i, role in enumerate(roles)):
            raise ValueError("Conversation requires alternating user and assistant messages")
    elif kind == "instruction":
        _text(row["instruction"])
        _text(row["response"])
    else:
        _text(row["problem"])
        answer = _text(row["answer"])
        if row["verifier"] != "exact_text_v1":
            raise ValueError("Unsupported math verifier")
        if len(answer) > 4096:
            raise ValueError("Exact answer exceeds its size limit")
    return canonical({field: row[field] for field in RECORD_TYPES[kind]}).decode("utf-8")


def verify_math_answer(row: dict[str, Any], candidate: str) -> bool:
    if row.get("kind") != "math":
        raise ValueError("Exact-answer verification requires a math record")
    validate_record(row, "instruction", FIXTURE_LICENSE)
    return isinstance(candidate, str) and len(candidate) <= 4096 and candidate == row["answer"]


def duplicate_keys(row: dict[str, Any], document: str) -> set[str]:
    # Compare complete records and independently authored prompts/problems across schemas.
    fields = [document]
    if row["kind"] == "conversation":
        fields.extend(message["content"] for message in row["messages"] if message["role"] == "user")
    elif row["kind"] == "instruction":
        fields.append(row["instruction"])
    elif row["kind"] == "math":
        fields.append(row["problem"])
    return {digest(" ".join(text.casefold().split())) for text in fields}


@dataclass(frozen=True)
class LocalSource:
    source_id: str
    path: str
    origin: str
    revision: str
    license_id: str
    evidence: str
    evidence_sha256: str
    purpose: str
    split: str

    def __post_init__(self) -> None:
        identifier(self.source_id)
        if not isinstance(self.origin, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,399}", self.origin):
            raise ValueError("Origin must be a plain, credential-free source reference")
        relative_path(self.path)
        relative_path(self.evidence)
        if not (is_hash(self.revision) or is_hash(self.revision, 40)):
            raise ValueError("Source revision must be a full commit or content hash")
        if self.license_id not in LICENSES | {FIXTURE_LICENSE} or not is_hash(self.evidence_sha256):
            raise ValueError("Approved license and evidence hash required")
        if (self.purpose, self.split) != ("private", "private") and (
            self.purpose not in PURPOSES or self.split not in SPLITS
        ):
            raise ValueError("Invalid corpus purpose or split")

    def provenance(self, source_hash: str) -> dict[str, str]:
        return {
            "source_id": self.source_id, "origin": self.origin, "revision": self.revision,
            "license_id": self.license_id, "evidence_sha256": self.evidence_sha256,
            "source_sha256": source_hash, "purpose": self.purpose, "split": self.split,
        }


def build_corpus(
    source_root: Path, target: Path, *, dataset_id: str, sources: list[LocalSource],
    version: str = "1.0.0", private_version: str = "1.0.0", shard_count: int = 4,
    min_ram_bytes: int = 256 * 1024**2,
) -> dict[str, Any]:
    """Publish only after all sources, leakage checks, and artifact hashes succeed."""
    identifier(dataset_id)
    if any(not isinstance(v, str) or not re.fullmatch(r"\d+\.\d+\.\d+", v) for v in (version, private_version)):
        raise ValueError("Dataset and private versions must use major.minor.patch")
    if type(shard_count) is not int or not 1 <= shard_count <= 32:
        raise ValueError("Shard count must be in 1–32")
    if not 1 <= len(sources) <= MAX_SOURCES or len({src.source_id for src in sources}) != len(sources):
        raise ValueError("Expected a bounded list of uniquely identified sources")
    if target.exists() or target.is_symlink():
        raise FileExistsError("Universal datasets are immutable")
    require_ram(min_ram_bytes)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".corpus-") as temp:
        staging = Path(temp)
        output = staging / "dataset"
        output.mkdir()
        provenance: list[dict[str, str]] = []
        private: list[dict[str, str]] = []
        entries: dict[str, dict[str, Any]] = {}
        total = 0
        published_bytes = 0
        store = sqlite3.connect(staging / "dedup.sqlite")
        try:
            store.execute("CREATE TABLE seen (key TEXT PRIMARY KEY, partition TEXT)")
            for source in sorted(sources, key=lambda src: (src.purpose != "private", src.source_id)):
                evidence = safe_path(source_root, source.evidence)
                with evidence.open("rb") as file:
                    notice = file.read(MAX_LINE + 1)
                if not notice or len(notice) > MAX_LINE or hashlib.sha256(notice).hexdigest() != source.evidence_sha256:
                    raise ValueError("Source license evidence is missing or does not match")
                source_hash = hashlib.sha256()
                partition = f"{source.purpose}/{source.split}"
                with safe_path(source_root, source.path).open("rb") as stream:
                    for raw, record in _rows(stream, min_ram_bytes):
                        total += len(raw)
                        if total > MAX_CORPUS_BYTES:
                            raise BudgetExceeded("Combined corpus input byte budget exceeded")
                        source_hash.update(raw)
                        document = validate_record(record, source.purpose, source.license_id)
                        keys = duplicate_keys(record, document)
                        matches = {row[0] for key in keys for row in store.execute(
                            "SELECT partition FROM seen WHERE key = ?", (key,),
                        )}
                        if matches - {partition}:
                            raise ValueError("Duplicate crosses a corpus split, purpose, or private evaluation boundary")
                        # Remember keys even for dropped rows so later sources cannot reintroduce them.
                        store.executemany("INSERT OR IGNORE INTO seen VALUES (?, ?)", ((k, partition) for k in keys))
                        if matches or source.purpose == "private":
                            continue
                        record_id = digest([source.source_id, source.revision, record])
                        shard = int(record_id[:8], 16) % shard_count
                        name = f"{source.purpose}-{source.split}-{shard:02d}.jsonl"
                        entry = entries.setdefault(name, {
                            "path": name, "purpose": source.purpose, "split": source.split,
                            "records": 0, "size_bytes": 0, "hash": hashlib.sha256(),
                        })
                        encoded = canonical({"id": record_id, "source_id": source.source_id, "record": record}) + b"\n"
                        published_bytes += len(encoded)
                        if len(encoded) > MAX_LINE or published_bytes > MAX_CORPUS_BYTES:
                            raise BudgetExceeded("Published corpus byte budget exceeded")
                        with (output / name).open("ab") as file:
                            file.write(encoded)
                        entry["hash"].update(encoded)
                        entry["size_bytes"] += len(encoded)
                        entry["records"] += 1
                source_info = source.provenance(source_hash.hexdigest())
                if source.purpose == "private":
                    private.append(source_info)
                else:
                    provenance.append(source_info)
                    (output / f"license-{source.source_id}.txt").write_bytes(notice)
        finally:
            store.close()
        if not entries:
            raise ValueError("Corpus contains no publishable records")
        for entry in entries.values():
            entry["sha256"] = entry.pop("hash").hexdigest()
        payload = {
            "schema_version": SCHEMA, "dataset_id": dataset_id, "version": version,
            "shard_count": shard_count, "sources": provenance,
            "shards": [entries[name] for name in sorted(entries)],
            "private_evaluation": {"version": private_version, "fingerprint": digest(private)} if private else None,
        }
        manifest = {**payload, "fingerprint": digest(payload)}
        atomic_write_json(output / "manifest.json", manifest)
        # A populated destination cannot be replaced by the directory rename.
        os.rename(output, target)
    return manifest


class UniversalDataset:
    """Iterate exactly one declared purpose and split, with pinned artifact checksums."""

    def __init__(self, root: Path, expected_fingerprint: str | None = None) -> None:
        self.root = root
        manifest = load_json(safe_path(root, "manifest.json"))
        fingerprint = manifest.pop("fingerprint", None)
        if not is_hash(fingerprint) or digest(manifest) != fingerprint or (
            expected_fingerprint is not None and fingerprint != expected_fingerprint
        ):
            raise ValueError("Corpus fingerprint mismatch")
        if type(manifest.get("schema_version")) is not int or manifest["schema_version"] != SCHEMA:
            raise ValueError("Unsupported corpus manifest schema")
        if set(manifest) != {"schema_version", "dataset_id", "version", "shard_count", "sources", "shards", "private_evaluation"}:
            raise ValueError("Unexpected corpus manifest fields")
        identifier(manifest["dataset_id"])
        shard_count = manifest["shard_count"]
        if type(shard_count) is not int or not 1 <= shard_count <= 32:
            raise ValueError("Invalid corpus shard count")
        if not isinstance(manifest["version"], str) or not re.fullmatch(r"\d+\.\d+\.\d+", manifest["version"]):
            raise ValueError("Invalid corpus version")
        private = manifest["private_evaluation"]
        if private is not None and (
            not isinstance(private, dict) or set(private) != {"version", "fingerprint"}
            or not isinstance(private["version"], str) or not re.fullmatch(r"\d+\.\d+\.\d+", private["version"])
            or not is_hash(private["fingerprint"])
        ):
            raise ValueError("Invalid private evaluation identity")
        sources = manifest["sources"]
        if not isinstance(sources, list) or not 1 <= len(sources) <= MAX_SOURCES:
            raise ValueError("Invalid corpus provenance")
        source_index = {}
        for item in sources:
            if not isinstance(item, dict) or set(item) != {
                "source_id", "origin", "revision", "license_id", "evidence_sha256", "source_sha256", "purpose", "split",
            }:
                raise ValueError("Invalid corpus source fields")
            provenance = dict(item)
            if not is_hash(provenance.pop("source_sha256")):
                raise ValueError("Invalid source content hash")
            source = LocalSource(path="unused", evidence="unused", **provenance)
            if source.purpose == "private" or source.source_id in source_index:
                raise ValueError("Private and duplicate sources are invalid in public provenance")
            source_index[source.source_id] = source
        self._sources = source_index
        shards = manifest["shards"]
        if not isinstance(shards, list) or not 1 <= len(shards) <= shard_count * len(PURPOSES) * len(SPLITS):
            raise ValueError("Invalid corpus shard list")
        total_bytes = 0
        previous = ""
        for entry in shards:
            if not isinstance(entry, dict) or set(entry) != {"path", "purpose", "split", "records", "size_bytes", "sha256"}:
                raise ValueError("Unexpected corpus shard fields")
            if entry["purpose"] not in PURPOSES or entry["split"] not in SPLITS:
                raise ValueError("Invalid corpus shard partition")
            valid_paths = {f"{entry['purpose']}-{entry['split']}-{index:02d}.jsonl" for index in range(shard_count)}
            if (
                entry["path"] not in valid_paths or entry["path"] <= previous
                or type(entry["records"]) is not int or type(entry["size_bytes"]) is not int
                or not 1 <= entry["records"] <= entry["size_bytes"] <= MAX_CORPUS_BYTES or not is_hash(entry["sha256"])
            ):
                raise ValueError("Invalid corpus shard identity, size, order, or hash")
            previous = entry["path"]
            total_bytes += entry["size_bytes"]
            if total_bytes > MAX_CORPUS_BYTES:
                raise ValueError("Corpus manifest exceeds combined byte limit")
        self.fingerprint = fingerprint
        self.manifest = manifest

    def documents(
        self, purpose: str, split: str, *, min_ram_bytes: int = 256 * 1024**2,
    ) -> Iterator[tuple[str, str]]:
        for record_id, _, document in self._records(purpose, split, min_ram_bytes):
            yield record_id, document

    def _records(
        self, purpose: str, split: str, min_ram_bytes: int,
    ) -> Iterator[tuple[str, dict[str, Any], str]]:
        if purpose not in PURPOSES or split not in SPLITS:
            raise ValueError("Unknown public corpus partition")
        for entry in self.manifest["shards"]:
            if (entry["purpose"], entry["split"]) != (purpose, split):
                continue
            require_ram(min_ram_bytes)
            path = safe_path(self.root, entry["path"])
            with path.open("rb") as file:
                if not 0 < entry["size_bytes"] <= MAX_CORPUS_BYTES or os.fstat(file.fileno()).st_size != entry["size_bytes"]:
                    raise ValueError("Shard size mismatch")
                if hashlib.file_digest(file, "sha256").hexdigest() != entry["sha256"]:
                    raise ValueError("Shard SHA-256 mismatch")
                file.seek(0)
                count = 0
                for _, row in _rows(file, min_ram_bytes):
                    if set(row) != {"record", "id", "source_id"} or not isinstance(row.get("record"), dict):
                        raise ValueError("Invalid corpus shard row")
                    source = self._sources[row["source_id"]]
                    if (source.purpose, source.split) != (purpose, split) or row["id"] != digest(
                        [row["source_id"], source.revision, row["record"]]
                    ):
                        raise ValueError("Shard row identity or split mismatch")
                    shard = int(row["id"][:8], 16) % self.manifest["shard_count"]
                    if entry["path"] != f"{purpose}-{split}-{shard:02d}.jsonl":
                        raise ValueError("Record belongs to another shard")
                    count += 1
                    yield row["id"], row["record"], validate_record(row["record"], purpose, source.license_id)
                if count != entry["records"]:
                    raise ValueError("Shard row count mismatch")

    def verify(self, *, min_ram_bytes: int = 256 * 1024**2) -> dict[str, Any]:
        """Check all public evidence, content and duplicate keys independently of publication."""
        for source in self._sources.values():
            require_ram(min_ram_bytes)
            with safe_path(self.root, f"license-{source.source_id}.txt").open("rb") as handle:
                evidence = handle.read(MAX_LINE + 1)
            if not evidence or len(evidence) > MAX_LINE or hashlib.sha256(evidence).hexdigest() != source.evidence_sha256:
                raise ValueError("Published license evidence mismatch")
        counts = {}
        with tempfile.TemporaryDirectory(prefix="rudra-corpus-verify-") as directory:
            store = sqlite3.connect(Path(directory) / "keys.sqlite")
            try:
                store.execute("CREATE TABLE seen (key TEXT PRIMARY KEY)")
                for purpose in PURPOSES:
                    for split in SPLITS:
                        count = 0
                        for _, row, document in self._records(purpose, split, min_ram_bytes):
                            try:
                                store.executemany("INSERT INTO seen VALUES (?)", ((key,) for key in duplicate_keys(row, document)))
                            except sqlite3.IntegrityError as exc:
                                raise ValueError("Published corpus contains duplicate content") from exc
                            count += 1
                        counts[f"{purpose}/{split}"] = count
            finally:
                store.close()
        return {"status": "PASS", "fingerprint": self.fingerprint, "records": counts}
