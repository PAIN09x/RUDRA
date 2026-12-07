"""Build and verify a complete dataset before publishing its version directory."""

from __future__ import annotations

import os
import platform
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psutil

from indian_ai_lab.data_factory.artifacts import (
    ATTRIBUTION_FIELDS,
    file_entry,
    record_id,
    verify,
    write_json,
)
from indian_ai_lab.data_factory.config import (
    PIPELINE_VERSION,
    SCHEMA_VERSION,
    SPLITS,
    FactoryConfig,
    Source,
    canonical,
    digest,
    safe_path,
    sha256,
)
from indian_ai_lab.data_factory.filtering import (
    BANDS,
    ROWS,
    SHINGLE_WIDTH,
    decode,
    inspect_python,
    lexical_shingles,
)
from indian_ai_lab.data_factory.index import DatasetIndex
from indian_ai_lab.data_factory.sources import Budget, BudgetExceeded, Rejected, notice, read_python

Progress = Callable[[dict[str, Any]], None]


def _private_references(config: FactoryConfig, root: Path, budget: Budget, index: DatasetIndex) -> int:
    if config.private_reference_dir is None:
        return 0
    directory = safe_path(root, config.private_reference_dir)
    paths = []
    with os.scandir(directory) as entries:
        for entry in entries:
            budget.remaining()
            if not entry.name.endswith(".py"):
                continue
            if len(paths) >= 128:
                raise ValueError("Private reference count exceeds the pilot limit")
            paths.append(entry.name)
    if not paths:
        raise ValueError("Private reference directory has no reference solutions")
    for offset, name in enumerate(sorted(paths)):
        try:
            reference = safe_path(directory, name)
            if not reference.is_file():
                raise ValueError("Not a regular file")
            with reference.open("rb") as handle:
                code = decode(budget.read(handle, budget.limits.file_bytes))
            shingles, _ = lexical_shingles(code, budget.limits.max_lexical_tokens)
        except (OSError, ValueError):
            raise ValueError("Private reference is unreadable or violates the screening policy") from None
        index.add({"record_id": f"private-{offset}", "normalized_sha256": sha256(code.encode("utf-8"))},
                  shingles, private=True)
    return len(paths)


def _content_record(source: Source, path: str, raw: bytes, budget: Budget) -> tuple[dict[str, Any], set[int]]:
    try:
        code, quality, shingles = inspect_python(raw, source.license_id, budget.limits.max_lexical_tokens)
    except RecursionError:
        raise Rejected("parser_depth_limit") from None
    record = {
        "schema_version": SCHEMA_VERSION, "language": "python", "source_id": source.source_id,
        "source_family": source.family, "repository": source.repository.lower(), "source_url": source.url(path),
        "source_revision": source.revision, "original_path": path, "license_id": source.license_id,
        "license_evidence": source.notice_ref, "raw_sha256": sha256(raw), "normalized_sha256": sha256(code.encode("utf-8")),
        "byte_length": len(raw), "code": code, "quality": quality,
    }
    record["record_id"] = record["attribution_ref"] = record_id(record)
    return record, shingles


def _write_shards(index: DatasetIndex, stage: Path, budget: Budget, artifacts: list[dict[str, Any]]) -> dict[str, Any]:
    by_source: Counter[str] = Counter()
    by_license: Counter[str] = Counter()
    lines: Counter[str] = Counter()
    totals = dict.fromkeys(SPLITS, 0)
    code_bytes = 0
    for split in SPLITS:
        (stage / split).mkdir()
        handle = None
        name = ""
        count = 0
        try:
            for record in index.rows(representatives=True, split=split):
                if handle is None or count == budget.limits.shard_records:
                    if handle is not None:
                        handle.close()
                        artifacts.append(file_entry(stage, name, records=count))
                    name = f"{split}/{totals[split] // budget.limits.shard_records:05d}.jsonl"
                    handle = (stage / name).open("xb")
                    count = 0
                handle.write(canonical(record) + b"\n")
                count += 1
                totals[split] += 1
                code_bytes += len(record["code"].encode("utf-8"))
                by_source[record["source_id"]] += 1
                by_license[record["license_id"]] += 1
                total_lines = record["quality"]["lines"]
                bucket = next((bucket for bucket in ("1–20", "21–100", "101–500")
                               if total_lines <= int(bucket.split("–")[1])), "501+")
                lines[bucket] += 1
                budget.check()
        finally:
            if handle is not None:
                handle.close()
        if count:
            artifacts.append(file_entry(stage, name, records=count))

    return {"split_counts": totals, "accepted_count": sum(totals.values()), "retained_source_counts": dict(by_source),
            "license_counts": dict(by_license), "line_buckets": dict(lines), "normalized_code_bytes": code_bytes}


def _attribution(index: DatasetIndex, stage: Path, budget: Budget) -> dict[str, Any]:
    count = 0
    with (stage / "attribution.jsonl").open("xb") as handle:
        for row in index.rows():
            attribution = {field: row[field] for field in ATTRIBUTION_FIELDS}
            handle.write(canonical(attribution) + b"\n")
            count += 1
            budget.check()
    return file_entry(stage, "attribution.jsonl", records=count)


def build(
    config: FactoryConfig, root: Path, output_root: Path, progress: Progress | None = None,
) -> dict[str, Any]:
    """Publish a complete, immutable dataset or leave the existing output untouched."""
    output_root.mkdir(parents=True, exist_ok=True)
    target = safe_path(output_root, config.dataset_id)
    with tempfile.TemporaryDirectory(prefix=f".staging-{config.dataset_id}-", dir=output_root) as directory:
        stage = Path(directory)
        budget = Budget(config.limits, stage)
        budget.check()
        scratch = stage / "index.sqlite"
        index = DatasetIndex(scratch, config)
        counters = dict.fromkeys(("discovered", "processed", "indexed", "rejected", "quarantined", "exact", "near"), 0)
        counters["discovered"] = sum(len(source.files) for source in config.sources)
        if counters["discovered"] > config.limits.max_files:
            index.close()
            raise BudgetExceeded("Approved file count exceeds the configured discovery limit")
        reasons: Counter[str] = Counter()
        artifact_rows = []
        provenances = []
        source_totals: dict[str, dict[str, int]] = {}

        def emit(phase: str, source: str = "") -> None:
            if progress is not None:
                progress({**counters, "stage": phase, "source": source, "dataset_version": config.version,
                          "raw_bytes": budget.raw_bytes, "available_ram_mib": int(psutil.virtual_memory().available / 2**20)})

        try:
            emit("screening private references")
            private_checked = _private_references(config, root, budget, index)
            (stage / "LICENSE_NOTICES").mkdir()
            with (stage / "rejections.jsonl").open("xb") as rejected:
                for source in sorted(config.sources, key=lambda item: item.source_id):
                    if counters["indexed"] >= config.limits.max_records:
                        break
                    counts = dict.fromkeys(("processed", "indexed", "rejected", "quarantined"), 0)
                    source_totals[source.source_id] = counts
                    emit("checking provenance", source.source_id)
                    license_failure = None
                    try:
                        (stage / source.notice_ref).write_bytes(notice(root, source, budget))
                        artifact_rows.append(file_entry(stage, source.notice_ref))
                        provenances.append(source.provenance())
                    except Rejected as exc:
                        license_failure = exc
                    for path in sorted(source.files):
                        if counters["indexed"] >= config.limits.max_records:
                            break
                        counts["processed"] += 1
                        counters["processed"] += 1
                        try:
                            if license_failure is not None:
                                raise license_failure
                            raw = read_python(root, source, path, budget)
                            payload, shingles = _content_record(source, path, raw, budget)
                            exact, near = index.add(payload, shingles)
                            counters["exact"] += exact
                            counters["near"] += near
                            counters["indexed"] += 1
                            counts["indexed"] += 1
                        except Rejected as exc:
                            reasons[exc.reason] += 1
                            decision = "quarantine" if exc.quarantine else "reject"
                            rejected.write(canonical({
                                "candidate_id": digest([source.source_id, path]), "source_id": source.source_id,
                                "reason": exc.reason, "decision": decision,
                            }) + b"\n")
                            for label, increment in (("rejected", 1), ("quarantined", int(exc.quarantine))):
                                counts[label] += increment
                                counters[label] += increment
                        budget.check()
                        emit("filtering and indexing", source.source_id)

            emit("grouping and splitting")
            split_groups = index.assign()
            counters["exact"], counters["near"] = index.duplication_counts()
            artifact_rows.append(file_entry(stage, "rejections.jsonl", records=counters["rejected"]))
            emit("writing shards")
            artifact_rows.append(_attribution(index, stage, budget))
            stats = _write_shards(index, stage, budget, artifact_rows)
        finally:
            index.close()
        scratch.unlink()

        stats.update(
            discovered_count=counters["discovered"], processed_count=counters["processed"],
            rejected_count=counters["rejected"], quarantined_count=counters["quarantined"],
            exact_duplicates=counters["exact"], near_duplicates=counters["near"], split_group_counts=split_groups,
            rejection_reasons=dict(reasons), input_source_counts=source_totals,
            split_ratios={split: round(count / max(1, stats["accepted_count"]), 6)
                          for split, count in stats["split_counts"].items()},
            evaluation_scope="pipeline_only",
        )
        write_json(stage / "statistics.json", stats)
        artifact_rows.append(file_entry(stage, "statistics.json"))
        settings = config.identity()
        manifest = {
            "dataset_id": config.dataset_id, "dataset_version": config.version, "schema_version": SCHEMA_VERSION,
            "pipeline_version": PIPELINE_VERSION, "configuration": settings, "configuration_sha256": digest(settings),
            "parser": f"Python {platform.python_version()} ast + tokenize", "sources": provenances,
            "private_screening_enabled": config.private_reference_dir is not None,
            "near_duplicate_settings": {"bands": BANDS, "rows": ROWS, "shingle_width": SHINGLE_WIDTH,
                                        "jaccard_percent": config.near_threshold_percent},
            "artifacts": sorted(artifact_rows, key=lambda artifact: artifact["path"]),
            "total_bytes": sum(artifact["size_bytes"] for artifact in artifact_rows),
            **{field: stats[field] for field in ("accepted_count", "rejected_count", "exact_duplicates", "near_duplicates",
                                                "split_counts", "split_group_counts")},
        }
        manifest["fingerprint"] = digest(manifest)
        write_json(stage / "manifest.json", manifest)
        emit("verifying output")
        proof = verify(stage, manifest["fingerprint"])
        budget.check()
        seconds = time.monotonic() - budget.start
        measurements = {
            "seconds": round(seconds, 6), "input_bytes_read": budget.raw_bytes,
            "processed_files_per_second": round(counters["processed"] / max(seconds, 0.000001), 4),
            "peak_rss_mib": round(budget.peak_rss / 2**20, 3), "private_references_checked": private_checked,
        }
        write_json(stage / "measurements.json", measurements)
        budget.check()
        emit("publishing", "")
        if target.exists():
            verify(target, manifest["fingerprint"])
        else:
            try:
                stage.rename(target)
            except OSError:
                if not target.exists():
                    raise
                verify(target, manifest["fingerprint"])
        emit("complete")
        return {**proof, "statistics": stats, "measurements": measurements}
