"""Run the seven bounded dataset experiments and save aggregate evidence."""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import psutil

from indian_ai_lab.data_factory.artifacts import DatasetReader, load_json, read_manifest, verify
from indian_ai_lab.data_factory.config import FIXTURE_LICENSE, SPLITS, FactoryConfig, Source, sha256
from indian_ai_lab.data_factory.pipeline import build


def summarize(result: dict[str, Any]) -> dict[str, Any]:
    stats = result["statistics"]
    return {key: result[key] for key in ("status", "dataset_id", "fingerprint", "split_counts", "total_bytes")} | {
        key: stats[key] for key in ("processed_count", "accepted_count", "rejected_count", "quarantined_count",
                                   "exact_duplicates", "near_duplicates", "split_group_counts", "rejection_reasons")
    } | result["measurements"]


def measure_reader(pilot: Path, rounds: int = 200) -> dict[str, Any]:
    process = psutil.Process()
    readers = [DatasetReader(pilot, split) for split in SPLITS]
    start = time.perf_counter()
    baseline_rss = peak_rss = process.memory_info().rss
    count = size = 0
    for _ in range(rounds):
        for reader in readers:
            for record in reader:
                count += 1
                size += len(record["code"].encode("utf-8"))
                peak_rss = max(peak_rss, process.memory_info().rss)
    elapsed = time.perf_counter() - start
    return {"status": "PASS", "passes": rounds, "records_read": count, "normalized_code_bytes_read": size,
            "seconds": round(elapsed, 6), "records_per_second": round(count / elapsed, 4),
            "rss_at_start_mib": round(baseline_rss / 2**20, 3), "peak_rss_mib": round(peak_rss / 2**20, 3)}


def duplicate_experiment(project: Path, staging: Path, config: FactoryConfig) -> dict[str, Any]:
    example = project / "fixtures/phase02/original"
    original = (example / "collections/breadth_first.py").read_bytes()
    notices = b"Original TEAM HIND benchmark fixture.\n"
    fixtures = (
        ("origin", {"graph.py": original}),
        ("copy", {"verbatim.py": original.replace(b"\n", b"\r\n"),
                  "calibration.py": (example / "numerics/interpolation.py").read_bytes()}),
        ("edit", {"renamed.py": original.replace(b"origin", b"anchor"),
                  "key_values.py": (example / "parsing/kv_records.py").read_bytes()}),
    )
    sources = []
    for name, files in fixtures:
        base = staging / name
        base.mkdir()
        (base / "NOTICE").write_bytes(notices)
        for filename, content in files.items():
            (base / filename).write_bytes(content)
        sources.append(Source(name, "fixture", name, f"fixture/{name}", "v1", name, FIXTURE_LICENSE, "NOTICE",
                              sha256(notices), {filename: sha256(content) for filename, content in files.items()}))
    result = build(replace(config, dataset_id="dedup", sources=tuple(sources), private_reference_dir=None),
                   staging, staging / "output")
    stats = result["statistics"]
    if stats["exact_duplicates"] != 1 or stats["near_duplicates"] != 1 or result["split_counts"]["train"] != 3:
        raise RuntimeError("Duplicate and split-isolation experiment failed")
    return summarize(result)


def _interrupt(event: dict[str, Any]) -> None:
    if event["stage"] == "publishing":
        raise KeyboardInterrupt


def run(project: Path, pilot: Path) -> dict[str, Any]:
    config = FactoryConfig.read(project / "configs/dataset_phase02.json")
    manifest = read_manifest(pilot)
    if manifest["private_screening_enabled"]:
        config = replace(config, private_reference_dir="datasets/evaluation_private/phase02/solutions")
    fixture = replace(config, dataset_id="fixture_only", private_reference_dir=None,
                      sources=tuple(source for source in config.sources if source.kind == "fixture"))
    with tempfile.TemporaryDirectory(prefix="rudra-phase02-experiments-") as directory:
        staging = Path(directory)
        one = build(fixture, project, staging / "fixture")
        two = verify(pilot, manifest["fingerprint"]) | {
            "statistics": load_json(pilot / "statistics.json"), "measurements": load_json(pilot / "measurements.json"),
        }
        three = build(config, project, staging / "rebuild")
        reproduced = (staging / "rebuild" / config.dataset_id / "manifest.json").read_bytes()
        if three["fingerprint"] != two["fingerprint"] or reproduced != (pilot / "manifest.json").read_bytes():
            raise RuntimeError("Deterministic external rebuild mismatch")
        four = duplicate_experiment(project, staging, config)
        five = measure_reader(pilot)
        start = time.perf_counter()
        try:
            build(fixture, project, staging / "restart", _interrupt)
        except KeyboardInterrupt:
            if list((staging / "restart").iterdir()):
                raise RuntimeError("Interrupted build published output") from None
        else:
            raise RuntimeError("Interruption was not injected")
        interrupted_seconds = time.perf_counter() - start
        six = build(fixture, project, staging / "restart")
        if one["fingerprint"] != six["fingerprint"]:
            raise RuntimeError("Restarted build changed the dataset identity")
        corrupt = shutil.copytree(staging / "fixture/fixture_only", staging / "tampered")
        path = corrupt / "manifest.json"
        tampered = json.loads(path.read_text(encoding="utf-8"))
        tampered["accepted_count"] += 1
        path.write_text(json.dumps(tampered), encoding="utf-8")
        start = time.perf_counter()
        try:
            verify(corrupt)
        except ValueError as exc:
            seven = {"status": "PASS", "rejected_as": str(exc), "seconds": round(time.perf_counter() - start, 6),
                     "tampered_manifest_bytes": path.stat().st_size}
        else:
            raise RuntimeError("Corrupt manifest was accepted")

    return {
        "fixture_only": summarize(one), "licensed_pilot": summarize(two),
        "deterministic_rebuild": summarize(three) | {"manifest_bytes_identical": True},
        "duplicate_and_leakage": four, "streaming_reader": five,
        "interrupted_recovery": summarize(six) | {"interrupted_seconds": round(interrupted_seconds, 6)},
        "manifest_tamper": seven,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, default=Path("datasets/processed/python_pilot_v001"))
    parser.add_argument("--output", type=Path, default=Path("logs/phase02_experiments.json"))
    args = parser.parse_args()
    measurements = run(Path.cwd(), args.pilot)
    args.output.write_text(json.dumps(measurements, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
