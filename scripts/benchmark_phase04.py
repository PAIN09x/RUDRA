"""Reproduce bounded Phase 04 experiments and write sanitized offline evidence."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

from indian_ai_lab.data_factory.config import FIXTURE_LICENSE, canonical, sha256
from indian_ai_lab.data_factory.universal import LocalSource, UniversalDataset, build_corpus
from indian_ai_lab.distributed.decoder_bridge import compare
from indian_ai_lab.phase04_report import write_html
from indian_ai_lab.storage.training_checkpoint import verify_generation_directory
from indian_ai_lab.tokenizer import BPEConfig, ByteBPE
from indian_ai_lab.utils.validation import atomic_write_json, load_json_config


def cli(root: Path, *args: object) -> dict[str, Any]:
    result = subprocess.run(
        [sys.executable, "-X", "utf8", "-m", "indian_ai_lab.cli", "model", *map(str, args), "--project-root", str(root)],
        check=True, stdout=subprocess.PIPE, encoding="utf-8", timeout=120,
    )
    return json.loads(result.stdout)


def metrics(root: Path, name: str) -> list[dict[str, Any]]:
    records = (root / "runs" / name / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
    fields = ("step", "train_loss", "val_loss", "learning_rate", "valid_tokens_in_step", "valid_tokens_processed")
    return [{key: record[key] for key in fields} for record in map(json.loads, records)]


def compare_checkpoints(full: dict[str, Any], resumed: dict[str, Any]) -> dict[str, Any]:
    a, b = Path(full["checkpoint"]), Path(resumed["checkpoint"])
    results = {}
    for key in ("model", "optimizer"):
        left, right = [load_file(path / f"{key}.safetensors") for path in (a, b)]
        if set(left) != set(right):
            raise ValueError(f"Resume changed {key} tensor names")
        results[f"{key}_max_abs_delta"] = max((value - right[name]).abs().max().item() for name, value in left.items())
    results["metadata_exact"] = verify_generation_directory(a)["state"] == verify_generation_directory(b)["state"]
    if not results["metadata_exact"] or results["model_max_abs_delta"] or results["optimizer_max_abs_delta"]:
        raise ValueError("Deterministic resume did not match the uninterrupted run")
    return results


def train_pair(root: Path, config: Path, device: str) -> tuple[dict[str, Any], dict[str, Any]]:
    full = cli(root, "train", "--config", config, "--run-id", f"{device}_full", "--json-only")
    cli(root, "train", "--config", config, "--run-id", f"{device}_split", "--stop-after-steps", 12, "--json-only")
    resumed = cli(root, "resume", "--run-id", f"{device}_split", "--json-only")
    return full, resumed


def experiment(
    root: Path, config: Path, device: str, artifacts: Path, full: dict[str, Any], resumed: dict[str, Any],
) -> dict[str, Any]:
    stopped = 12
    full_run, split_run = f"{device}_full", f"{device}_split"
    checkpoint = full["checkpoint"]
    expected = metrics(root, full_run)
    observed = metrics(root, split_run)
    deltas = compare_checkpoints(full, resumed)
    deltas["first_resumed_step"] = stopped + 1
    deltas["next_step_loss_abs_delta"] = abs(expected[stopped]["train_loss"] - observed[stopped]["train_loss"])
    if expected != observed:
        # A stop triggers an additional validation. Compare update metrics separately.
        differences = (
            a[key] != b[key] for a, b in zip(expected, observed, strict=True) for key in a if key != "val_loss"
        )
        if any(differences):
            raise ValueError("Fresh-process continuation changed the training trace")
    test = cli(root, "evaluate", "--config", config, "--checkpoint", checkpoint, "--split", "test", "--device", device)
    train_initial = cli(root, "evaluate", "--config", config, "--checkpoint",
                        Path(checkpoint).parent / "step_000000", "--split", "train", "--device", device)
    train_final = cli(root, "evaluate", "--config", config, "--checkpoint", checkpoint, "--split", "train", "--device", device)
    probes = []
    for prompt, temperature in (("The village library", 0), ("def ", 0.7), ("नदी के", 0.7)):
        generated = cli(
            root, "generate", "--checkpoint", checkpoint, "--tokenizer", artifacts / "tokenizer.json",
            f"--prompt={prompt}", "--max-new-tokens", 24, "--temperature", temperature, "--top-k", 12, "--seed", 23,
            "--device", device,
        )
        probes.append({**generated, "temperature": temperature, "top_k": 12, "seed": 23})
    return {
        **{key: full[key] for key in (
            "device_used", "parameter_count", "steps_completed", "valid_tokens_processed", "tokens_per_sec",
            "runtime_seconds", "peak_process_rss_mb", "peak_vram_allocated_mb", "peak_vram_reserved_mb",
            "checkpoint_size_bytes", "learning_rate", "dataset", "probe", "memory_estimate",
            "preflight_available_ram_mb", "preflight_available_vram_mb",
        )},
        "config": {key: val for key, val in load_json_config(config).items() if not key.endswith("_path")},
        "initial_train": train_initial, "final_train": train_final,
        "initial_validation": full["baseline_val"], "final_validation": full["final_val"],
        "held_out_test": test, "resume": deltas, "generations": probes, "learning_curve": expected,
    }


def overfit(root: Path) -> dict[str, Any]:
    fixtures = root / "overfit_source"
    fixtures.mkdir()
    evidence = b"Original TEAM HIND local controlled memorization fixture.\n"
    (fixtures / "NOTICE.txt").write_bytes(evidence)
    sources = []
    for split, sentence in (
        ("train", "A red kite can fly.\n"), ("validation", "A green boat can float.\n"),
        ("test", "A white cat can sleep.\n"),
    ):
        row = canonical({"schema_version": 1, "kind": "text", "text": sentence}) + b"\n"
        path = f"{split}.jsonl"
        (fixtures / path).write_bytes(row)
        sources.append(LocalSource(
            split, path, f"fixture:{split}", sha256(row), FIXTURE_LICENSE, "NOTICE.txt",
            sha256(evidence), "pretraining", split,
        ))
    artifacts = root / "overfit_artifacts"
    build_corpus(fixtures, artifacts / "corpus", dataset_id="phase04_memorization_v001", sources=sources)
    dataset = UniversalDataset(artifacts / "corpus")
    tokenizer = ByteBPE.fit(dataset, BPEConfig(vocab_size=259))
    tokenizer.save(artifacts / "tokenizer.json")
    config = root / "overfit_config" / "config.json"
    cli(root, "init", "--output", config.parent, "--preset", "debug", "--artifacts", artifacts,
        "--steps", 100, "--context", 32, "--micro-batch", 1, "--accumulation", 1, "--learning-rate", 0.008)
    result = cli(root, "train", "--config", config, "--run-id", "overfit", "--json-only")
    final = Path(result["checkpoint"])
    initial_loss, final_loss = [
        cli(root, "evaluate", "--config", config, "--checkpoint", path, "--split", "train")["loss"]
        for path in (final.parent / "step_000000", final)
    ]
    if final_loss > 0.4 or final_loss > initial_loss / 4:
        raise ValueError("Controlled memorization did not reach the acceptance threshold")
    return {
        "training_documents": 1, "parameter_count": result["parameter_count"], "initial_train_loss": initial_loss,
        "final_train_loss": final_loss, "steps": result["steps_completed"],
        "held_out_validation_loss": result["final_val"]["loss"],
        "valid_tokens_processed": result["valid_tokens_processed"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--with-external", action="store_true")
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    artifacts = root / "initial"
    switches = ["--with-external"] if args.with_external else []
    cli(root, "init", "--output", artifacts, "--steps", 24, "--dropout", 0.05, *switches)
    print("Running CPU training, fresh-process resume and generation.", flush=True)
    cpu_config = artifacts / "config.json"
    measured = {"cpu": experiment(root, cpu_config, "cpu", artifacts, *train_pair(root, cpu_config, "cpu"))}
    if args.cuda:
        print("Running GTX-compatible FP32 CUDA training and fresh-process resume.", flush=True)
        cuda = root / "cuda"
        cli(root, "init", "--output", cuda, "--artifacts", artifacts, "--device", "cuda", "--steps", 24, "--dropout", 0.05)
        cuda_config = cuda / "config.json"
        measured["cuda"] = experiment(root, cuda_config, "cuda", artifacts, *train_pair(root, cuda_config, "cuda"))
    print("Running controlled memorization and sequential worker comparison.", flush=True)
    memory = overfit(root)
    bridge = run_bridge(root, artifacts)
    write_evidence(root, artifacts, measured, memory, bridge)
    print(root / "experiment.json")


def run_bridge(root: Path, artifacts: Path) -> dict[str, Any]:
    debug = root / "bridge_config"
    cli(root, "init", "--output", debug, "--artifacts", artifacts, "--steps", 1, "--preset", "debug")
    trained = cli(root, "train", "--config", debug / "config.json", "--run-id", "bridge", "--json-only")
    return compare(debug / "config.json", Path(trained["checkpoint"]).parent / "step_000000", root / "bridge")


def write_evidence(
    root: Path, artifacts: Path, measured: dict[str, Any], memory: dict[str, Any], bridge: dict[str, Any],
) -> None:
    dataset = UniversalDataset(artifacts / "corpus")
    tokenizer = ByteBPE.load(artifacts / "tokenizer.json")
    partitions = {}
    for split in ("train", "validation", "test"):
        docs = [text for _, text in dataset.documents("pretraining", split)]
        partitions[split] = {"documents": len(docs), "utf8_bytes": sum(len(text.encode()) for text in docs)}
    summary = {
        "schema_version": 1,
        "corpus": {"manifest": load_json_config(artifacts / "corpus" / "manifest.json"), "partitions": partitions},
        "tokenizer": {
            "fingerprint": tokenizer.identity.fingerprint, "vocab_size": tokenizer.identity.vocab_size,
            "training": tokenizer.manifest()["training"],
        },
        "hardware": {"cuda_device": torch.cuda.get_device_name(0), "compute_capability": torch.cuda.get_device_capability(0)}
        if "cuda" in measured else {},
        "experiments": measured, "overfit": memory, "shared_tensor_bridge": bridge,
    }
    atomic_write_json(root / "experiment.json", summary)
    write_html(root / "RUDRA_FOUNDATION_MODEL_REPORT.html", summary)


if __name__ == "__main__":
    main()
