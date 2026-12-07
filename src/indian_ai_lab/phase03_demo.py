"""Small, original fixtures and executable Phase 03 demonstrations."""

from __future__ import annotations

import shutil
import tempfile
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path
from typing import Any

from indian_ai_lab.data_factory.config import FIXTURE_LICENSE, canonical, sha256
from indian_ai_lab.data_factory.universal import LocalSource, UniversalDataset, build_corpus
from indian_ai_lab.tokenizer import BPEConfig, ByteBPE
from indian_ai_lab.utils.validation import atomic_write_json

EXAMPLES = {
    "english": "At dusk, a small brass bell called the children home.\n",
    "gujarati": "સાંજ પડે ત્યારે બારી પાસે દીવો બળે છે. 🪔\n",
    "hindi": "नदी के किनारे एक पुरानी नाव बंधी है। 🌊\n",
    "python": "def window_total(values):\n\ttotal = sum(values)\n\treturn total  \n",
    "mixed": "English + ગુજરાતી + हिन्दी — cafe\u0301 👩🏽‍💻 <BOS>\n",
}

TRAIN = {
    "en": (
        "The village library opens shortly after sunrise.",
        "A potter set a row of clay cups beside the library window.",
        "Two swallows circled the roof as the village woke.",
        "The library kept a record of books borrowed by each village family.",
    ),
    "gu": (
        "ગામની પુસ્તકાલય સવારમાં ખુલે છે.",
        "બાળકો પુસ્તકાલયમાં નવા પુસ્તકો વાંચે છે.",
        "દરેક ગામમાં પાણી અને પ્રકાશ જરૂરી છે.",
        "પુસ્તક વાંચવાથી નવા વિચારો મળે છે.",
    ),
    "hi": (
        "गाँव का पुस्तकालय सुबह खुलता है।",
        "बच्चे पुस्तकालय में नई किताबें पढ़ते हैं।",
        "हर गाँव में साफ़ पानी और रोशनी ज़रूरी है।",
        "किताब पढ़ने से हमारे विचार बदलते हैं।",
    ),
}


def demo_corpus(target: Path) -> dict[str, Any]:
    """Build one deterministic corpus using originals generated in temporary storage."""
    def row(kind: str, **fields: Any) -> dict[str, Any]:
        return {"schema_version": 1, "kind": kind, **fields}

    training = [row("text", text=text + "\n") for texts in TRAIN.values() for text in texts]
    training.extend(
        row("code", language="python", text=f"def {name}(values):\n\treturn {expr}\n")
        for name, expr in (
            ("first_value", "values[0]"), ("last_value", "values[-1]"),
            ("count_values", "len(values)"), ("total_values", "sum(values)"),
        )
    )
    validation = [row("text", text=text) for label, text in EXAMPLES.items() if label not in {"python", "mixed"}]
    validation.append(row("code", language="python", text=EXAMPLES["python"]))
    specs = (
        ("pretraining", "train", training),
        ("pretraining", "validation", validation),
        ("pretraining", "test", [row("text", text=EXAMPLES["mixed"])]),
        ("instruction", "train", [
            row("conversation", messages=[
                {"role": "user", "content": "Where do the swallows nest?"},
                {"role": "assistant", "content": "Under the dry eaves."},
            ]),
            row("instruction", instruction="Name a primary colour.", response="Blue."),
            row("math", problem="Evaluate 3 + 8.", answer="11", verifier="exact_text_v1"),
        ]),
    )
    with tempfile.TemporaryDirectory(prefix="rudra-corpus-input-") as directory:
        root = Path(directory)
        notice = b"Original TEAM HIND fixtures approved for this local RUDRA demonstration.\n"
        (root / "NOTICE.txt").write_bytes(notice)
        sources = []
        for purpose, split, rows in specs:
            source_id = f"{purpose}_{split}"
            name = f"{source_id}.jsonl"
            contents = b"".join(canonical(item) + b"\n" for item in rows)
            (root / name).write_bytes(contents)
            sources.append(LocalSource(
                source_id, name, f"fixture:{source_id}", sha256(contents),
                FIXTURE_LICENSE, "NOTICE.txt", sha256(notice), purpose, split,
            ))
        return build_corpus(root, target, dataset_id="phase03_original_pilot", sources=sources)


def tokenizer_demo(tokenizer: ByteBPE) -> dict[str, Any]:
    examples = {}
    for label, text in EXAMPLES.items():
        ids = tokenizer.encode(text, bos=True, eos=True)
        decoded = tokenizer.decode(ids, skip_special=True)
        if decoded != text:
            raise ValueError("Demonstration lost input text")
        examples[label] = {"text": text, "ids": ids, "decoded": decoded, "exact": True}
    return {"tokenizer_fingerprint": tokenizer.identity.fingerprint, "examples": examples}


def tokenizer_benchmark(dataset: UniversalDataset, sizes: list[int]) -> dict[str, Any]:
    if not 1 <= len(sizes) <= 8 or len(set(sizes)) != len(sizes):
        raise ValueError("Select at most eight distinct vocabulary sizes")
    results = []
    for size in sizes:
        config = BPEConfig(vocab_size=size)
        tracemalloc.start()
        start = time.perf_counter()
        try:
            tokenizer = ByteBPE.fit(dataset, config)
            _, peak_train = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        fit_seconds = time.perf_counter() - start
        encoded = {label: tokenizer.encode(value) for label, value in EXAMPLES.items()}
        used = {token for ids in encoded.values() for token in ids}
        metrics = {}
        byte_count = char_count = token_count = 0
        for label, value in EXAMPLES.items():
            byte_length = len(value.encode("utf-8"))
            tokens = len(encoded[label])
            byte_count += byte_length
            char_count += len(value)
            token_count += tokens
            metrics[label] = {
                "bytes": byte_length, "characters": len(value), "tokens": tokens,
                "bytes_per_token": byte_length / tokens, "tokens_per_character": tokens / len(value),
                "exact_round_trip": tokenizer.decode(encoded[label]) == value,
            }
        repeats = 100
        start = time.perf_counter()
        for _ in range(repeats):
            for text in EXAMPLES.values():
                tokenizer.encode(text)
        throughput = byte_count * repeats / (time.perf_counter() - start)
        tracemalloc.start()
        try:
            for text in EXAMPLES.values():
                tokenizer.decode(tokenizer.encode(text))
            _, peak_roundtrip = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        results.append({
            "requested_vocabulary": size, "learned_vocabulary": tokenizer.identity.vocab_size,
            "tokenizer_fingerprint": tokenizer.identity.fingerprint,
            "training": tokenizer.manifest()["training"],
            "bytes_per_token": byte_count / token_count, "tokens_per_character": token_count / char_count,
            "encode_bytes_per_second": throughput, "encode_repetitions": repeats,
            "used_token_ids": len(used), "utilization": len(used) / tokenizer.identity.vocab_size,
            "round_trip_exact": all(item["exact_round_trip"] for item in metrics.values()),
            "python_whitespace_exact": metrics["python"]["exact_round_trip"],
            "fit_seconds_under_tracemalloc": fit_seconds, "fit_peak_traced_bytes": peak_train,
            "roundtrip_peak_traced_bytes": peak_roundtrip, "examples": metrics,
        })
    return {"schema_version": 1, "dataset_fingerprint": dataset.fingerprint, "results": results}


def cluster_demo(output: Path) -> dict[str, Any]:
    from indian_ai_lab.cluster import (
        ClusterState,
        Coordinator,
        HostRequirements,
        HostStatus,
        Job,
        Node,
        TransferAuthorization,
    )
    from indian_ai_lab.migration import checkpoint_reference, save_migration, verify_migration
    from indian_ai_lab.storage.run_registry import get_checkpoints_root, get_runs_root
    from indian_ai_lab.training.config import Phase01Config
    from indian_ai_lab.training.engine import RudraTrainingEngine

    output.mkdir(parents=True, exist_ok=False)
    config = Phase01Config()
    config = replace(config, training=replace(config.training, device="cpu", max_steps=2, checkpoint_every_steps=1))
    run_id = "local_migration_demo"
    origin = output / "source"
    origin.mkdir()
    engine = RudraTrainingEngine(config, origin)
    bounded_run = engine.run(run_id=run_id, stop_after_steps=1)
    if bounded_run["steps_completed"] != 1 or bounded_run["last_checkpoint_generation"] != "step_000001":
        raise RuntimeError("Expected a step-one checkpoint for the local simulation")
    run_checkpoints = get_checkpoints_root(origin) / run_id
    generation = run_checkpoints / "step_000001"
    checkpoint = checkpoint_reference(generation)
    state = ClusterState(
        1, "demo_cluster", "demo_admin", run_id, "experimental_mlp", 1, "initial_host", 1, 1,
        (Node("initial_host", ("coordinator", "worker", "standby"), True),
         Node("alternate_host", ("coordinator", "standby"), True)),
        HostRequirements(), 2, 0,
    )
    coordinator = Coordinator(state)
    reachable = {"initial_host", "alternate_host"}
    job = Job("job_1", "initial_host", 1, 1)
    coordinator.issue("initial_host", job, reachable=reachable)
    coordinator.accept(
        "initial_host", job=job, update_id="update_1", worker_id="initial_host",
        cluster_id=state.cluster_id, run_id=state.run_id, reachable=reachable,
    )
    coordinator.quiesce("initial_host", 1)
    target = output / "target"
    target.mkdir()
    shutil.copytree(get_runs_root(origin) / run_id, get_runs_root(target) / run_id)
    copied = get_checkpoints_root(target) / run_id / generation.name
    shutil.copytree(generation, copied)
    shutil.copy2(run_checkpoints / "latest.json", copied.parent / "latest.json")
    if checkpoint_reference(copied) != checkpoint:
        raise RuntimeError("Copied generation failed verification")
    coordinator.commit(
        "initial_host", 1, checkpoint, durable=dict.fromkeys(reachable, checkpoint.sha256), reachable=reachable,
    )
    fingerprint = save_migration(output / "migration.json", generation, coordinator.snapshot())
    verified = verify_migration(output / "migration.json", copied, fingerprint)
    authorization = TransferAuthorization(
        state.administrator_id, state.cluster_id, run_id, "initial_host", "alternate_host",
        1, 1, checkpoint.sha256, fingerprint,
    )
    simulated_status = HostStatus(512 * 1024**2, 512 * 1024**2, ("1.0.0",), True, None, None)
    after = coordinator.transfer(authorization, verified, simulated_status, reachable=reachable)
    try:
        coordinator.issue("initial_host", job, reachable=reachable)
    except PermissionError:
        pass
    else:
        raise RuntimeError("Old coordinator retained write authority")
    resumed = RudraTrainingEngine(config, target).run(resume_from_run_id=run_id)
    if resumed["status"] != "COMPLETED" or resumed["resumed_from_generation"] != generation.name:
        raise RuntimeError("Transferred checkpoint failed to resume")
    payload = {
        "status": "PASS", "simulation": "local only", "old_coordinator": state.coordinator_id,
        "new_coordinator": after.coordinator_id, "epoch": after.epoch, "run_id": after.run_id,
        "model_id": after.model_id, "model_version": after.model_version, "stale_epoch_rejected": True,
        "committed_round": after.committed_round, "checkpoint_step": checkpoint.step,
        "resumed_training_step": resumed["steps_completed"], "migration_fingerprint": fingerprint,
    }
    atomic_write_json(output / "simulation.json", payload)
    return payload
