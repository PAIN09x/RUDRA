"""Build new experimental artifacts with reviewed origins and bounded input."""

from __future__ import annotations

from pathlib import Path

from indian_ai_lab.data_factory.config import (
    FIXTURE_LICENSE,
    FactoryConfig,
    Limits,
    canonical,
    sha256,
)
from indian_ai_lab.data_factory.sources import Budget, notice, read_python
from indian_ai_lab.data_factory.universal import (
    LocalSource,
    UniversalDataset,
    build_corpus,
    require_ram,
)
from indian_ai_lab.phase03_demo import EXAMPLES, TRAIN
from indian_ai_lab.tokenizer import BPEConfig, ByteBPE

MAX_INPUT_BYTES = 48 * 1024
ORIGINAL_LESSONS = (
    "A thermometer measures temperature. Water can freeze when it becomes cold enough.",
    "A seed needs water and suitable warmth. A root can grow down into damp soil.",
    "A map uses a scale. The scale tells you how a distance on paper relates to the real distance.",
    "A queue serves items in arrival order. The first item placed in the queue is the first item removed.",
    "A triangle has three sides. The perimeter is the sum of the lengths of the three sides.",
    "A shadow forms on the side away from a light source. Moving the light changes the shadow.",
)


def prepare(root: Path, output: Path, *, external: bool = False) -> tuple[UniversalDataset, ByteBPE]:
    """Build Phase 04 artifacts without mutating the Phase 03 originals."""
    require_ram(256 * 1024**2)
    output.mkdir(parents=True, exist_ok=False)
    inputs = output / "inputs"
    inputs.mkdir()
    sources = []

    def add(source_id: str, rows: list[dict[str, str]], split: str, evidence: bytes, *,
            license_id: str = FIXTURE_LICENSE, origin: str | None = None, revision: str | None = None) -> None:
        content = b"".join(canonical({"schema_version": 1, **row}) + b"\n" for row in rows)
        path, evidence_path = f"{source_id}.jsonl", f"{source_id}.txt"
        (inputs / path).write_bytes(content)
        (inputs / evidence_path).write_bytes(evidence)
        sources.append(LocalSource(
            source_id, path, origin or f"fixture:{source_id}", revision or sha256(content),
            license_id, evidence_path, sha256(evidence), "pretraining", split,
        ))

    approved = b"Original TEAM HIND local RUDRA experiment fixtures.\n"
    add("original_train", [
        {"kind": "text", "text": text + "\n"}
        for text in (*[item for language in TRAIN.values() for item in language], *ORIGINAL_LESSONS)
    ] + [
        {"kind": "code", "language": "python", "text": f"def {name}(values):\n    return {expr}\n"}
        for name, expr in (("first_value", "values[0]"), ("count_values", "len(values)"), ("total_values", "sum(values)"))
    ], "train", approved)
    add("original_validation", [
        {"kind": "text", "text": EXAMPLES["english"]}, {"kind": "text", "text": EXAMPLES["gujarati"]},
        {"kind": "code", "language": "python", "text": EXAMPLES["python"]},
    ], "validation", approved)
    add("original_test", [
        {"kind": "text", "text": EXAMPLES["hindi"]}, {"kind": "text", "text": EXAMPLES["mixed"]},
        {"kind": "text", "text": "The cart rolled slowly down the path after the rain.\n"},
        {"kind": "code", "language": "python", "text": "def middle(values):\n    return values[len(values) // 2]\n"},
    ], "test", approved)
    if external:
        config = FactoryConfig.read(root / "configs" / "dataset_phase02.json")
        source = next(entry for entry in config.sources if entry.source_id == "pallets-itsdangerous")
        budget = Budget(Limits(
            file_bytes=16 * 1024, raw_bytes=32 * 1024, work_bytes=128 * 1024,
            min_disk_bytes=512 * 1024**2, seconds=30, network_timeout=6, retries=1,
        ), inputs)
        budget.check()
        evidence = notice(root, source, budget)
        rows = []
        for path in ("src/itsdangerous/__init__.py", "src/itsdangerous/_json.py", "src/itsdangerous/exc.py"):
            require_ram(256 * 1024**2)
            rows.append({"kind": "code", "language": "python", "text": read_python(root, source, path, budget).decode()})
        add(source.source_id, rows, "train", evidence, license_id=source.license_id,
            origin=source.repository, revision=source.revision)

    build_corpus(inputs, output / "corpus", dataset_id="phase04_experimental_v001", sources=sources)
    dataset = UniversalDataset(output / "corpus")
    measured_bytes = sum(len(text.encode()) for _, text in dataset.documents("pretraining", "train"))
    vocab = 384 if measured_bytes < 4096 else 512
    tokenizer = ByteBPE.fit(dataset, BPEConfig(vocab_size=vocab, max_training_bytes=MAX_INPUT_BYTES))
    tokenizer.save(output / "tokenizer.json")
    return dataset, tokenizer
