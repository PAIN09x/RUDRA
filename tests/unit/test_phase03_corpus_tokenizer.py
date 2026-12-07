"""Corpus, tokenizer and next-token batch contract tests."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from indian_ai_lab.data.token_batches import (
    model_tokenizer_config,
    next_token_batches,
    require_model_tokenizer,
)
from indian_ai_lab.data_factory.config import FIXTURE_LICENSE, canonical, digest, sha256
from indian_ai_lab.data_factory.sources import BudgetExceeded
from indian_ai_lab.data_factory.universal import (
    LocalSource,
    UniversalDataset,
    build_corpus,
    validate_record,
    verify_math_answer,
)
from indian_ai_lab.phase03_demo import EXAMPLES, demo_corpus
from indian_ai_lab.tokenizer import BPEConfig, ByteBPE


def _source(
    root: Path, name: str, text: str, split: str, purpose: str = "pretraining",
) -> LocalSource:
    raw = canonical({"schema_version": 1, "kind": "text", "text": text}) + b"\n"
    (root / f"{name}.jsonl").write_bytes(raw)
    notice = b"TEAM HIND original test fixture\n"
    (root / "NOTICE.txt").write_bytes(notice)
    return LocalSource(
        name, f"{name}.jsonl", f"fixture:{name}", sha256(raw), FIXTURE_LICENSE,
        "NOTICE.txt", sha256(notice), purpose, split,
    )


def test_universal_identity_and_modality_partitions(tmp_path: Path) -> None:
    a = demo_corpus(tmp_path / "a")
    b = demo_corpus(tmp_path / "b")
    assert a == b
    data = UniversalDataset(tmp_path / "a", b["fingerprint"])
    stats = data.verify()
    assert stats["records"] == {
        "pretraining/train": 16, "pretraining/validation": 4, "pretraining/test": 1,
        "instruction/train": 3, "instruction/validation": 0, "instruction/test": 0,
    }
    assert sum("return" in text for _, text in data.documents("pretraining", "train")) == 4
    instruction = [json.loads(text) for _, text in data.documents("instruction", "train")]
    assert any(item.get("verifier") == "exact_text_v1" for item in instruction)
    math = next(item for item in instruction if item.get("verifier") == "exact_text_v1")
    math.update(schema_version=1, kind="math")
    assert verify_math_answer(math, "11")
    assert not verify_math_answer(math, "011")
    with pytest.raises(FileExistsError):
        demo_corpus(tmp_path / "a")


@pytest.mark.parametrize(("row", "purpose"), [
    ({"kind": "code", "language": "python", "text": "def invalid("}, "pretraining"),
    ({"kind": "text", "text": "plain text"}, "instruction"),
    ({"kind": "image", "text": "unsupported"}, "pretraining"),
    ({"kind": "conversation", "messages": [{"role": "assistant", "content": "first"}]}, "instruction"),
    ({"kind": "math", "problem": "1+1", "answer": "2", "verifier": "execute_python"}, "instruction"),
    ({"kind": "instruction", "instruction": "", "response": "example"}, "instruction"),
])
def test_invalid_modality_rows(row: dict, purpose: str) -> None:
    with pytest.raises(ValueError):
        validate_record({"schema_version": 1, **row}, purpose, FIXTURE_LICENSE)


def test_plain_text_does_not_use_python_parser() -> None:
    row = {"schema_version": 1, "kind": "text", "text": "def is plain prose here!\r\n"}
    assert validate_record(row, "pretraining", FIXTURE_LICENSE) == row["text"]


def test_ram_guard_runs_during_input_stream(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = _source(tmp_path, "training", "original example", "train")
    available = iter([999_999, 999_999, 0])
    monkeypatch.setattr(
        "indian_ai_lab.data_factory.universal.psutil.virtual_memory",
        lambda: SimpleNamespace(available=next(available)),
    )
    with pytest.raises(BudgetExceeded, match="RAM"):
        build_corpus(tmp_path, tmp_path / "output", dataset_id="example", sources=[source], min_ram_bytes=1000)
    assert not (tmp_path / "output").exists()


def test_private_boundary_and_public_split_leakage(tmp_path: Path) -> None:
    train = _source(tmp_path, "training", "first source", "train")
    duplicate = _source(tmp_path, "validation", " First  SOURCE ", "validation")
    with pytest.raises(ValueError, match="Duplicate"):
        build_corpus(tmp_path, tmp_path / "bad", dataset_id="example", sources=[train, duplicate])
    private = _source(tmp_path, "private", "FIRST SOURCE", "private", "private")
    with pytest.raises(ValueError, match="private evaluation"):
        build_corpus(tmp_path, tmp_path / "bad", dataset_id="example", sources=[train, private])
    assert not (tmp_path / "bad").exists()
    private = _source(tmp_path, "private", "held back original", "private", "private")
    result = build_corpus(tmp_path, tmp_path / "clean", dataset_id="example", sources=[private, train])
    assert result["private_evaluation"]["version"] == "1.0.0"
    assert "held back original" not in (tmp_path / "clean" / "manifest.json").read_text("utf-8")
    assert not (tmp_path / "clean" / "license-private.txt").exists()
    private2 = _source(tmp_path, "private", "different held back original", "private", "private")
    changed = build_corpus(tmp_path, tmp_path / "changed", dataset_id="example", sources=[private2, train])
    assert changed["fingerprint"] != result["fingerprint"]
    assert changed["private_evaluation"]["fingerprint"] != result["private_evaluation"]["fingerprint"]


def test_license_evidence_and_shard_tampering(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    manifest = demo_corpus(root)
    license_file = root / "license-pretraining_train.txt"
    original = license_file.read_bytes()
    license_file.write_bytes(b"tampered\n")
    with pytest.raises(ValueError, match="license evidence"):
        UniversalDataset(root).verify()
    license_file.write_bytes(original)
    shard = root / manifest["shards"][0]["path"]
    shard.write_bytes(b"tampered\n")
    with pytest.raises(ValueError, match="Shard size"):
        UniversalDataset(root).verify()
    with pytest.raises(ValueError, match="fingerprint"):
        UniversalDataset(root, "a" * 64)


def test_bpe_train_partition_and_deterministic_serialization(tmp_path: Path) -> None:
    train = _source(tmp_path, "training", "ababa abracadabra", "train")
    validation = _source(tmp_path, "validation", "ZZZZZZZZZZZZZZZZZZZZZZZZZZZZZZ", "validation")
    test = _source(tmp_path, "test", "YYYYYYYYYYYYYYYYYYYYYYYYYYYY", "test")
    private = _source(tmp_path, "private", "WWWWWWWWWWWWWWWWWWWWWWWWWW", "private", "private")
    root = tmp_path / "corpus"
    manifest = build_corpus(tmp_path, root, dataset_id="example", sources=[validation, train, private, test])
    dataset = UniversalDataset(root)
    config = BPEConfig(vocab_size=275)
    first = ByteBPE.fit(dataset, config)
    # The fitting entry point does not open any held-out shard.
    for item in manifest["shards"]:
        if item["split"] != "train":
            (root / item["path"]).unlink()
    second = ByteBPE.fit(dataset, config)
    first.save(tmp_path / "first.json")
    second.save(tmp_path / "second.json")
    assert (tmp_path / "first.json").read_bytes() == (tmp_path / "second.json").read_bytes()
    assert first.manifest()["training"]["documents"] == 1
    for token in ("W", "Y", "Z"):
        assert first.encode(token * 10) == [ord(token)] * 10
    assert first.manifest()["merges"][0] == [97, 98]


@pytest.mark.parametrize("text", [*EXAMPLES.values(), "\r\n\x00\t  ", "<BOS> <EOS> <PAD>", ""])
def test_utf8_exact_roundtrip_and_control_isolation(tmp_path: Path, text: str) -> None:
    demo_corpus(tmp_path / "corpus")
    tokenizer = ByteBPE.fit(UniversalDataset(tmp_path / "corpus"), BPEConfig())
    ids = tokenizer.encode(text)
    assert not {256, 257, 258}.intersection(ids)
    assert tokenizer.decode(ids) == text
    with pytest.raises(ValueError, match="Control token"):
        tokenizer.decode(tokenizer.encode(text, bos=True, eos=True))
    assert tokenizer.decode([256, *ids, 257, 258], skip_special=True) == text


def test_bpe_invalid_bytes_and_artifact_rejection(tmp_path: Path) -> None:
    demo_corpus(tmp_path / "corpus")
    tokenizer = ByteBPE.fit(UniversalDataset(tmp_path / "corpus"), BPEConfig())
    data = b"\x80\xff\xed\xa0\x80\x00"
    ids = tokenizer.encode_bytes(data)
    assert tokenizer.decode_bytes(ids) == data
    with pytest.raises(UnicodeDecodeError):
        tokenizer.decode(ids)
    with pytest.raises(ValueError, match="Unknown token"):
        tokenizer.decode([tokenizer.identity.vocab_size])
    artifact = tmp_path / "tokenizer.json"
    tokenizer.save(artifact)
    assert ByteBPE.load(artifact, tokenizer.identity.fingerprint).identity == tokenizer.identity
    payload = tokenizer.manifest()
    payload["fingerprint"] = "0" * 64
    artifact.write_bytes(canonical(payload))
    with pytest.raises(ValueError, match="fingerprint mismatch"):
        ByteBPE.load(artifact)
    payload.pop("fingerprint")
    payload["merges"][0] = [97, 256]
    artifact.write_bytes(canonical({**payload, "fingerprint": digest(payload)}))
    with pytest.raises(ValueError, match="reserved"):
        ByteBPE.load(artifact)


def test_next_token_windows_and_checkpoint_identity(tmp_path: Path) -> None:
    source_a = _source(tmp_path, "a", "abc", "train")
    source_b = _source(tmp_path, "b", "z", "train")
    root = tmp_path / "corpus"
    build_corpus(tmp_path, root, dataset_id="tokens", sources=[source_a, source_b])
    corpus = UniversalDataset(root)
    base = ByteBPE.fit(corpus, BPEConfig(vocab_size=259))
    other = ByteBPE.fit(corpus, BPEConfig(vocab_size=260))
    model = model_tokenizer_config({"model_type": "fixture"}, base)
    require_model_tokenizer(model, base)
    with pytest.raises(ValueError, match="does not match"):
        model_tokenizer_config(model, other)
    with pytest.raises(ValueError, match="vocabulary size"):
        model_tokenizer_config({"vocab_size": 20}, base)
    artifact = tmp_path / "pinned.json"
    base.save(artifact)
    base.save(artifact)
    with pytest.raises(FileExistsError, match="different tokenizer"):
        other.save(artifact)
    docs = dict(corpus.documents("pretraining", "train"))
    batches = list(next_token_batches(corpus, base, sequence_length=3, batch_size=2))
    assert sum(batch.valid_token_count for batch in batches) == sum(len(text) + 1 for text in docs.values())
    for batch in batches:
        assert batch.dataset_fingerprint == corpus.fingerprint
        assert batch.tokenizer_fingerprint == base.identity.fingerprint
        for x, y, mask, window in zip(batch.input_ids, batch.target_ids, batch.valid_token_mask, batch.documents, strict=True):
            full = base.encode(docs[window.document_id], bos=True, eos=True)
            count = sum(mask)
            offset = window.token_offset
            assert x[:count] == tuple(full[offset:offset + count])
            assert y[:count] == tuple(full[offset + 1:offset + count + 1])
            assert x[count:] == y[count:] == (base.pad_id,) * (3 - count)
            assert window.starts_document == (offset == 0)
            assert window.ends_document == (offset + count == len(full) - 1)
