"""Deterministic byte-level BPE and the versioned tokenizer interface."""

from __future__ import annotations

import os
import tempfile
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

from indian_ai_lab.data_factory.artifacts import load_json
from indian_ai_lab.data_factory.config import digest, is_hash
from indian_ai_lab.data_factory.universal import PURPOSES, DatasetAdapter, require_ram
from indian_ai_lab.utils.validation import atomic_write_json

SCHEMA = 1
ALGORITHM = "byte_bpe_v1"
SPECIAL = {"bos": 256, "eos": 257, "pad": 258}
BASE_SIZE = 259
MAX_TOKEN_BYTES = 4096
MAX_DOCUMENT_BYTES = 1024**2
MAX_PAIR_VISITS = 50_000_000
Pair = tuple[int, int]


@dataclass(frozen=True)
class TokenizerIdentity:
    algorithm: str
    schema_version: int
    fingerprint: str
    vocab_size: int

    def __post_init__(self) -> None:
        if not isinstance(self.algorithm, str) or not self.algorithm or len(self.algorithm) > 80:
            raise ValueError("Invalid tokenizer algorithm identity")
        if type(self.schema_version) is not int or self.schema_version < 1 or not is_hash(self.fingerprint):
            raise ValueError("Invalid tokenizer artifact identity")
        if type(self.vocab_size) is not int or not 3 <= self.vocab_size <= 2**31 - 1:
            raise ValueError("Invalid tokenizer vocabulary size")


class Tokenizer(Protocol):
    @property
    def identity(self) -> TokenizerIdentity: ...

    @property
    def pad_id(self) -> int: ...

    def encode(self, text: str, *, bos: bool = False, eos: bool = False) -> list[int]: ...

    def decode(self, ids: Iterable[int], *, skip_special: bool = False) -> str: ...


@dataclass(frozen=True)
class BPEConfig:
    vocab_size: int = 512
    min_pair_frequency: int = 2
    max_training_bytes: int = 256 * 1024
    min_ram_bytes: int = 256 * 1024**2

    def __post_init__(self) -> None:
        limits = {
            "vocab_size": (BASE_SIZE, 4096),
            "min_pair_frequency": (1, MAX_DOCUMENT_BYTES),
            "max_training_bytes": (1, MAX_DOCUMENT_BYTES),
            "min_ram_bytes": (1, 2**40),
        }
        for key, (lower, upper) in limits.items():
            value = getattr(self, key)
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"{key} must be an integer in [{lower}, {upper}]")


def _replace_pair(ids: Sequence[int], pair: Pair, replacement: int) -> list[int]:
    merged = []
    position = 0
    while position < len(ids):
        left = ids[position]
        if left == pair[0] and position + 1 < len(ids) and ids[position + 1] == pair[1]:
            merged.append(replacement)
            position += 2
        else:
            merged.append(left)
            position += 1
    return merged


class ByteBPE:
    """Each ID expands to a fixed byte string, with control IDs outside the byte alphabet."""

    def __init__(self, payload: dict[str, Any]) -> None:
        if set(payload) != {"schema_version", "algorithm", "special", "config", "training", "merges"}:
            raise ValueError("Unexpected tokenizer manifest fields")
        if type(payload["schema_version"]) is not int or payload["schema_version"] != SCHEMA:
            raise ValueError("Unsupported tokenizer schema")
        special = payload["special"]
        if payload["algorithm"] != ALGORITHM or special != SPECIAL or any(type(v) is not int for v in special.values()):
            raise ValueError("Unsupported tokenizer algorithm or special tokens")
        if not isinstance(payload["config"], dict) or set(payload["config"]) != set(asdict(BPEConfig())):
            raise ValueError("Invalid BPE configuration")
        config = BPEConfig(**payload["config"])
        training = payload["training"]
        if not isinstance(training, dict) or set(training) != {"dataset_fingerprint", "purpose", "split", "bytes", "documents"}:
            raise ValueError("Invalid tokenizer training metadata")
        if not is_hash(training["dataset_fingerprint"]) or training["purpose"] not in PURPOSES or training["split"] != "train":
            raise ValueError("Tokenizer must identify a declared training partition")
        bytes_used, document_count = training["bytes"], training["documents"]
        if type(bytes_used) is not int or type(document_count) is not int or not 0 < document_count <= bytes_used <= config.max_training_bytes:
            raise ValueError("Invalid tokenizer training counts")
        merges = payload["merges"]
        if not isinstance(merges, list) or len(merges) > config.vocab_size - BASE_SIZE:
            raise ValueError("Merge list exceeds requested vocabulary size")
        self._vocab = {i: bytes([i]) for i in range(256)}
        self._ranks: dict[Pair, int] = {}
        for token_id, raw in enumerate(merges, start=BASE_SIZE):
            if not isinstance(raw, list) or len(raw) != 2 or any(type(i) is not int or i not in self._vocab for i in raw):
                raise ValueError("Merge references an invalid, reserved, or future token")
            pair = (raw[0], raw[1])
            if pair in self._ranks:
                raise ValueError("Duplicate merge pair")
            token = self._vocab[pair[0]] + self._vocab[pair[1]]
            if len(token) > MAX_TOKEN_BYTES:
                raise ValueError("Merged token exceeds byte limit")
            self._ranks[pair] = token_id
            self._vocab[token_id] = token
        self._config = config
        self._training = dict(training)
        self._identity = TokenizerIdentity(ALGORITHM, SCHEMA, digest(self._payload()), BASE_SIZE + len(merges))

    @property
    def identity(self) -> TokenizerIdentity:
        return self._identity

    @property
    def pad_id(self) -> int:
        return SPECIAL["pad"]

    def _payload(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA, "algorithm": ALGORITHM, "special": dict(SPECIAL),
            "config": asdict(self._config), "training": dict(self._training),
            "merges": [list(pair) for pair in self._ranks],
        }

    def manifest(self) -> dict[str, Any]:
        return {**self._payload(), "fingerprint": self.identity.fingerprint}

    @classmethod
    def fit(cls, dataset: DatasetAdapter, config: BPEConfig, purpose: str = "pretraining") -> ByteBPE:
        """Read complete documents exclusively from the verified training split."""
        documents = []
        byte_count = 0
        for _, text in dataset.documents(purpose, "train", min_ram_bytes=config.min_ram_bytes):
            raw = text.encode("utf-8")
            byte_count += len(raw)
            if byte_count > config.max_training_bytes:
                raise ValueError("Training partition exceeds the configured BPE byte limit")
            documents.append(raw)
        if not documents:
            raise ValueError("Selected training partition has no documents")
        document_count = len(documents)
        sequences: list[Sequence[int]] = list(documents)
        sizes = {i: 1 for i in range(256)}
        merges = []
        pair_visits = 0
        for token_id in range(BASE_SIZE, config.vocab_size):
            require_ram(config.min_ram_bytes)
            pair_visits += sum(len(ids) - 1 for ids in sequences)
            if pair_visits > MAX_PAIR_VISITS:
                raise ValueError("BPE reference training exceeded its pair-scan budget")
            counts: Counter[Pair] = Counter()
            for ids in sequences:
                counts.update(zip(ids, ids[1:], strict=False))
            eligible = (pair for pair, frequency in counts.items() if (
                frequency >= config.min_pair_frequency and sizes[pair[0]] + sizes[pair[1]] <= MAX_TOKEN_BYTES
            ))
            pair = min(eligible, key=lambda pair: (-counts[pair], pair), default=None)
            if pair is None:
                break
            sizes[token_id] = sizes[pair[0]] + sizes[pair[1]]
            merges.append(list(pair))
            sequences = [_replace_pair(ids, pair, token_id) for ids in sequences]
        return cls({
            "schema_version": SCHEMA, "algorithm": ALGORITHM, "special": SPECIAL, "config": asdict(config),
            "training": {
                "dataset_fingerprint": dataset.fingerprint, "purpose": purpose, "split": "train",
                "bytes": byte_count, "documents": document_count,
            },
            "merges": merges,
        })

    def encode(self, text: str, *, bos: bool = False, eos: bool = False) -> list[int]:
        return self.encode_bytes(text.encode("utf-8", errors="strict"), bos=bos, eos=eos)

    def encode_bytes(self, data: bytes, *, bos: bool = False, eos: bool = False) -> list[int]:
        if not isinstance(data, bytes) or len(data) > MAX_DOCUMENT_BYTES:
            raise ValueError("Expected a bounded byte document")
        if type(bos) is not bool or type(eos) is not bool:
            raise ValueError("Control tokens require explicit boolean flags")
        ids: Sequence[int] = data
        # A merge can only introduce pairs involving its new token ID. Such pairs
        # necessarily have later ranks, so each learned pair needs at most one pass.
        pairs = set(zip(ids, ids[1:], strict=False))
        visits = max(0, len(ids) - 1)
        for pair, token_id in self._ranks.items():
            if pair in pairs:
                visits += 2 * len(ids)
                if visits > MAX_PAIR_VISITS:
                    raise ValueError("BPE reference encoding exceeded its pair-scan budget")
                ids = _replace_pair(ids, pair, token_id)
                pairs = set(zip(ids, ids[1:], strict=False))
        return ([SPECIAL["bos"]] if bos else []) + list(ids) + ([SPECIAL["eos"]] if eos else [])

    def decode(self, ids: Iterable[int], *, skip_special: bool = False) -> str:
        return self.decode_bytes(ids, skip_special=skip_special).decode("utf-8", errors="strict")

    def decode_bytes(self, ids: Iterable[int], *, skip_special: bool = False) -> bytes:
        if type(skip_special) is not bool:
            raise ValueError("Control token handling requires an explicit boolean flag")
        output = bytearray()
        for count, token_id in enumerate(ids, start=1):
            if count > MAX_DOCUMENT_BYTES + 2 or type(token_id) is not int:
                raise ValueError("Invalid or oversized token stream")
            if token_id in SPECIAL.values():
                if not skip_special:
                    raise ValueError("Control token present; pass skip_special=True to remove it")
                continue
            if token_id not in self._vocab:
                raise ValueError("Unknown token ID")
            output.extend(self._vocab[token_id])
            if len(output) > MAX_DOCUMENT_BYTES:
                raise ValueError("Decoded data exceeds byte limit")
        return bytes(output)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent, prefix=".tokenizer-") as directory:
            staged = Path(directory) / "tokenizer.json"
            atomic_write_json(staged, self.manifest())
            try:
                os.link(staged, path)
            except FileExistsError:
                if self.load(path).identity != self.identity:
                    raise FileExistsError("Refusing to replace a different tokenizer artifact") from None

    @classmethod
    def load(cls, path: Path, expected_fingerprint: str | None = None) -> ByteBPE:
        if path.is_symlink() or path.is_junction() or path.stat().st_size > 512 * 1024:
            raise ValueError("Unsafe or oversized tokenizer artifact")
        payload = load_json(path)
        fingerprint = payload.pop("fingerprint", None)
        tokenizer = cls(payload)
        if tokenizer.identity.fingerprint != fingerprint or (
            expected_fingerprint is not None and fingerprint != expected_fingerprint
        ):
            raise ValueError("Tokenizer fingerprint mismatch")
        return tokenizer
