"""Streaming, document-bounded next-token batches for a future language model."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import asdict, dataclass
from typing import Any

from indian_ai_lab.data_factory.universal import DatasetAdapter
from indian_ai_lab.tokenizer import Tokenizer, TokenizerIdentity


@dataclass(frozen=True)
class DocumentWindow:
    document_id: str
    token_offset: int
    starts_document: bool
    ends_document: bool


@dataclass(frozen=True)
class NextTokenBatch:
    schema_version: int
    input_ids: tuple[tuple[int, ...], ...]
    target_ids: tuple[tuple[int, ...], ...]
    valid_token_mask: tuple[tuple[bool, ...], ...]
    valid_token_count: int
    sequence_length: int
    tokenizer_fingerprint: str
    dataset_fingerprint: str
    documents: tuple[DocumentWindow, ...]


def model_tokenizer_config(model_config: dict[str, Any], tokenizer: Tokenizer) -> dict[str, Any]:
    if "tokenizer" in model_config:
        require_model_tokenizer(model_config, tokenizer)
    config = {**model_config, "tokenizer": asdict(tokenizer.identity)}
    checkpoint_tokenizer_identity(config)
    return config


def checkpoint_tokenizer_identity(model_config: dict[str, Any]) -> TokenizerIdentity:
    identity = model_config.get("tokenizer")
    if not isinstance(identity, dict) or set(identity) != {"algorithm", "schema_version", "fingerprint", "vocab_size"}:
        raise ValueError("Invalid model tokenizer identity")
    tokenizer = TokenizerIdentity(**identity)
    model_vocab = model_config.get("vocab_size", tokenizer.vocab_size)
    if type(model_vocab) is not int or model_vocab != tokenizer.vocab_size:
        raise ValueError("Model vocabulary size does not match its tokenizer")
    return tokenizer


def require_model_tokenizer(model_config: dict[str, Any], tokenizer: Tokenizer) -> None:
    if checkpoint_tokenizer_identity(model_config) != tokenizer.identity:
        raise ValueError("Tokenizer does not match the model checkpoint")


def next_token_batches(
    dataset: DatasetAdapter, tokenizer: Tokenizer, *, sequence_length: int, batch_size: int,
    purpose: str = "pretraining", split: str = "train",
) -> Iterator[NextTokenBatch]:
    if type(sequence_length) is not int or not 1 <= sequence_length <= 4096:
        raise ValueError("Sequence length must be in 1–4096")
    if type(batch_size) is not int or not 1 <= batch_size <= 256:
        raise ValueError("Batch size must be in 1–256")
    x_rows, y_rows, masks, windows = [], [], [], []
    for document_id, text in dataset.documents(purpose, split):
        ids = tokenizer.encode(text, bos=True, eos=True)
        for offset in range(0, len(ids) - 1, sequence_length):
            valid = min(sequence_length, len(ids) - 1 - offset)
            padding = [tokenizer.pad_id] * (sequence_length - valid)
            x_rows.append(tuple(ids[offset:offset + valid] + padding))
            y_rows.append(tuple(ids[offset + 1:offset + valid + 1] + padding))
            masks.append((True,) * valid + (False,) * len(padding))
            windows.append(DocumentWindow(document_id, offset, offset == 0, offset + valid == len(ids) - 1))
            if len(windows) == batch_size:
                yield NextTokenBatch(
                    1, tuple(x_rows), tuple(y_rows), tuple(masks), sum(map(sum, masks)), sequence_length,
                    tokenizer.identity.fingerprint, dataset.fingerprint, tuple(windows),
                )
                x_rows, y_rows, masks, windows = [], [], [], []
    if windows:
        yield NextTokenBatch(
            1, tuple(x_rows), tuple(y_rows), tuple(masks), sum(map(sum, masks)), sequence_length,
            tokenizer.identity.fingerprint, dataset.fingerprint, tuple(windows),
        )
