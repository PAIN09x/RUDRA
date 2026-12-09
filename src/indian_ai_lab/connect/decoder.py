"""The bounded scratch decoder workload admitted by Connect."""

from __future__ import annotations

from pathlib import Path

import torch

from indian_ai_lab.connect.tensors import WIRE
from indian_ai_lab.distributed.decoder_run import DecoderRun
from indian_ai_lab.phase04_corpus import prepare
from indian_ai_lab.training.config import TrainingSpec
from indian_ai_lab.training.decoder import DecoderConfig
from indian_ai_lab.training.language_model import (
    IGNORE,
    PRESETS,
    LMRunConfig,
    load_artifacts,
    tensors_for_split,
)
from indian_ai_lab.utils.validation import atomic_write_json, load_json_config

FIXTURE_DATASET = "8a3a2581665104c04bfb1ef7c20bad1ae1b89591ad677bdfdb1fa4ad807c7753"
FIXTURE_TOKENIZER = "7cc58b1cbaa8b36e02a62b4a736de4cdf1c0945815d1699338ad02b4be10ff70"


def debug_config(project: Path, root: Path, run: str, rounds: int) -> DecoderRun:
    """Prepare only the repository's built-in, non-sensitive corpus for the pilot."""
    from indian_ai_lab.distributed.process import DECODER_CEILING, DECODER_PREFLIGHT, check_memory

    torch.set_num_threads(1)
    check_memory(DECODER_PREFLIGHT, DECODER_CEILING)
    config_path = root / "config.json"
    if config_path.is_file():
        lm = LMRunConfig.from_dict(load_json_config(config_path))
    else:
        dataset, tokenizer = prepare(project, root, external=False)
        model = DecoderConfig(vocab_size=tokenizer.identity.vocab_size, max_sequence_length=32, **PRESETS["debug"])
        training = TrainingSpec(
            device="cpu", seed=101, max_steps=rounds, max_epochs=rounds, warmup_steps=min(4, rounds // 4),
            micro_batch_size=2, gradient_accumulation_steps=2,
        )
        lm = LMRunConfig(model, training, root / "corpus", root / "tokenizer.json",
                         dataset.fingerprint, tokenizer.identity.fingerprint, 32)
        atomic_write_json(config_path, lm.to_dict())
    if lm.training.max_steps != rounds:
        raise ValueError("Resume the debug run with its original round limit.")
    return DecoderRun.build("rudra_connect_debug", run, lm)


class DecoderPilot:
    def __init__(self, config: DecoderRun) -> None:
        lm = config.lm
        model = lm.model
        expected = DecoderConfig(vocab_size=model.vocab_size, max_sequence_length=32, **PRESETS["debug"])
        if config.is_canonical or model != expected or lm.context_length != 32 or model.parameter_count != 22_624:
            raise ValueError("Connect only admits the registered 22,624-parameter debug Transformer.")
        if (lm.dataset_fingerprint, lm.tokenizer_fingerprint) != (FIXTURE_DATASET, FIXTURE_TOKENIZER):
            raise ValueError("Connect only admits the pinned non-sensitive debug corpus and tokenizer.")
        dataset, tokenizer = load_artifacts(lm)
        self.config = config
        self.data = tensors_for_split(dataset, tokenizer, lm.context_length, "train")
        self.descriptor = {"wire": WIRE, "model": model.to_dict(), "context": lm.context_length,
                           "pad_id": tokenizer.pad_id, "ignore": IGNORE, "architecture": "scratch_decoder_v1"}

    def assignment(self, job: dict) -> dict:
        inputs, targets = self.config.batch(self.data, job["round"], job["slot"])
        return {**job, "inputs": inputs.tolist(), "targets": targets.tolist()}
