"""Audit approved corpus splits and score a pinned scratch decoder on bounded original probes."""

from __future__ import annotations

import argparse
import re
import unicodedata
from itertools import combinations
from pathlib import Path

import torch
from torch.nn import functional as F

from indian_ai_lab.data_factory.universal import SPLITS, UniversalDataset
from indian_ai_lab.storage.manifest import compute_sha256
from indian_ai_lab.tokenizer import SPECIAL, ByteBPE
from indian_ai_lab.training.generation import generate, load_decoder
from indian_ai_lab.training.language_model import (
    CausalLMTask,
    LMRunConfig,
    load_artifacts,
    tensors_for_split,
)
from indian_ai_lab.utils.validation import atomic_write_json, load_json_config

TASKS = {
    "coding": (
        ("def is_even(n):\n    return n % 2 ==", (" 0", " 1", " 2"), 0),
        ("def area(width, height):\n    return width", (" + height", " * height", " / height"), 1),
    ),
    "arithmetic": (
        ("Compute 6 + 8. Answer:", (" 12", " 13", " 14"), 2),
        ("Compute 17 - 9. Answer:", (" 6", " 8", " 9"), 1),
        ("Compute 7 * 5. Answer:", (" 30", " 35", " 40"), 1),
    ),
}
AFFINITY_LIMIT = 0.6


def shingles(document: str) -> set[tuple[str, ...]]:
    # A diagnostic over normalized text. Preserve punctuation to retain code separators.
    tokens = unicodedata.normalize("NFKC", document).casefold().split()
    return set(zip(tokens, tokens[1:], tokens[2:], tokens[3:], tokens[4:], strict=False))


def audit_partitions(dataset: UniversalDataset) -> dict:
    counts = dataset.verify()
    sources = dataset.manifest["sources"]
    documents = {}
    for split in SPLITS:
        entries = []
        size = 0
        for record_id, document in dataset.documents("pretraining", split):
            size += len(document.encode("utf-8"))
            if len(entries) >= 128 or size > 256 * 1024:
                raise ValueError("Readiness diagnostics require a bounded pretraining corpus")
            entries.append((record_id, shingles(document)))
        documents[split] = entries
    comparisons = {}
    for left, right in combinations(SPLITS, 2):
        flagged = []
        examined = 0
        short_pairs = 0
        for first, first_set in documents[left]:
            for second, second_set in documents[right]:
                if not first_set or not second_set:
                    short_pairs += 1
                    continue
                examined += 1
                ratio = len(first_set & second_set) / len(first_set | second_set)
                if ratio >= AFFINITY_LIMIT:
                    flagged.append({"left_id": first, "right_id": second, "similarity": ratio})
        comparisons[f"{left}:{right}"] = {"examined": examined, "too_short": short_pairs, "flagged": flagged}
    return {"verified_public_records": counts, "dataset_fingerprint": dataset.fingerprint,
            "source_inventory": [{key: source[key] for key in ("source_id", "license_id", "purpose", "split")}
                                 for source in sources], "normalized_5_word_jaccard_threshold": AFFINITY_LIMIT,
            "cross_split_similarity": comparisons}


@torch.inference_mode()
def probe_choices(model, tokenizer: ByteBPE, device: torch.device, context_length: int) -> dict:
    scores = {}
    for kind, items in TASKS.items():
        results = []
        for prompt, alternatives, answer in items:
            prefix = [SPECIAL["bos"], *tokenizer.encode(prompt)]
            losses = []
            for continuation in alternatives:
                suffix = tokenizer.encode(continuation)
                if len(prefix) + len(suffix) > context_length:
                    raise ValueError("Scoring probe exceeds the approved checkpoint context")
                inputs = torch.tensor([prefix + suffix[:-1]], device=device)
                target = torch.tensor(suffix, device=device)
                logits = model(inputs)[0, len(prefix) - 1:]
                losses.append(F.cross_entropy(logits, target).item())
            winner = min(range(len(losses)), key=losses.__getitem__)
            results.append({"prompt": prompt, "choices": alternatives, "mean_token_nll": losses, "expected_index": answer,
                            "predicted_index": winner, "correct": winner == answer})
        scores[kind] = {"correct": sum(item["correct"] for item in results), "total": len(results), "cases": results}
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = LMRunConfig.from_dict(load_json_config(args.config))
    corpus, tokenizer = load_artifacts(config)
    evidence = audit_partitions(corpus)
    model, checkpoint, device = load_decoder(args.checkpoint, tokenizer, "cpu", args.checkpoint)
    task = CausalLMTask(tokenizer, config.context_length)
    if checkpoint["state"]["model_config"] != task.checkpoint_identity(config.model) or (
        checkpoint["state"]["dataset_fingerprint"] != corpus.fingerprint
    ):
        raise ValueError("Evaluation config and checkpoint corpus or model identities differ")
    scores = {split: task.evaluate_tensors(model, tensors_for_split(corpus, tokenizer, config.context_length, split),
                                          device, config.training.micro_batch_size) for split in SPLITS}
    prompt = "The old bridge"
    generation = generate(model, tokenizer, prompt, max_new_tokens=12)
    if generation != generate(model, tokenizer, prompt, max_new_tokens=12):
        raise AssertionError("Greedy completion was not reproducible")
    # Escape control characters in the display copy while retaining the raw token IDs for replay.
    generation["completion"] = re.sub(r"[\x00-\x1f\x7f]", " ", generation["completion"])
    result = {"schema_version": 1, "diagnostic": "bounded_decoder_readiness_v1", "corpus": evidence,
              "checkpoint_manifest_sha256": compute_sha256(args.checkpoint / "manifest.json"),
              "checkpoint_step": checkpoint["step"], "tokenizer_fingerprint": tokenizer.identity.fingerprint,
              "split_metrics": scores, "test_minus_train_loss": scores["test"]["loss"] - scores["train"]["loss"],
              "choice_probes": probe_choices(model, tokenizer, device, config.context_length),
              "greedy_completion": generation, "greedy_repeat_equal": True}
    atomic_write_json(args.output, result)


if __name__ == "__main__":
    main()
