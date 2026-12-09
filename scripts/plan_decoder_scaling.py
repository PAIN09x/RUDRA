"""Report versioned scratch decoder research presets and FP32 tensor estimates."""

from __future__ import annotations

import argparse
from pathlib import Path

from indian_ai_lab.training.decoder import DecoderConfig, decoder_parameter_count
from indian_ai_lab.training.language_model import PRESETS
from indian_ai_lab.utils.validation import atomic_write_json

RESEARCH_PRESETS = {
    "approx_1m": dict(vocab_size=1024, model_dim=128, layers=4, heads=4, ff_dim=384),
    "approx_3m": dict(vocab_size=1024, model_dim=192, layers=6, heads=6, ff_dim=512),
    "approx_10m": dict(vocab_size=4096, model_dim=320, layers=8, heads=8, ff_dim=704),
}


def plan(micro_batch: int, tokens: int) -> dict:
    if not 1 <= micro_batch <= 8 or not 2 <= tokens <= 512:
        raise ValueError("Planning requires a micro-batch of 1–8 and 2–512 positions")
    debug = DecoderConfig(vocab_size=384, max_sequence_length=32, **PRESETS["debug"])
    initial = DecoderConfig(vocab_size=512, max_sequence_length=128, **PRESETS["initial"])
    presets = {"debug": debug.to_dict(), "initial": initial.to_dict(), **RESEARCH_PRESETS}
    rows = {}
    for name, shape in presets.items():
        vocab, width, layers, heads, ff_dim = (
            shape[key] for key in ("vocab_size", "model_dim", "layers", "heads", "ff_dim")
        )
        length = min(tokens, shape.get("max_sequence_length", 512))
        count = decoder_parameter_count(vocab, width, layers, ff_dim, tie_weights=True)
        vector = micro_batch * length
        weights_bytes = count * 4
        rows[name] = {
            "architecture": shape,
            "status": "planning_only" if name in RESEARCH_PRESETS else "existing_experimental_architecture",
            "position_count": length,
            "parameter_count": count,
            "parameters_bytes": weights_bytes,
            "gradients_bytes": weights_bytes,
            "adamw_moment_bytes": 2 * weights_bytes,
            "model_and_moment_checkpoint_tensor_bytes": 3 * weights_bytes,
            "weight_and_gradient_wire_tensor_bytes_per_worker_round": 2 * weights_bytes,
            "selected_forward_tensor_bytes": {
                "qkv_all_layers": 4 * vector * width * 3 * layers,
                "attention_probabilities_all_layers": 4 * micro_batch * heads * length**2 * layers,
                "swiglu_two_branches_all_layers": 4 * vector * ff_dim * 2 * layers,
                "logits": 4 * vector * vocab,
            },
        }
    return {"schema_version": 1, "precision": "float32", "tie_weights": True, "micro_batch": micro_batch,
            "estimates_exclude": ["framework and allocator overhead", "other saved activations and workspaces",
                                  "checkpoint metadata and RNG", "transport framing and retry traffic"], "presets": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    atomic_write_json(args.output, plan(args.micro_batch, args.tokens))


if __name__ == "__main__":
    main()
