"""Generate the masked debug RoPE-attention WebGPU oracle with PyTorch autograd."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from indian_ai_lab.training.decoder import DecoderConfig, ScratchDecoder, apply_rope
from indian_ai_lab.training.language_model import PRESETS
from indian_ai_lab.utils.validation import atomic_write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generator = torch.Generator().manual_seed(101)
    model = ScratchDecoder(DecoderConfig(vocab_size=384, max_sequence_length=32, **PRESETS["debug"]))
    q, k, v = (torch.randn(2, 32, 16, generator=generator, requires_grad=True) for _ in range(3))
    dy = torch.randn(q.shape, generator=generator)
    mask = torch.arange(32) < 25
    mask[[0, 5, 18]] = False
    valid = (torch.ones(32, 32, dtype=torch.bool).tril() & mask[None, :]) | (torch.eye(32, dtype=torch.bool) & ~mask[:, None])
    rotated_q = apply_rope(q, model.rope_cos, model.rope_sin)
    rotated_k = apply_rope(k, model.rope_cos, model.rope_sin)
    scores = (rotated_q @ rotated_k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    result = scores.masked_fill(~valid, -torch.inf).softmax(dim=-1) @ v
    dq, dk, dv = torch.autograd.grad(result, (q, k, v), dy)
    fixture = {"qkv": torch.cat((q.flatten(), k.flatten(), v.flatten())),
               "position": torch.cat((model.rope_cos.flatten(), model.rope_sin.flatten(), mask.float())),
               "dy": dy, "y": result, "dq": dq, "dk": dk, "dv": dv}
    atomic_write_json(args.output, {name: value.detach().flatten().tolist() for name, value in fixture.items()})


if __name__ == "__main__":
    main()
