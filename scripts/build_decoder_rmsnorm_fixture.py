"""Generate the PyTorch FP32 oracle for the debug RMSNorm WebGPU experiment."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from indian_ai_lab.utils.validation import atomic_write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generator = torch.Generator().manual_seed(101)
    x = torch.randn(32, 32, generator=generator)
    x[0].zero_()
    x[1].mul_(1e-4)
    x.requires_grad_()
    weights = torch.randn(32, generator=generator, requires_grad=True)
    dy = torch.randn(32, 32, generator=generator)
    y = torch.nn.functional.rms_norm(x, (32,), weights, eps=1e-5)
    dx, dw = torch.autograd.grad(y, (x, weights), grad_outputs=dy)
    tensors = {"x": x, "weights": weights, "dy": dy, "y": y, "dx": dx, "dw": dw}
    atomic_write_json(args.output, {name: tensor.detach().flatten().tolist() for name, tensor in tensors.items()})


if __name__ == "__main__":
    main()
