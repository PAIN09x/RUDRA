"""Compare local CUDA window gradients with an already verified canonical CPU ledger."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
from investigate_decoder_rounds import tensor_errors
from safetensors.torch import load_file
from verify_canonical_decoder import CUDA_GRADIENT_ATOL, CUDA_GRADIENT_RTOL

from indian_ai_lab.distributed.authority import HOSTS, Authority
from indian_ai_lab.distributed.decoder_run import checkpoint, gradient_path, gradient_sums
from indian_ai_lab.distributed.process import (
    DECODER_CEILING,
    DECODER_FLOOR,
    DECODER_PREFLIGHT,
    check_memory,
)
from indian_ai_lab.distributed.runner import credentials
from indian_ai_lab.hardware.memory_budget import check_resource_budget
from indian_ai_lab.hardware.resource_monitor import sample_resource_usage
from indian_ai_lab.training.language_model import tensors_for_split
from indian_ai_lab.utils.validation import atomic_write_json


def replay(root: Path) -> dict:
    check_memory(DECODER_PREFLIGHT, DECODER_CEILING)
    if not torch.cuda.is_available():
        raise RuntimeError("The installed runtime has no compatible CUDA device")
    authority = Authority(root)
    config = authority.config()
    if not getattr(config, "is_canonical", False):
        raise ValueError("CUDA replay requires a canonical decoder ledger")
    ledger = authority.status(credentials(root)["admin"], full=True)
    if ledger["round"] != config.rounds or any(worker["device"] != "cpu" for worker in ledger["workers"]):
        raise ValueError("CUDA replay requires a complete canonical CPU ledger")
    device = torch.device("cuda")
    check_resource_budget(sample_resource_usage(device, root), config.lm.resources, device.type)
    task, model, dataset = config.load_compute(root)
    data = tensors_for_split(dataset, task.tokenizer, config.lm.context_length, "train")
    model.to(device)
    rounds = []
    for row in ledger["rounds"]:
        step = row["round"]
        if step > 1:
            previous = ledger["rounds"][step - 2]
            generation, _ = checkpoint(root, HOSTS[0], config, step - 1, previous["checksum"], previous["bytes"])
            model.load_state_dict(load_file(generation / "model.safetensors"))
        windows = []
        for job in row["updates"]:
            check_memory(DECODER_FLOOR, DECODER_CEILING)
            measured = sample_resource_usage(device, root)
            check_resource_budget(measured, config.lm.resources, "cuda")
            x, y = config.batch(data, step, job["slot"])
            inputs, targets = x.to(device), y.to(device)
            started = time.perf_counter()
            gradients, loss, count = gradient_sums(model, inputs, targets, task.tokenizer.pad_id)
            milliseconds = (time.perf_counter() - started) * 1000
            record = job["result"]
            if count != record["count"] or record["window"] != config.ranges(step)[job["slot"]][0]:
                raise AssertionError("CUDA and CPU window coverage differs")
            expected = load_file(gradient_path(root, record["artifact"]["sha256"]))
            for name, gradient in gradients.items():
                torch.testing.assert_close(gradient, expected[name], atol=count * CUDA_GRADIENT_ATOL,
                                           rtol=CUDA_GRADIENT_RTOL)
            # Compare means so the fixed candidate tolerance has the same units across window lengths.
            comparison = tensor_errors({name: value / count for name, value in gradients.items()},
                                       {name: value / count for name, value in expected.items()})
            windows.append({"window": record["window"], "valid_tokens": count, "compute_ms": milliseconds,
                            "mean_gradient_errors": comparison, "loss_sum_abs_error": abs(loss - record["loss_sum"])})
        rounds.append({"round": step, "windows": windows})
    return {"mode": "single-process CUDA replay from same-weight CPU ledger", "seed": config.lm.training.seed,
            "device": torch.cuda.get_device_name(device), "rounds": rounds, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "window_mean_gradient_tolerance": {"atol": CUDA_GRADIENT_ATOL, "rtol": CUDA_GRADIENT_RTOL}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    atomic_write_json(args.output, replay(args.run))
