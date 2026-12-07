"""One bounded local comparison using sequential independent decoder workers.

The parent and workers use a trusted local directory for chunk exchange. This
experiment does not write to the Phase 03.1 authority or commit training rounds.
"""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from indian_ai_lab.distributed.tensor_contract import (
    TensorJob,
    TensorReceipt,
    aggregate_gradients,
    write_gradient_chunks,
)
from indian_ai_lab.storage.manifest import compute_sha256
from indian_ai_lab.training.generation import load_decoder
from indian_ai_lab.training.language_model import (
    IGNORE,
    OBJECTIVE,
    CausalLMTask,
    LMRunConfig,
    load_artifacts,
    tensors_for_split,
)
from indian_ai_lab.utils.validation import atomic_write_json, load_json_config


def assignments(config: LMRunConfig) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
    dataset, tokenizer = load_artifacts(config)
    x, y, _ = tensors_for_split(dataset, tokenizer, config.context_length, "train")
    lengths = y.ne(IGNORE).sum(dim=1)
    short, long = int(lengths.argmin()), int(lengths.argmax())
    if lengths[short] == lengths[long]:
        raise ValueError("The bridge needs distinct counts to verify token weighting")
    return [(x[i:i + 1], y[i:i + 1], int(lengths[i])) for i in (short, long)]


def worker(config_path: Path, checkpoint: Path, job_path: Path, output: Path) -> None:
    config = LMRunConfig.from_dict(load_json_config(config_path))
    job = TensorJob(**load_json_config(job_path))
    if job.slot not in (1, 2) or config.model.parameter_count > 60_000:
        raise ValueError("The local bridge requires two slots and a debug-sized decoder")
    if compute_sha256(checkpoint / "manifest.json") != job.checkpoint_manifest_sha256:
        raise ValueError("Checkpoint reference does not match the assigned job")
    _, tokenizer = load_artifacts(config)
    model, metadata, _ = load_decoder(checkpoint, tokenizer, "cpu", output.parent)
    task = CausalLMTask(tokenizer, config.context_length)
    identity = task.checkpoint_identity(config.model)
    if (
        metadata["state"]["model_config"] != identity
        or metadata["state"]["dataset_fingerprint"] != job.dataset_fingerprint
        or config.dataset_fingerprint != job.dataset_fingerprint
        or identity["model_fingerprint"] != job.model_fingerprint
        or config.tokenizer_fingerprint != job.tokenizer_fingerprint
        or job.objective != OBJECTIVE
        or job.round != metadata["step"] + 1
    ):
        raise ValueError("Incompatible worker checkpoint identity")
    x, y, count = assignments(config)[job.slot - 1]
    if count != job.valid_tokens:
        raise ValueError("Assigned valid-token count differs")
    # eval() makes the partition comparison independent of dropout RNG ordering.
    task.loss(model, x, y)[0].backward()
    receipt = write_gradient_chunks(output, job, {name: param.grad for name, param in model.named_parameters()})
    atomic_write_json(output / "receipt.json", {**asdict(receipt), "worker_pid": os.getpid()})


def compare(config_path: Path, checkpoint: Path, output: Path) -> dict[str, Any]:
    config = LMRunConfig.from_dict(load_json_config(config_path))
    if config.model.parameter_count > 60_000:
        raise ValueError("Use a debug preset for the local worker bridge")
    output.mkdir(parents=True, exist_ok=False)
    _, tokenizer = load_artifacts(config)
    model, metadata, _ = load_decoder(checkpoint, tokenizer, "cpu", output)
    task = CausalLMTask(tokenizer, config.context_length)
    identity = task.checkpoint_identity(config.model)
    cases = assignments(config)
    updates = []
    worker_pids = []
    for slot, (_, _, count) in enumerate(cases, start=1):
        job = TensorJob(
            "local_decoder_comparison", 1, metadata["step"] + 1, slot, 1, OBJECTIVE,
            identity["model_fingerprint"], config.tokenizer_fingerprint, config.dataset_fingerprint,
            compute_sha256(checkpoint / "manifest.json"), count,
        )
        job_path, worker_output = output / f"job_{slot}.json", output / f"worker_{slot}"
        atomic_write_json(job_path, asdict(job))
        subprocess.run(
            [sys.executable, "-m", __name__, str(config_path), str(checkpoint), str(job_path), str(worker_output)],
            check=True, timeout=45,
        )
        receipt = load_json_config(worker_output / "receipt.json")
        worker_pids.append(receipt.pop("worker_pid"))
        receipt["job"] = TensorJob(**receipt["job"])
        updates.append((worker_output, TensorReceipt(**receipt), job))
    if len(set(worker_pids)) != 2 or os.getpid() in worker_pids:
        raise ValueError("Expected two independent worker interpreters")
    parameters = dict(model.named_parameters())
    aggregated = aggregate_gradients(updates, parameters)
    x = torch.cat([case[0] for case in cases])
    y = torch.cat([case[1] for case in cases])
    count = sum(case[2] for case in cases)
    (task.loss(model, x, y)[0] / count).backward()
    for name, param in parameters.items():
        torch.testing.assert_close(aggregated[name], param.grad, rtol=1e-4, atol=2e-6)
    return {
        "execution": "sequential independent CPU workers with local file chunks",
        "independent_worker_count": len(worker_pids),
        "valid_tokens": [case[2] for case in cases],
        "tensor_count": len(parameters),
        "payload_bytes": [receipt.size_bytes for _, receipt, _ in updates],
        "max_abs_gradient_delta": max((aggregated[name] - p.grad).abs().max().item() for name, p in parameters.items()),
        "reference_atol": 2e-6,
        "reference_rtol": 1e-4,
    }


if __name__ == "__main__":
    worker(*(Path(arg) for arg in sys.argv[1:]))
