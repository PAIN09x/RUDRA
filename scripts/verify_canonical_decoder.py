"""Run the local canonical decoder over real loopback with one independent worker process."""

from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path
from threading import Thread

import torch
from investigate_decoder_rounds import apply, gradients, snapshot, tensor_errors
from safetensors.torch import load_file

from indian_ai_lab.distributed.authority import HOSTS, WORKERS
from indian_ai_lab.distributed.binary_transport import Limits
from indian_ai_lab.distributed.decoder_run import (
    CANONICAL_EXECUTION,
    CPU,
    DecoderRun,
    checkpoint,
    gradient_path,
)
from indian_ai_lab.distributed.process import (
    DECODER_CEILING,
    DECODER_FLOOR,
    LoopbackServer,
    check_memory,
)
from indian_ai_lab.distributed.runner import ProcessGroup
from indian_ai_lab.storage.state_serialization import capture_rng_state, extract_optimizer_state
from indian_ai_lab.training.language_model import LMRunConfig
from indian_ai_lab.utils.validation import atomic_write_json, load_json_config

CUDA_GRADIENT_ATOL = 3e-6
CUDA_GRADIENT_RTOL = 1e-3


def train(root: Path, config: DecoderRun, worker_device: str, *, cache_weights: bool = False) -> dict:
    started = time.perf_counter()
    with ProcessGroup(root, config, visible=False) as group, LoopbackServer(group.authority, limits=Limits()) as server:
        token = group.keys[HOSTS[0]]
        server.fence = group.authority.activate(HOSTS[0], token, server.server_address[1])
        listener = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        listener.start()
        try:
            cache = ("--cache-weights",) if cache_weights else ()
            child = group.launch("worker", WORKERS[0], "--device", worker_device, "--replay", *cache)
            restart_rounds = []
            for step in range(1, config.rounds + 1):
                group.wait(lambda state, step=step: state["round"] == step - 1 and (
                    state["current_work"]["completed"] == len(config.ranges(step)) or child.poll() is not None
                ), timeout=90)
                check_memory(DECODER_FLOOR, DECODER_CEILING)
                if child.poll() not in (None, 0):
                    raise RuntimeError(f"Canonical {worker_device} worker exited with status {child.returncode}")
                if step == 2:
                    # Reopen the same local authority while the accepted round is still pending.
                    server.fence = group.authority.activate(HOSTS[0], token, server.server_address[1])
                    restart_rounds.append(step)
                if not group.authority.advance(server.fence, halt_at=config.rounds):
                    raise RuntimeError("Canonical round did not have complete authoritative coverage")
            if child.wait(timeout=10) != 0:
                raise RuntimeError("Canonical worker did not finish cleanly")
            state = group.status(full=True)
            state["process_measurements"] = group.measurements()
        finally:
            server.shutdown()
            listener.join()
    state["elapsed_seconds"] = time.perf_counter() - started
    state["resumed_accepted_rounds"] = restart_rounds
    state["weight_cache"] = cache_weights
    return state


def audit(root: Path, config: DecoderRun, state: dict, worker_device: str) -> dict:
    reference = config.runtime(root)
    high_precision = config.runtime(root)
    high_precision.model.double()
    work = config.runtime(root)
    initial_weights = snapshot(work)
    training, validation = work.data("train"), work.data("validation")
    previous = initial_weights
    rounds = []
    cumulative_targets = 0
    for row in state["rounds"]:
        step = row["round"]
        windows = config.ranges(step)
        batches = [(*config.batch(training, step, slot), config.count(step, slot)) for slot in range(len(windows))]
        records = [job["result"] for job in row["updates"]]
        counts = [batch[2] for batch in batches]
        count = sum(counts)
        cumulative_targets += count
        if [record["window"] for record in records] != [start for start, _ in windows] or (
            [record["count"] for record in records] != counts or row["count"] != count
        ):
            raise AssertionError("Committed canonical coverage differs from the reference schedule")
        with torch.no_grad():
            for name, parameter in work.parameters.items():
                parameter.copy_(previous[name])
        same_weights, same_loss = gradients(work, batches, pooled=False)
        actual = load_file(gradient_path(root, row["gradient"]["artifact"]["sha256"]))
        tolerances = (0., 0.) if worker_device == "cpu" else (CUDA_GRADIENT_ATOL, CUDA_GRADIENT_RTOL)
        for name, expected in same_weights.items():
            torch.testing.assert_close(actual[name], expected, atol=tolerances[0], rtol=tolerances[1])

        exact_state = worker_device == "cpu"
        expected, cpu_loss = gradients(reference, batches, pooled=False)
        ideal, fp64_loss = gradients(high_precision, batches, pooled=True)
        cpu_result = apply(reference, {name: tensor.clone() for name, tensor in expected.items()},
                           snapshot(reference), validation)
        fp64_result = apply(high_precision, {name: tensor.clone() for name, tensor in ideal.items()},
                            snapshot(high_precision), validation)
        generation, metadata = checkpoint(root, row["host"], config, step, row["checksum"], row["bytes"])
        if metadata["state"]["rng_states"] != capture_rng_state(CPU):
            raise AssertionError("Persistent RNG state differs from the dropout-free reference")
        work.restore(generation)
        persisted = snapshot(work)
        results = {"weights": persisted, "update": {name: value - previous[name] for name, value in persisted.items()}}
        for kind in ("exp_avg", "exp_avg_sq"):
            results[kind] = {name: work.optimizer.state[param][kind] for name, param in work.parameters.items()}
        if exact_state:
            for kind, tensors in results.items():
                for name, value in tensors.items():
                    torch.testing.assert_close(value, cpu_result[kind][name], rtol=0, atol=0)
            if abs(row["loss"] - cpu_loss) > 1e-12:
                raise AssertionError("CPU canonical loss differs from the independent reference")
            _, optimizer_metadata = extract_optimizer_state(reference.model, reference.optimizer)
            if metadata["state"]["optimizer"] != optimizer_metadata:
                raise AssertionError("Persistent AdamW configuration differs from the CPU reference")
        if (metadata["state"]["batch_cursor"], metadata["state"]["samples_processed"]) != (
            {"next_window": config.ranges(step + 1)[0][0]}, cumulative_targets,
        ) or work.scheduler.state_dict() != reference.scheduler.state_dict():
            raise AssertionError("Persistent scheduler or canonical cursor diverged")
        rounds.append({
            "round": step, "windows": [start for start, _ in windows], "valid_counts": counts,
            "worker_gradient_bytes": sum(record["artifact"]["size_bytes"] for record in records),
            "gradient_compute_ms": sum(record["end_ns"] - record["start_ns"] for record in records) / 1e6,
            "same_weight_cpu_gradient": tensor_errors(actual, same_weights),
            "cpu_versus_fp64_trajectory_gradient": tensor_errors(expected, ideal),
            "distributed_gradient_l2": sum(tensor.double().square().sum().item() for tensor in actual.values()) ** 0.5,
            "cpu_trajectory": {kind: tensor_errors(tensor, cpu_result[kind]) for kind, tensor in results.items()},
            "fp64_trajectory": {kind: tensor_errors(tensor, fp64_result[kind]) for kind, tensor in results.items()},
            "training_loss": {"distributed": row["loss"], "same_weight_cpu": same_loss,
                              "cpu": cpu_loss, "fp64": fp64_loss},
            "validation_loss": {"distributed": row["gradient"]["validation"]["loss"],
                                "cpu": cpu_result["validation_loss"], "fp64": fp64_result["validation_loss"]},
        })
        previous = persisted
    return {"execution": config.execution, "parameters": config.lm.model.parameter_count,
            "seed": config.lm.training.seed, "worker_device": worker_device, "rounds": rounds,
            "valid_targets": cumulative_targets, "resumed_accepted_rounds": state["resumed_accepted_rounds"],
            "elapsed_seconds": state["elapsed_seconds"], "application_bytes": sum(state["traffic"].values()),
            "weight_cache": state["weight_cache"],
            "cuda_same_weight_gradient_tolerance": {"atol": CUDA_GRADIENT_ATOL, "rtol": CUDA_GRADIENT_RTOL},
            "exact_same_backend_fp32": worker_device == "cpu", "original_gate": "FAIL",
            "process_measurements": state["process_measurements"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--rounds", type=int, choices=range(2, 7), default=3)
    parser.add_argument("--cache-weights", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    lm = LMRunConfig.from_dict(load_json_config(args.config))
    lm = replace(lm, training=replace(lm.training, seed=args.seed, max_steps=args.rounds))
    config = DecoderRun.build("canonical_local", "canonical_verification", lm, execution=CANONICAL_EXECUTION)
    run = args.output / "authority"
    findings = audit(run, config, train(run, config, args.device, cache_weights=args.cache_weights), args.device)
    atomic_write_json(args.output / "canonical.json", findings)


if __name__ == "__main__":
    main()
