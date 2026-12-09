"""Audit a completed Connect Transformer ledger without updating its run."""

from __future__ import annotations

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import load_file

from indian_ai_lab.distributed.decoder_run import (
    CPU,
    DecoderRun,
    checkpoint,
    gradient_path,
    gradient_sums,
)
from indian_ai_lab.storage.manifest import compute_sha256
from indian_ai_lab.storage.state_serialization import (
    capture_rng_state,
    extract_optimizer_state,
    extract_scheduler_state,
)
from indian_ai_lab.utils.validation import atomic_write_json

GRAD_ATOL = 3e-5
STATE_ATOL = 2e-5
RTOL = 1e-3


def compare(actual: dict, expected: dict, *, atol: float) -> dict:
    if actual.keys() != expected.keys():
        raise ValueError("Unexpected model and optimizer tensor keys.")
    per_tensor = {}
    for name, tensor in expected.items():
        target = tensor.double()
        difference = (actual[name].double() - target).abs()
        norm = torch.linalg.vector_norm(target).item()
        per_tensor[name] = {
            "max_abs": difference.max().item(),
            "scale_ratio": (difference / (atol + RTOL * target.abs())).max().item(),
            "reference_l2": norm, "actual_l2": torch.linalg.vector_norm(actual[name].double()).item(),
            "relative_l2": torch.linalg.vector_norm(difference).item() / max(norm, 1e-30),
        }
    return {"max_abs": max((item["max_abs"] for item in per_tensor.values()), default=0),
            "scale_ratio": max((item["scale_ratio"] for item in per_tensor.values()), default=0),
            "tensors": per_tensor}


def artifact(root: Path, spec: dict) -> dict:
    path = gradient_path(root, spec["sha256"])
    if path.stat().st_size != spec["size_bytes"] or compute_sha256(path) != spec["sha256"]:
        raise ValueError("Recorded gradient failed integrity verification.")
    return load_file(path)


def normalized(parameters, updates, count):
    accumulated = {name: torch.zeros_like(tensor, dtype=torch.float64) for name, tensor in parameters.items()}
    for update in updates:
        for name, value in update.items():
            accumulated[name].add_(value)
    return {name: (tensor / count).float() for name, tensor in accumulated.items()}


def parameter_delta(after, before):
    return {name: tensor.detach() - before[name] for name, tensor in after.items()}


def partition_gradients(runtime, data, step):
    return [gradient_sums(runtime.model, *runtime.config.batch(data, step, slot), runtime.task.tokenizer.pad_id)
            for slot in range(2)]


def projection_fixture(runtime, data) -> dict:
    projection = runtime.model.blocks[0].qkv
    source = {}

    def capture(_module, inputs, outputs):
        source.update(x=inputs[0].detach(), y=outputs)
        outputs.retain_grad()

    hook = projection.register_forward_hook(capture)
    try:
        x, y = runtime.config.batch(data, 1, 0)
        runtime.task.loss(runtime.model, x, y)[0].backward()
    finally:
        hook.remove()
    x, y = source["x"].squeeze(0), source["y"].squeeze(0)
    dy = source["y"].grad.squeeze(0)
    values = {"x": x, "y": y, "dy": dy, "weights": projection.weight,
              "dx": dy @ projection.weight, "dw": projection.weight.grad}
    runtime.model.zero_grad(set_to_none=True)
    return {key: value.detach().flatten().tolist() for key, value in values.items()}


def snapshot(root: Path) -> tuple[dict, list, list]:
    db = root / "authority.sqlite3"
    with sqlite3.connect(db.as_uri() + "?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        conn.execute("BEGIN")
        state = dict(conn.execute("SELECT * FROM run").fetchone())
        rounds = [dict(row) for row in conn.execute("""SELECT r.*, t.committed FROM rounds r
            JOIN connect_round_times t USING(round) ORDER BY r.round""")]
        jobs = [dict(row) for row in conn.execute("""SELECT j.*, c.device, c.assigned, i.audience,
            d.upload, d.download FROM jobs j
            JOIN rounds r ON r.round=j.round AND r.epoch=j.epoch
            JOIN connect_jobs c USING(round,epoch,slot,attempt)
            JOIN connect_invitations i ON i.id=c.device
            JOIN connect_devices d ON d.id=c.device
            WHERE j.update_id IS NOT NULL ORDER BY j.round,j.slot""")]
    return state, rounds, jobs


def verify(root: Path, fixture_path: Path | None = None) -> dict:
    torch.set_num_threads(1)
    state, rounds, jobs = snapshot(root)
    config = DecoderRun.parse(json.loads(state["config"]))
    if config.rounds != state["committed"] or len(jobs) != 2 * len(rounds):
        raise ValueError("A completed Connect run with two ledger-attributed slots per round is required.")
    refs = root / "decoder_refs" / "host_a"
    candidates = [path for path in refs.glob("*.json") if json.loads(path.read_text())["step"] == 0]
    if len(candidates) != 1:
        raise ValueError("The initial generation reference must be unique.")
    first = candidates[0]
    initial, _ = checkpoint(root, "host_a", config, 0, first.stem, first.stat().st_size)
    replay, same_state, partition, pooled = (config.runtime(root) for _ in range(4))
    for runtime in (replay, partition, pooled):
        runtime.restore(initial)
    data = replay.data("train")
    if fixture_path is not None:
        atomic_write_json(fixture_path, projection_fixture(replay, data))
    validation = replay.data("validation")
    previous = initial
    reports = []
    totals = defaultdict(lambda: {"committed_updates": 0, "valid_tokens": 0, "compute_ms": 0., "transfer_ms": 0.})
    ids = {key: index for index, key in enumerate(dict.fromkeys(row["device"] for row in jobs), 1)}
    valid_tokens = 0
    for committed in rounds:
        step = committed["round"]
        same_state.restore(previous)
        starting_weights = {label: {name: tensor.detach().clone() for name, tensor in runtime.model.state_dict().items()}
                            for label, runtime in (("actual", same_state), ("partition", partition), ("pooled", pooled))}
        actual_updates = []
        partitions = partition_gradients(same_state, data, step)
        counts = []
        accepted = []
        for job, (expected, loss, count) in zip(jobs[(step - 1) * 2:step * 2], partitions, strict=True):
            value = json.loads(job["result"])
            if job["round"] != step or job["slot"] != len(counts) or value["count"] != count:
                raise ValueError("Ledger token counts and leased windows differ.")
            gradients = artifact(root, value["artifact"])
            actual_updates.append(gradients)
            counts.append(count)
            device = f"device_{ids[job['device']]}"
            metrics = value.get("connect", {})
            compute_ms = (value["end_ns"] - value["start_ns"]) / 1e6
            delta = compare(gradients, expected, atol=GRAD_ATOL)
            accepted.append({"device": device, "route": job["audience"], "slot": job["slot"],
                             "count": count, "loss_sum_delta": abs(value["loss_sum"] - loss), "gradient": delta,
                             "compute_ms": compute_ms, "gradient_bytes": value["artifact"]["size_bytes"], **metrics})
            total = totals[device]
            total["committed_updates"] += 1
            total["valid_tokens"] += count
            total["compute_ms"] += compute_ms
            total["transfer_ms"] += metrics.get("transfer_ms", 0)
            total.update(route=job["audience"], upload_bytes=job["upload"], download_bytes=job["download"])
        count = sum(counts)
        valid_tokens += count
        if count != committed["count"]:
            raise ValueError("The committed round count differs from the accepted valid-target counts.")
        recorded = json.loads(committed["gradient"])
        aggregate = artifact(root, recorded["artifact"])
        reconstructed = normalized(replay.parameters, actual_updates, count)
        if any(not torch.equal(aggregate[name], value) for name, value in reconstructed.items()):
            raise ValueError("Committed aggregate does not match the accepted gradient sums.")
        replay.apply(reconstructed)
        partition.apply(normalized(
            partition.parameters, [result[0] for result in partition_gradients(partition, data, step)], count,
        ))
        x, y = zip(*(config.batch(data, step, slot) for slot in range(2)), strict=True)
        pooled.optimizer.zero_grad(set_to_none=True)
        (pooled.task.loss(pooled.model, torch.cat(x), torch.cat(y))[0] / count).backward()
        pooled.apply({name: param.grad for name, param in pooled.parameters.items()})
        previous, verified = checkpoint(root, committed["host"], config, step, committed["checksum"], committed["bytes"])
        model = load_file(previous / "model.safetensors")
        effective_update = parameter_delta(model, starting_weights["actual"])
        moments = load_file(previous / "optimizer.safetensors")
        replay_moments, metadata = extract_optimizer_state(replay.model, replay.optimizer)
        partition_moments, _ = extract_optimizer_state(partition.model, partition.optimizer)
        pooled_moments, _ = extract_optimizer_state(pooled.model, pooled.optimizer)
        committed_state = verified["state"]
        exact = {
            "model": all(torch.equal(model[name], value) for name, value in replay.model.state_dict().items()),
            "moments": all(torch.equal(moments[name], value) for name, value in replay_moments.items()),
            "optimizer": metadata == committed_state["optimizer"],
            "scheduler": extract_scheduler_state(replay.scheduler) == committed_state["scheduler"],
            "rng": capture_rng_state(CPU) == committed_state["rng_states"],
            "tokens": committed_state["samples_processed"] == valid_tokens,
            "cursor": committed_state["batch_cursor"]["next_window"] == config.ranges(step + 1)[0][0],
        }
        if not all(exact.values()):
            raise ValueError(f"Checkpoint replay diverged at round {step}: {exact}")
        validation_delta = {
            name: abs(runtime.task.evaluate_tensors(runtime.model, validation, CPU, 2)["loss"] - recorded["validation"]["loss"])
            for name, runtime in (("partition_matched", partition), ("pooled", pooled))
        }
        reports.append({"round": step, "valid_tokens": count, "checkpoint": committed["checksum"], "workers": accepted,
                        "loss": committed["loss"], "validation_loss": recorded["validation"]["loss"],
                        "exact_accepted_replay": exact, "coordinator_ms": recorded["coordinator_ms"],
                        "aggregate_gradient": compare(aggregate, normalized(
                            replay.parameters, [item[0] for item in partitions], count,
                        ), atol=GRAD_ATOL),
                        "partition_matched": {"weights": compare(model, partition.model.state_dict(), atol=STATE_ATOL),
                                              "moments": compare(moments, partition_moments, atol=STATE_ATOL),
                                              "update": compare(effective_update, parameter_delta(
                                                  partition.model.state_dict(), starting_weights["partition"],
                                              ), atol=STATE_ATOL)},
                        "pooled": {"weights": compare(model, pooled.model.state_dict(), atol=STATE_ATOL),
                                   "moments": compare(moments, pooled_moments, atol=STATE_ATOL),
                                   "update": compare(effective_update, parameter_delta(
                                       pooled.model.state_dict(), starting_weights["pooled"],
                                   ), atol=STATE_ATOL)},
                        "validation_loss_delta": validation_delta})
    maxima = {
        key: max(row[key]["weights"]["scale_ratio"] for row in reports)
        for key in ("partition_matched", "pooled")
    }
    elapsed = rounds[-1]["committed"] - min(row["assigned"] for row in jobs)
    return {"schema": 1, "workload": config.task, "parameters": config.lm.model.parameter_count,
            "tolerances": {"grad_atol": GRAD_ATOL, "state_atol": STATE_ATOL, "rtol": RTOL},
            "checkpoint": state["checksum"], "valid_tokens": valid_tokens, "devices": dict(totals),
            "first_assignment_to_final_commit_seconds": elapsed, "valid_tokens_per_second": valid_tokens / elapsed,
            "max_state_criterion_ratios": maxima, "rounds": reports}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--qkv-fixture", type=Path, help="Write local-only QKV matrices for the optional WebGPU comparison")
    args = parser.parse_args()
    atomic_write_json(args.output, verify(args.run.resolve(), args.qkv_fixture))
