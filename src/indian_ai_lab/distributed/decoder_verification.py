"""Run the local decoder reference comparison and planned coordinator transfers."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from indian_ai_lab.distributed.artifacts import decode, read
from indian_ai_lab.distributed.authority import HOSTS, WORKERS, Authority, Conflict
from indian_ai_lab.distributed.decoder_run import CPU, DecoderRun, gradient_path
from indian_ai_lab.distributed.process import ResourcePause, request
from indian_ai_lab.distributed.runner import ProcessGroup, _endpoint_epoch, _transfer, credentials
from indian_ai_lab.distributed.training import SCHEMA
from indian_ai_lab.hardware.memory_budget import check_resource_budget
from indian_ai_lab.hardware.resource_monitor import sample_resource_usage
from indian_ai_lab.training.language_model import LMRunConfig
from indian_ai_lab.utils.validation import atomic_write_json, load_json_config


def local_run(root: Path, config: DecoderRun, *, migrate: bool, visible: bool = True) -> dict:
    if migrate and config.rounds < 3:
        raise ValueError("The migration experiment requires at least three rounds")
    start = time.perf_counter()
    transfers = []
    stale_jobs_rejected = 0
    with ProcessGroup(root, config, visible=visible) as group:
        host = group.launch("host", HOSTS[0], "--halt-at", str(1 if migrate else config.rounds))
        group.wait(lambda _: _endpoint_epoch(root) == 1, timeout=40)
        for step in range(1, config.rounds + 1):
            for slot, worker in enumerate(WORKERS):
                check_resource_budget(sample_resource_usage(CPU, root), config.lm.resources, "cpu")
                child = group.launch("worker", worker, "--one-job", *(("--replay",) if slot == 0 else ()))
                group.wait(lambda _, child=child: child.poll() is not None, timeout=40)
                if child.returncode == 3:
                    raise ResourcePause("Decoder worker hit its resource budget")
                if child.returncode:
                    raise RuntimeError("Decoder worker failed")
            group.wait(lambda state, step=step: state["round"] == step, timeout=40)
            if migrate and step in (1, 2):
                old = group.status(full=True)
                update = old["rounds"][-1]["updates"][0]
                transfers.append(_transfer(group, HOSTS[step % 2], 2 if step == 1 else config.rounds, "planned",
                                           stop_source=host))
                host = group.children[-2]
                endpoint = decode(read(root / "endpoint.json"))
                port = endpoint["port"]
                node = WORKERS[0]
                token = group.keys[node]
                request(port, node, token, "register",
                        {"pid": os.getpid(), "device": "cpu", "task": config.task, "schema_version": SCHEMA})
                try:
                    request(port, node, token, "tensor_submit", {
                        **update["result"], "round": step, "epoch": old["epoch"], "version": step - 1,
                        "slot": update["slot"], "attempt": update["attempt"], "identity": config.identity,
                        "checkpoint_sha256": old["checkpoint_sha256"],
                    })
                except Conflict:
                    stale_jobs_rejected += 1
                else:
                    raise AssertionError("Current coordinator accepted a prior-epoch tensor update")
                request(port, node, token, "disconnect", {})
        result = group.status(full=True)
        result["resources"] = group.measurements()
    result.update(transfers=transfers, duration_seconds=time.perf_counter() - start,
                  worker_mode="sequential independent CPU processes", stale_jobs_rejected=stale_jobs_rejected)
    return result


def _tensor_delta(first: dict, second: dict, *, atol: float, rtol: float, require_close: bool = True) -> dict:
    if first.keys() != second.keys():
        raise ValueError("Tensor identities differ")
    if any(value.shape != second[name].shape or value.dtype != second[name].dtype for name, value in first.items()):
        raise ValueError("Compared tensors differ in shape or dtype")
    close = all(torch.allclose(value, second[name], atol=atol, rtol=rtol) for name, value in first.items())
    if require_close and not close:
        for name, actual in first.items():
            torch.testing.assert_close(actual, second[name], atol=atol, rtol=rtol,
                                       msg=lambda detail, name=name: f"{name}: {detail}")
    return {"max_abs_delta": max(((value - second[name]).abs().max().item() for name, value in first.items()), default=0.),
            "close": close, "atol": atol, "rtol": rtol}


def compare_reference(root: Path, config: DecoderRun, shared: dict) -> dict:
    reference = config.runtime(root)
    training = reference.data("train")
    gradients = []
    tokens = 0
    for row in shared["rounds"]:
        step = row["round"]
        first, second = (config.batch(training, step, slot) for slot in range(2))
        count = sum(config.count(step, slot) for slot in range(2))
        if row["count"] != count or [update["result"]["count"] for update in row["updates"]] != [
            config.count(step, 0), config.count(step, 1)
        ]:
            raise ValueError("Committed target coverage differs from the pooled assignments")
        reference.model.zero_grad(set_to_none=True)
        features = torch.cat([first[0], second[0]])
        targets = torch.cat([first[1], second[1]])
        loss = reference.task.loss(reference.model, features, targets)[0] / count
        torch.testing.assert_close(loss.detach(), torch.tensor(row["loss"]), atol=3e-5, rtol=1e-5)
        loss.backward()
        expected = {name: parameter.grad for name, parameter in reference.parameters.items()}
        actual = load_file(gradient_path(root, row["gradient"]["artifact"]["sha256"]))
        gradients.append(_tensor_delta(actual, expected, atol=3e-5, rtol=1e-3))
        reference.apply(expected)
        tokens += count
    # Compare the next update from the final shared and pooled states as well.
    checkpoint = Path(shared["generation_dir"])
    saved = reference.publish(root / "reference", HOSTS[0], 1, config.rounds, tokens)
    from indian_ai_lab.distributed.decoder_run import checkpoint as verified_checkpoint

    reference_path, expected = verified_checkpoint(root / "reference", HOSTS[0], config, config.rounds, *saved)
    differences = {}
    for kind in ("model", "optimizer"):
        filename = f"{kind}.safetensors"
        differences[kind] = _tensor_delta(load_file(checkpoint / filename), load_file(reference_path / filename),
                                          atol=2e-5, rtol=1e-3, require_close=False)
    if shared["state"]["scheduler"] != expected["state"]["scheduler"] or shared["state"]["samples_processed"] != tokens:
        raise ValueError("Reference and shared scheduler or target counts differ")
    restored = config.runtime(root)
    restored.restore(checkpoint)
    step = config.rounds + 1
    first, second = (config.batch(training, step, slot) for slot in range(2))
    features = torch.cat([first[0], second[0]])
    targets = torch.cat([first[1], second[1]])
    count = sum(config.count(step, slot) for slot in range(2))
    for runtime in (reference, restored):
        runtime.model.zero_grad(set_to_none=True)
        (runtime.task.loss(runtime.model, features, targets)[0] / count).backward()
        runtime.apply({name: tensor.grad for name, tensor in runtime.parameters.items()})
    return {
        "gradient_comparison_per_round": gradients,
        "final_comparison": differences,
        "next_model_comparison": _tensor_delta(restored.model.state_dict(), reference.model.state_dict(),
                                               atol=2e-5, rtol=1e-3, require_close=False),
        "valid_targets": tokens,
        "scheduler": shared["state"]["scheduler"],
        "validation": shared["rounds"][-1]["gradient"]["validation"],
    }


def verify(output: Path, config: DecoderRun, *, migration: bool, visible: bool = True,
           baseline: Path | None = None) -> dict:
    if baseline is None:
        baseline = output / "uninterrupted"
        uninterrupted = local_run(baseline, config, migrate=False, visible=visible)
    else:
        authority = Authority(baseline)
        uninterrupted = authority.status(credentials(baseline)["admin"], full=True)
        if authority.config() != config or uninterrupted["round"] != config.rounds:
            raise ValueError("Baseline must have the same settings and all committed rounds")
    comparison = None
    if migration:
        migrated = local_run(output / "migrated", config, migrate=True, visible=visible)
        first, second = Path(uninterrupted["generation_dir"]), Path(migrated["generation_dir"])
        deltas = {kind: _tensor_delta(load_file(first / f"{kind}.safetensors"),
                                      load_file(second / f"{kind}.safetensors"), atol=0., rtol=0.)
                  for kind in ("model", "optimizer")}
        state_fields = ("scheduler", "optimizer", "batch_cursor", "rng_states", "samples_processed")
        for field in state_fields:
            if uninterrupted["state"][field] != migrated["state"][field]:
                raise ValueError(f"Migration changed {field}")
        identities = (*config.identity, "membership_version", "model_version", "round")
        if any(uninterrupted[field] != migrated[field] for field in identities):
            raise ValueError("Migration changed model identity, membership or progress")
        for original, continued in zip(uninterrupted["rounds"], migrated["rounds"], strict=True):
            if any(original[field] != continued[field] for field in ("round", "count", "loss", "gradient")):
                raise ValueError("Migration changed the computed round history")
            for first_update, second_update in zip(original["updates"], continued["updates"], strict=True):
                first_result, second_result = first_update["result"], second_update["result"]
                if (first_update["slot"], first_update["node"]) != (second_update["slot"], second_update["node"]) or any(
                    first_result[field] != second_result[field] for field in ("count", "loss_sum", "artifact")
                ):
                    raise ValueError("Migration changed the accepted worker contributions")
        steps = {int(value.item()) for name, value in load_file(second / "optimizer.safetensors").items()
                 if name.endswith(".step")}
        if steps != {config.rounds} or migrated["state"]["scheduler"]["state_dict"]["last_epoch"] != config.rounds:
            raise ValueError("Expected one optimizer and scheduler step per committed round")
        comparison = {"full_state_bitwise_equal": True, "max_abs_delta": deltas,
                      "compared_state_fields": state_fields, "transfers": migrated["transfers"],
                      "verified_identity_fields": identities, "verified_round_history": True,
                      "verified_worker_contributions": True, "adamw_steps": sorted(steps),
                      "final_epoch": migrated["epoch"], "generation_bytes": migrated["generation_bytes"],
                      "resources": migrated["resources"], "duration_seconds": migrated["duration_seconds"],
                      "stale_jobs_rejected": migrated["stale_jobs_rejected"],
                      "duplicate_acknowledgments": sum(event["kind"] == "duplicate_acknowledged"
                                                       for event in migrated["events"])}
    reference = compare_reference(baseline, config, uninterrupted)
    summary = {
        "parameters": config.lm.model.parameter_count, "rounds": config.rounds,
        "per_slot_valid_counts": [[update["result"]["count"] for update in row["updates"]]
                                  for row in uninterrupted["rounds"]],
        "reference": reference, "migration": comparison, "generation_bytes": uninterrupted["generation_bytes"],
        "resources": uninterrupted.get("resources"), "duration_seconds": uninterrupted.get("duration_seconds"),
        "traffic_payload_bytes": sum(uninterrupted["traffic"].values()), "mode": "sequential independent CPU processes",
    }
    atomic_write_json(output / "experiment.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--migration", action="store_true")
    parser.add_argument("--baseline", type=Path, help="Reuse an already completed, verified baseline cluster")
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = LMRunConfig.from_dict(load_json_config(args.config))
    check_resource_budget(sample_resource_usage(CPU, args.output.parent), config.resources, "cpu")
    print(json.dumps(verify(args.output.resolve(), DecoderRun.build("local_decoder", "decoder_verification", config),
                            migration=args.migration, baseline=args.baseline), indent=2))


if __name__ == "__main__":
    main()
