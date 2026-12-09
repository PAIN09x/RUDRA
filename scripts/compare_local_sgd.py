"""Measure periodic averaging on a bounded scratch decoder, outside the production coordinator."""

from __future__ import annotations

import argparse
import math
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch
from safetensors.torch import save

from indian_ai_lab.distributed.decoder_run import CPU, DecoderRun, gradient_sums, ordered_parameters
from indian_ai_lab.training.language_model import LMRunConfig, tensors_for_split
from indian_ai_lab.utils.validation import atomic_write_json, load_json_config

LEARNING_RATE = 0.02
CONTRACT = "research_periodic_weight_average_sgd_v1"


def experiment(config: DecoderRun, target: Path, interval: int) -> dict:
    started = time.perf_counter()
    task, global_model, dataset = config.load_compute(target)
    workers = [deepcopy(global_model), deepcopy(global_model)]
    training = tensors_for_split(dataset, task.tokenizer, config.lm.context_length, "train")
    validation = tensors_for_split(dataset, task.tokenizer, config.lm.context_length, "validation")
    syncs = []
    payload_bytes = 0
    cumulative_tokens = 0
    loss_sum = 0.0
    group_tokens = 0
    for step in range(1, config.rounds + 1):
        if (step - 1) % interval == 0:
            source = global_model.state_dict()
            payload_bytes += len(workers) * len(save(source))
            for worker in workers:
                worker.load_state_dict(source)
        count = sum(config.count(step, slot) for slot in range(len(workers)))
        for slot, worker in enumerate(workers):
            features, targets = config.batch(training, step, slot)
            gradient, loss, used = gradient_sums(worker, features, targets, task.tokenizer.pad_id)
            if used != config.count(step, slot):
                raise AssertionError("Experimental worker coverage differs from the registered stream")
            with torch.no_grad():
                # Arithmetic averaging yields a globally token-weighted SGD step when interval is 1.
                for name, parameter in ordered_parameters(worker).items():
                    parameter.sub_(gradient[name], alpha=LEARNING_RATE * len(workers) / count)
            loss_sum += loss
            group_tokens += used
        cumulative_tokens += count
        if step % interval == 0 or step == config.rounds:
            states = [worker.state_dict() for worker in workers]
            payload_bytes += sum(len(save(state)) for state in states)
            drift = math.sqrt(sum((states[0][name].double() - states[1][name].double()).square().sum().item()
                                  for name in states[0]))
            global_model.load_state_dict({name: torch.stack([state[name] for state in states]).mean(0)
                                          for name in states[0]})
            syncs.append({"completed_steps": step, "valid_tokens": cumulative_tokens, "worker_l2_distance": drift,
                          "group_train_loss_at_local_states": loss_sum / group_tokens,
                          "validation": task.evaluate_tensors(global_model, validation, CPU, 1)})
            loss_sum = 0.0
            group_tokens = 0
    return {"sync_interval": interval, "valid_tokens": cumulative_tokens, "synchronizations": syncs,
            "serialized_tensor_payload_bytes": payload_bytes, "elapsed_seconds": time.perf_counter() - started}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    lm = LMRunConfig.from_dict(load_json_config(args.config))
    if lm.model.parameter_count != 22_624 or lm.model.dropout != 0:
        parser.error("The research probe requires the dropout-free debug decoder")
    plan = replace(lm, training=replace(lm.training, max_steps=12))
    config = DecoderRun.build("research_local_sgd", "periodic_average", plan)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    arms = [experiment(config, args.output.parent, cadence) for cadence in (1, 2, 4)]
    if len({arm["valid_tokens"] for arm in arms}) != 1:
        raise AssertionError("Experimental arms evaluated different training budgets")
    atomic_write_json(args.output, {"schema_version": 1, "execution": CONTRACT, "learning_rate": LEARNING_RATE,
                                   "steps_per_worker": config.rounds, "logical_workers": 2, "arms": arms,
                                   "mode": "single-process simulation, SafeTensors model payload only"})
