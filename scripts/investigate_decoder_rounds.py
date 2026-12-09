"""Compare decoder execution orders and audit a completed persistent CPU run."""

from __future__ import annotations

import argparse
import math
from dataclasses import replace
from pathlib import Path

import torch
from safetensors.torch import load_file

from indian_ai_lab.distributed.authority import HOSTS, Authority
from indian_ai_lab.distributed.decoder_run import CPU, DecoderRun, checkpoint, gradient_path
from indian_ai_lab.distributed.runner import credentials
from indian_ai_lab.storage.state_serialization import extract_optimizer_state
from indian_ai_lab.training.language_model import IGNORE, LMRunConfig
from indian_ai_lab.utils.validation import atomic_write_json, load_json_config

CANONICAL_CONTRACT = "decoder_fp32_single_window_v1"


def single_window_batches(
    batches: list[tuple[torch.Tensor, torch.Tensor, int]],
) -> list[tuple[torch.Tensor, torch.Tensor, int]]:
    """Keep assignment order while fixing every backward pass to one document window."""
    windows = []
    for features, targets, count in batches:
        counts = targets.ne(IGNORE).sum(dim=1).tolist()
        if sum(counts) != count or any(tokens <= 0 for tokens in counts):
            raise ValueError("Window coverage does not match the assigned valid targets")
        windows.extend((features[i : i + 1], targets[i : i + 1], tokens) for i, tokens in enumerate(counts))
    return windows


def tensor_errors(actual, expected):
    if actual.keys() != expected.keys():
        raise ValueError("Tensor identities differ")
    result = {}
    for name, value in actual.items():
        reference = expected[name].to(torch.float64)
        delta = (value.to(torch.float64) - reference).abs()
        if not torch.isfinite(delta).all():
            raise ValueError(f"Nonfinite tensor comparison for {name}")
        result[name] = {
            "max_abs": delta.max().item(),
            "relative_l2": delta.norm().item() / max(reference.norm().item(), 1e-30),
            "max_tolerance_ratio": (delta / (2e-5 + 1e-3 * reference.abs())).max().item(),
        }
    return result


def snapshot(runtime):
    return {name: parameter.detach().clone() for name, parameter in runtime.parameters.items()}


def gradients(runtime, batches, *, pooled, normalize_before=True, accumulator=torch.float64):
    count = sum(batch[2] for batch in batches)
    if pooled:
        features, targets = (torch.cat([batch[index] for batch in batches]) for index in (0, 1))
        runtime.model.zero_grad(set_to_none=True)
        loss = runtime.task.loss(runtime.model, features, targets)[0]
        if normalize_before:
            (loss / count).backward()
            result = {name: parameter.grad for name, parameter in runtime.parameters.items()}
        else:
            loss.backward()
            result = {name: (p.grad.double() / count).to(p.dtype) for name, p in runtime.parameters.items()}
        return result, (loss / count).item()
    sums = {name: torch.zeros_like(parameter, dtype=accumulator) for name, parameter in runtime.parameters.items()}
    losses = []
    for features, targets, _ in batches:
        runtime.model.zero_grad(set_to_none=True)
        loss = runtime.task.loss(runtime.model, features, targets)[0]
        loss.backward()
        losses.append(loss.item())
        for name, parameter in runtime.parameters.items():
            sums[name].add_(parameter.grad)
    values = {name: (value / count).to(runtime.parameters[name].dtype) for name, value in sums.items()}
    return values, math.fsum(losses) / count


def apply(runtime, grad, before, validation):
    norm = math.sqrt(sum(value.double().square().sum().item() for value in grad.values()))
    lr = runtime.optimizer.param_groups[0]["lr"]
    runtime.apply(grad)
    parameters = runtime.parameters
    after = snapshot(runtime)
    return {
        "weights": after,
        "update": {name: value - before[name] for name, value in after.items()},
        "exp_avg": {name: runtime.optimizer.state[p]["exp_avg"] for name, p in parameters.items()},
        "exp_avg_sq": {name: runtime.optimizer.state[p]["exp_avg_sq"] for name, p in parameters.items()},
        "step_counters": sorted({int(runtime.optimizer.state[p]["step"].item()) for p in parameters.values()}),
        "norm_before": norm,
        "norm_after": math.sqrt(sum(p.grad.double().square().sum().item() for p in parameters.values())),
        "learning_rate": lr,
        "scheduler": runtime.scheduler.state_dict(),
        "validation_loss": runtime.task.evaluate_tensors(runtime.model, validation, CPU, 2)["loss"],
    }


def run(config, target, persistent=None, *, canonical=False):
    pooled = config.runtime(target)
    partitioned = config.runtime(target)
    fp64_pooled, fp64_partitioned = config.runtime(target), config.runtime(target)
    canonical_runtime = config.runtime(target) if canonical else None
    for runtime in (fp64_pooled, fp64_partitioned):
        runtime.model.double()
    initial = tensor_errors(snapshot(pooled), snapshot(partitioned))
    train, validation = pooled.data("train"), pooled.data("validation")
    rows = []
    for step in range(1, config.rounds + 1):
        batches = [(*config.batch(train, step, slot), config.count(step, slot)) for slot in range(2)]
        before_pooled, before_partitioned = snapshot(pooled), snapshot(partitioned)
        same_weights, _ = gradients(partitioned, batches, pooled=True)
        scaled_after, _ = gradients(partitioned, batches, pooled=True, normalize_before=False)
        fp32_aggregated, _ = gradients(partitioned, batches, pooled=False, accumulator=torch.float32)
        partition_grads, partition_loss = gradients(partitioned, batches, pooled=False)
        raw_partition_grads = {name: value.clone() for name, value in partition_grads.items()} if persistent else {}
        pooled_grads, pooled_loss = gradients(pooled, batches, pooled=True)
        row = {
            "round": step,
            "valid_counts": [batch[2] for batch in batches],
            "assigned_windows": config.ranges(step),
            "pre_update": tensor_errors(before_partitioned, before_pooled),
            "same_weights_gradient": tensor_errors(partition_grads, same_weights),
            "pooled_scaling_order": tensor_errors(scaled_after, same_weights),
            "same_weights_scaled_after": tensor_errors(partition_grads, scaled_after),
            "aggregation_precision": tensor_errors(fp32_aggregated, partition_grads),
            "independent_trajectories_gradient": tensor_errors(partition_grads, pooled_grads),
            "loss": {"pooled": pooled_loss, "partitioned": partition_loss},
        }
        results = {
            "pooled": apply(pooled, pooled_grads, before_pooled, validation),
            "partitioned": apply(partitioned, partition_grads, before_partitioned, validation),
        }
        for name, runtime in (("fp64_pooled", fp64_pooled), ("fp64_partitioned", fp64_partitioned)):
            before = snapshot(runtime)
            grad, _ = gradients(runtime, batches, pooled=name == "fp64_pooled")
            results[name] = apply(runtime, grad, before, validation)
        kinds = ("weights", "update", "exp_avg", "exp_avg_sq")
        if canonical_runtime is not None:
            windows = single_window_batches(batches)
            before = snapshot(canonical_runtime)
            pooled_at_canonical_weights, _ = gradients(canonical_runtime, batches, pooled=True)
            canonical_grad, canonical_loss = gradients(canonical_runtime, windows, pooled=False)
            row["canonical"] = {
                "valid_counts": [window[2] for window in windows],
                "next_window": config.ranges(step + 1)[0][0],
                "same_weights_gradient": tensor_errors(canonical_grad, pooled_at_canonical_weights),
            }
            row["loss"]["canonical"] = canonical_loss
            results["canonical"] = apply(canonical_runtime, canonical_grad, before, validation)
            for reference in ("pooled", "partitioned", "fp64_pooled"):
                row["canonical"][reference] = {
                    kind: tensor_errors(results["canonical"][kind], results[reference][kind]) for kind in kinds
                }
        row["fp32"] = {kind: tensor_errors(results["partitioned"][kind], results["pooled"][kind]) for kind in kinds}
        row["fp64"] = {kind: tensor_errors(results["fp64_partitioned"][kind], results["fp64_pooled"][kind])
                       for kind in kinds}
        row["observations"] = {name: {key: value for key, value in result.items() if key not in kinds}
                               for name, result in results.items()}
        if step == 1:
            name = max(row["fp32"]["weights"], key=lambda name: row["fp32"]["weights"][name]["max_abs"])
            index = int(results["partitioned"]["update"][name].sub(results["pooled"]["update"][name]).abs().argmax())
            g1, g2 = (grad[name].flatten()[index].item() for grad in (partition_grads, pooled_grads))
            lr = results["pooled"]["learning_rate"]
            row["first_step_epsilon"] = {
                "parameter": name, "flat_index": index, "clipped_gradients": [g1, g2],
                "measured_update_delta": abs(results["partitioned"]["update"][name].flatten()[index].item() -
                                             results["pooled"]["update"][name].flatten()[index].item()),
                "predicted_update_delta_by_epsilon": {str(eps): lr * abs(g1 / (abs(g1) + eps) - g2 / (abs(g2) + eps))
                                                      for eps in (1e-8, 1e-7, 1e-6)},
            }
        if persistent:
            root, ledger = persistent
            committed = ledger["rounds"][step - 1]
            if [update["result"]["count"] for update in committed["updates"]] != row["valid_counts"]:
                raise ValueError("Persistent worker coverage differs from the experiment")
            artifact = committed["gradient"]["artifact"]
            actual = load_file(gradient_path(root, artifact["sha256"]))
            generation, metadata = checkpoint(root, HOSTS[0], config, step, committed["checksum"], committed["bytes"])
            optimizer, optimizer_meta = extract_optimizer_state(partitioned.model, partitioned.optimizer)
            row["persistent"] = {
                "gradient": tensor_errors(actual, raw_partition_grads),
                "weights": tensor_errors(load_file(generation / "model.safetensors"), results["partitioned"]["weights"]),
                "optimizer": tensor_errors(load_file(generation / "optimizer.safetensors"), optimizer),
                "optimizer_metadata_equal": metadata["state"]["optimizer"] == optimizer_meta,
                "scheduler": metadata["state"]["scheduler"],
                "validation": committed["gradient"]["validation"],
                "cursor": metadata["state"]["batch_cursor"],
            }
        rows.append(row)
    return {"seed": config.lm.training.seed, "parameter_count": config.lm.model.parameter_count,
            "tied_embeddings": config.lm.model.tie_weights, "initial": initial, "rounds": rows,
            "adamw": {key: pooled.optimizer.defaults[key] for key in ("eps", "betas", "weight_decay")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--persistent", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--rounds", type=int)
    parser.add_argument("--canonical", action="store_true", help="Compare the fixed single-window FP32 research arm")
    args = parser.parse_args()
    if args.persistent and (args.seeds or args.rounds):
        parser.error("A persistent comparison uses the exact committed settings")
    torch.set_num_threads(1)
    lm = LMRunConfig.from_dict(load_json_config(args.config))
    if lm.model.dropout:
        parser.error("Use a checkpoint configuration with dropout disabled")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    persistent = None
    if args.persistent:
        authority = Authority(args.persistent)
        ledger = authority.status(credentials(args.persistent)["admin"], full=True)
        persistent = args.persistent, ledger
    runs = []
    for seed in args.seeds or [lm.training.seed]:
        training = replace(lm.training, seed=seed, max_steps=args.rounds or lm.training.max_steps)
        config = DecoderRun.build("local_decoder", "decoder_verification", replace(lm, training=training))
        if persistent and (authority.config() != config or ledger["round"] != config.rounds):
            raise ValueError("Persistent cluster does not match the requested experiment")
        runs.append(run(config, args.output.parent, persistent, canonical=args.canonical))
    report = {"experiments": runs}
    if args.canonical:
        report["canonical_contract"] = CANONICAL_CONTRACT
    atomic_write_json(args.output, report)


if __name__ == "__main__":
    main()
