"""Strict JSON + SafeTensors serialization for RNG, AdamW optimizer, and scheduler state."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from indian_ai_lab.utils.validation import validate_finite_tensors

SUPPORTED_OPTIMIZER_TYPE = "AdamW"
ALLOWED_ADAMW_TENSOR_FIELDS = {"step", "exp_avg", "exp_avg_sq", "max_exp_avg_sq"}
ALLOWED_PARAM_GROUP_KEYS = {
    "lr",
    "betas",
    "eps",
    "weight_decay",
    "decoupled_weight_decay",
    "amsgrad",
    "maximize",
    "foreach",
    "capturable",
    "differentiable",
    "fused",
    "initial_lr",
}


def capture_rng_state(device: torch.device) -> dict[str, Any]:
    """Capture Python, NumPy, PyTorch CPU, and optional CUDA RNG states in JSON-safe form."""
    py_ver, py_inner, py_gauss = random.getstate()
    np_name, np_arr, np_pos, np_has_gauss, np_cached = np.random.get_state()
    cpu_bytes = bytes(torch.get_rng_state().cpu().numpy().tolist())

    cuda_hex: str | None = None
    if device.type == "cuda" and torch.cuda.is_available():
        cuda_bytes = bytes(torch.cuda.get_rng_state(0).cpu().numpy().tolist())
        cuda_hex = cuda_bytes.hex()

    return {
        "python_random": {
            "version": int(py_ver),
            "state": [int(x) for x in py_inner],
            "gauss_next": py_gauss,
        },
        "numpy_random": {
            "name": str(np_name),
            "keys": [int(x) for x in np_arr.tolist()],
            "pos": int(np_pos),
            "has_gauss": int(np_has_gauss),
            "cached_gaussian": float(np_cached),
        },
        "torch_cpu_hex": cpu_bytes.hex(),
        "torch_cuda_hex": cuda_hex,
    }


def restore_rng_state(rng_payload: dict[str, Any], device: torch.device) -> None:
    """Restore Python, NumPy, PyTorch CPU, and optional CUDA RNG states strictly."""
    py = rng_payload["python_random"]
    random.setstate((int(py["version"]), tuple(int(x) for x in py["state"]), py["gauss_next"]))

    np_st = rng_payload["numpy_random"]
    np_arr = np.array([int(x) for x in np_st["keys"]], dtype=np.uint32)
    np.random.set_state(
        (
            str(np_st["name"]),
            np_arr,
            int(np_st["pos"]),
            int(np_st["has_gauss"]),
            float(np_st["cached_gaussian"]),
        )
    )

    cpu_bytes = bytes.fromhex(str(rng_payload["torch_cpu_hex"]))
    cpu_tensor = torch.tensor(list(cpu_bytes), dtype=torch.uint8)
    torch.set_rng_state(cpu_tensor)

    cuda_hex = rng_payload.get("torch_cuda_hex")
    if device.type == "cuda" and torch.cuda.is_available() and cuda_hex is not None:
        cuda_bytes = bytes.fromhex(str(cuda_hex))
        cuda_tensor = torch.tensor(list(cuda_bytes), dtype=torch.uint8)
        torch.cuda.set_rng_state(cuda_tensor, device=0)


def extract_optimizer_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Serialize AdamW optimizer tensors and explicit parameter-group mapping without pickle."""
    if not isinstance(optimizer, torch.optim.AdamW):
        raise ValueError(
            f"Unsupported optimizer type {type(optimizer).__name__}; only {SUPPORTED_OPTIMIZER_TYPE} is supported."
        )

    param_to_name = {param: name for name, param in model.named_parameters()}
    opt_tensors: dict[str, torch.Tensor] = {}
    param_mapping: list[dict[str, Any]] = []
    groups_meta: list[dict[str, Any]] = []

    for group_idx, group in enumerate(optimizer.param_groups):
        ordered_names: list[str] = []
        for param in group["params"]:
            if param not in param_to_name:
                raise ValueError("Optimizer contains parameter not belonging to target model.")
            p_name = param_to_name[param]
            ordered_names.append(p_name)

            p_state = optimizer.state.get(param, {})
            fields_present: list[str] = []
            for field, val in p_state.items():
                if field not in ALLOWED_ADAMW_TENSOR_FIELDS:
                    raise ValueError(f"Unsupported AdamW state field {field!r} for '{p_name}'.")
                if isinstance(val, torch.Tensor):
                    tensor_cpu = val.detach().cpu().contiguous()
                else:
                    tensor_cpu = torch.tensor(float(val), dtype=torch.float32)
                key = f"opt.{p_name}.{field}"
                opt_tensors[key] = tensor_cpu
                fields_present.append(field)

            param_mapping.append(
                {
                    "param_name": p_name,
                    "group_index": group_idx,
                    "shape": list(param.shape),
                    "dtype": str(param.dtype).replace("torch.", ""),
                    "fields": sorted(fields_present),
                }
            )

        clean_group: dict[str, Any] = {"param_names": ordered_names}
        for key, value in group.items():
            if key == "params":
                continue
            if key not in ALLOWED_PARAM_GROUP_KEYS:
                raise ValueError(f"Unsupported optimizer param_group key: {key!r}")
            if isinstance(value, tuple):
                clean_group[key] = [float(v) for v in value]
            else:
                clean_group[key] = value
        groups_meta.append(clean_group)

    validate_finite_tensors(opt_tensors)
    meta = {
        "optimizer_type": SUPPORTED_OPTIMIZER_TYPE,
        "param_groups": groups_meta,
        "param_mapping": param_mapping,
    }
    return opt_tensors, meta


def restore_optimizer_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    opt_tensors: dict[str, torch.Tensor],
    opt_meta: dict[str, Any],
) -> None:
    """Restore AdamW optimizer tensors and hyperparams with strict parameter-mapping validation."""
    if opt_meta.get("optimizer_type") != SUPPORTED_OPTIMIZER_TYPE:
        raise ValueError(f"Unsupported optimizer_type in checkpoint: {opt_meta.get('optimizer_type')!r}")
    if not isinstance(optimizer, torch.optim.AdamW):
        raise ValueError(f"Target optimizer must be AdamW, got {type(optimizer).__name__}")

    validate_finite_tensors(opt_tensors)
    named_params = dict(model.named_parameters())

    mapping_list = opt_meta.get("param_mapping", [])
    expected_keys: set[str] = set()
    for entry in mapping_list:
        p_name = str(entry["param_name"])
        if p_name not in named_params:
            raise ValueError(f"Unknown parameter mapping '{p_name}' not found in model.")
        param = named_params[p_name]
        if list(param.shape) != list(entry["shape"]):
            raise ValueError(
                f"Parameter shape mismatch for '{p_name}': expected {list(param.shape)}, got {entry['shape']}."
            )
        for field in entry["fields"]:
            if field not in ALLOWED_ADAMW_TENSOR_FIELDS:
                raise ValueError(f"Unsupported optimizer tensor field {field!r} in checkpoint.")
            expected_keys.add(f"opt.{p_name}.{field}")

    if set(opt_tensors.keys()) != expected_keys:
        raise ValueError(
            f"Optimizer tensor key mismatch: expected {sorted(expected_keys)}, "
            f"got {sorted(opt_tensors.keys())}."
        )

    groups_meta = opt_meta.get("param_groups", [])
    if len(groups_meta) != len(optimizer.param_groups):
        raise ValueError("Optimizer param_groups count mismatch.")

    optimizer.state.clear()
    for group_idx, g_meta in enumerate(groups_meta):
        target_group = optimizer.param_groups[group_idx]
        target_names = [
            next(name for name, p in named_params.items() if p is tp)
            for tp in target_group["params"]
        ]
        if target_names != g_meta["param_names"]:
            raise ValueError("Optimizer parameter ordering mismatch during restore.")
        for k, v in g_meta.items():
            if k == "param_names":
                continue
            target_group[k] = tuple(v) if k == "betas" else v

    for entry in mapping_list:
        p_name = str(entry["param_name"])
        param = named_params[p_name]
        restored_state: dict[str, Any] = {}
        for field in entry["fields"]:
            src = opt_tensors[f"opt.{p_name}.{field}"]
            if field == "step":
                # PyTorch AdamW stores step as a 0-d CPU float32 tensor unless capturable=True.
                restored_state[field] = src.detach().cpu().to(dtype=torch.float32)
            else:
                if list(src.shape) != list(param.shape):
                    raise ValueError(
                        f"Optimizer tensor shape mismatch for '{p_name}.{field}': "
                        f"expected {list(param.shape)}, got {list(src.shape)}."
                    )
                restored_state[field] = src.detach().to(device=param.device, dtype=param.dtype)
        optimizer.state[param] = restored_state


def extract_scheduler_state(scheduler: Any) -> dict[str, Any]:
    """Serialize scheduler state_dict cleanly as JSON."""
    if scheduler is None:
        return {"enabled": False}
    raw = scheduler.state_dict()
    clean = {}
    for k, v in raw.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            clean[k] = v
        elif isinstance(v, list):
            clean[k] = list(v)
        else:
            raise ValueError(f"Unsupported non-JSON scheduler state field {k!r}: {type(v).__name__}")
    return {"enabled": True, "type": type(scheduler).__name__, "state_dict": clean}


def restore_scheduler_state(scheduler: Any, payload: dict[str, Any]) -> None:
    """Validate and restore scheduler state_dict."""
    if not payload.get("enabled"):
        return
    if scheduler is None:
        raise ValueError("Checkpoint has scheduler state, but target training has no scheduler.")
    if payload.get("type") != type(scheduler).__name__:
        raise ValueError(
            f"Scheduler type mismatch: expected {type(scheduler).__name__}, got {payload.get('type')!r}."
        )
    scheduler.load_state_dict(payload["state_dict"])
