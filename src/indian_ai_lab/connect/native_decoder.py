"""Foreground worker for the installed local PyTorch Transformer capability."""

from __future__ import annotations

import argparse
import getpass
import json
import secrets
import time
from dataclasses import asdict

from indian_ai_lab.connect.native import HTTPSWorker, Rejected, _parse_pair
from indian_ai_lab.connect.protocol import Policy
from indian_ai_lab.connect.tensors import (
    CHUNK,
    MAX_ARTIFACT,
    MIME,
    WIRE,
    pack,
    reference,
    unpack,
    validate_chunk,
)
from indian_ai_lab.data_factory.config import canonical, sha256
from indian_ai_lab.distributed.binary_transport import Artifact
from indian_ai_lab.distributed.process import (
    DECODER_CEILING,
    DECODER_FLOOR,
    DECODER_PREFLIGHT,
    check_memory,
)
from indian_ai_lab.distributed.training import DECODER_TASK, integer


class TorchDecoder:
    """Reuse the scratch decoder, summed causal loss and resource limits."""

    def __init__(self, device: str) -> None:
        check_memory(DECODER_PREFLIGHT, DECODER_CEILING)
        import torch

        torch.set_num_threads(1)
        self.device = torch.device(device)
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("The installed PyTorch runtime has no compatible CUDA device.")
        self.preflight()

    def preflight(self) -> dict:
        from indian_ai_lab.hardware.memory_budget import ResourceBudget, check_resource_budget
        from indian_ai_lab.hardware.resource_monitor import sample_resource_usage

        check_memory(DECODER_FLOOR, DECODER_CEILING)
        resources = sample_resource_usage(self.device)
        check_resource_budget(resources, ResourceBudget(), self.device.type)
        return resources

    def compute(self, descriptor: dict, job: dict, weights: bytes) -> tuple[dict, bytes, dict]:
        import torch
        from safetensors.torch import load, save

        from indian_ai_lab.distributed.decoder_run import gradient_sums
        from indian_ai_lab.training.decoder import DecoderConfig, ScratchDecoder
        from indian_ai_lab.training.language_model import IGNORE
        from indian_ai_lab.utils.validation import validate_finite_tensors

        self.preflight()
        config = DecoderConfig(**descriptor["model"])
        if (descriptor["wire"], descriptor["architecture"], descriptor["context"], descriptor["ignore"]) != (
            WIRE, "scratch_decoder_v1", 32, IGNORE,
        ) or config.parameter_count != 22_624 or config.dropout != 0 or config.max_sequence_length != 32:
            raise ValueError("The registered debug Transformer capability is incompatible.")
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        model = ScratchDecoder(config).eval()
        tensors = load(weights)
        expected = model.state_dict()
        if set(tensors) != set(expected) or any(
            value.dtype != torch.float32 or value.shape != expected[name].shape for name, value in tensors.items()
        ):
            raise ValueError("Weights do not match the registered FP32 layout.")
        validate_finite_tensors(tensors)
        model.load_state_dict(tensors)
        model.to(self.device)
        inputs, targets = (torch.tensor(job[key], dtype=torch.long, device=self.device) for key in ("inputs", "targets"))
        if (inputs.shape != targets.shape or inputs.ndim != 2 or not 1 <= inputs.shape[0] <= 2
                or inputs.shape[1] != 32 or not inputs.ge(0).logical_and(inputs.lt(config.vocab_size)).all()
                or not targets.eq(IGNORE).logical_or(targets.ge(0).logical_and(targets.lt(config.vocab_size))).all()):
            raise ValueError("Invalid leased token batch.")
        started = time.perf_counter_ns()
        gradients, loss, count = gradient_sums(model, inputs, targets, descriptor["pad_id"])
        elapsed = time.perf_counter_ns()
        if count != job["count"]:
            raise ValueError("Valid target count differs from the assigned partition.")
        serialized = save(gradients)
        serialize_ms = (time.perf_counter_ns() - elapsed) / 1e6
        return {"count": count, "loss_sum": loss, "start_ns": started, "end_ns": elapsed,
                "serialize_ms": serialize_ms}, serialized, self.preflight()


def run_session(transport: HTTPSWorker, compute: TorchDecoder, policy: Policy, report=print) -> None:
    nonce = secrets.token_hex(32)
    origin = transport.url
    if (origin.scheme, origin.hostname) != ("http", "127.0.0.1"):
        raise ValueError("The installed capability worker pairs only with the local coordinator.")

    def call(operation: str, payload: dict) -> dict:
        return transport.call("worker/" + operation, {"nonce": nonce, "payload": payload})

    registration = call("start", {"mode": "native", "workload": DECODER_TASK, "consent": True, **asdict(policy),
                                  "capability": {"backend": "torch_" + compute.device.type, "wire": WIRE,
                                                 "architecture": "scratch_decoder_v1", "representation": "F32"}})
    deadline = time.monotonic() + min(policy.seconds, registration["session_remaining"])
    cached = None
    weights = b""
    try:
        while time.monotonic() < deadline:
            reply = call("claim", {})
            if reply.get("finished"):
                return
            if not (job := reply["job"]):
                time.sleep(0.25)
                continue
            if job["epoch"] != registration["epoch"] or job["version"] != job["round"] - 1:
                raise ValueError("Stale decoder assignment.")
            bound = reference({**job, "identity": registration["identity"]})
            started = time.perf_counter()
            if cached != job["checkpoint_sha256"]:
                artifact = Artifact(**call("tensor_describe", bound))
                size = integer(artifact.size_bytes, 1, MAX_ARTIFACT)
                parts = bytearray()
                for offset in range(0, size, CHUNK):
                    raw = transport.request("worker/tensor_get", canonical({
                        "nonce": nonce, "payload": {**bound, "offset": offset},
                    }), "application/json")
                    header, data = unpack(raw)
                    validate_chunk(header, data, offset, size)
                    parts.extend(data)
                if sha256(parts) != artifact.sha256:
                    raise ValueError("Weights failed the complete artifact checksum.")
                weights, cached = bytes(parts), job["checkpoint_sha256"]
            download_ms = (time.perf_counter() - started) * 1000
            result, gradients, resources = compute.compute(registration["decoder"], job, weights)
            serialize_ms = result.pop("serialize_ms")
            started = time.perf_counter()
            submission = {**bound, **result, "artifact": asdict(Artifact(len(gradients), sha256(gradients)))}
            if not call("tensor_begin", submission).get("duplicate"):
                for offset in range(0, len(gradients), CHUNK):
                    data = gradients[offset:offset + CHUNK]
                    frame = pack({"nonce": nonce, "payload": {**bound, "offset": offset, "sha256": sha256(data)}}, data)
                    result_ack = decode_offset(transport.request("worker/tensor_put", frame, MIME))
                    if result_ack != offset + len(data):
                        raise ValueError("Gradient chunk upload did not advance.")
            timing = {"transfer_ms": download_ms + (time.perf_counter() - started) * 1000,
                      "serialize_ms": serialize_ms}
            try:
                call("tensor_finish", {**submission, "timing": timing})
            except OSError:
                call("tensor_finish", {**submission, "timing": timing})
            upload_ms = (time.perf_counter() - started) * 1000
            compute_ms = (result["end_ns"] - result["start_ns"]) / 1e6
            report({"round": job["round"], "valid_tokens": result["count"], "compute_ms": compute_ms,
                    "download_ms": download_ms, "upload_ms": upload_ms,
                    "gradient_bytes": len(gradients), "resources": resources})
            time.sleep(min(max(0, deadline - time.monotonic()), max(0.25, compute_ms / 1000 * (100 / policy.duty - 1))))
    finally:
        try:
            call("stop", {})
        except (OSError, Rejected):
            pass


def decode_offset(raw: bytes) -> int:
    from indian_ai_lab.distributed.artifacts import decode

    return decode(raw)["offset"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--duty", type=int, default=50)
    parser.add_argument("--preflight", action="store_true", help="Check the installed runtime without pairing")
    args = parser.parse_args()
    if args.preflight:
        compute = TorchDecoder(args.device)
        import torch

        report = {"wire": WIRE, "workload": DECODER_TASK, "backend": "torch_" + args.device,
                  "torch_version": torch.__version__, "resources": compute.preflight()}
        if args.device == "cuda":
            report["cuda_runtime"] = torch.version.cuda
            report["gpu"] = torch.cuda.get_device_name(compute.device)
            report["compute_capability"] = torch.cuda.get_device_capability(compute.device)
        print(json.dumps(report, allow_nan=False))
        return
    policy = Policy(args.duty, args.seconds)
    origin, code = _parse_pair(getpass.getpass("Approved local pairing link: "))
    if origin.split(":")[:2] != ["http", "//127.0.0.1"]:
        parser.error("Use a local coordinator pairing link.")
    if input(f"Allow {args.device.upper()} compute up to {policy.seconds}s at {policy.duty}% scheduling target? [y/N] ").lower() != "y":
        return
    compute = TorchDecoder(args.device)
    worker = HTTPSWorker(origin)
    token = secrets.token_hex(32)
    worker.call("activate", {"code": code, "worker": token})
    worker.token = token
    try:
        run_session(worker, compute, policy)
    except KeyboardInterrupt:
        print("Compute session ended.")


if __name__ == "__main__":
    main()
