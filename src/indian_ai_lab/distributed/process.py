"""Foreground coordinator and worker entry points using framed JSON on loopback."""

from __future__ import annotations

import argparse
import os
import socket
import socketserver
import sqlite3
import ssl
import struct
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import psutil

from indian_ai_lab.data_factory.config import canonical, is_hash
from indian_ai_lab.distributed.artifacts import MAX_MESSAGE, decode, read, verify_generation
from indian_ai_lab.distributed.authority import Authority, Conflict, Fence
from indian_ai_lab.distributed.binary_transport import (
    Artifact,
    Limits,
    TransferBudget,
    receive,
    send,
)
from indian_ai_lab.distributed.private_network import PeerRate, PrivateListener, PrivatePeer
from indian_ai_lab.distributed.training import DECODER_TASK, SCHEMA, RunConfig, compute, integer

HOST = "127.0.0.1"
MIB = 1024**2
MIN_AVAILABLE = 128 * MIB
TORCH_PREFLIGHT = 600 * MIB
MAX_PROCESS_SECONDS = 240
JOB_KEYS = ("round", "epoch", "version", "slot", "attempt")
DECODER_FLOOR = 256 * MIB
DECODER_CEILING = 1000 * MIB
DECODER_PREFLIGHT = 460 * MIB


class ResourcePause(RuntimeError):
    """The local machine cannot safely start or continue this workload."""


def check_memory(floor: int, process_ceiling: int) -> None:
    if psutil.virtual_memory().available < floor or psutil.Process().memory_info().rss > process_ceiling:
        raise ResourcePause("Process or available RAM exceeds the shared training budget")


def _recv_exact(stream: socket.socket, size: int, timeout: float = 2.0) -> bytes:
    data = bytearray()
    until = time.monotonic() + timeout
    while len(data) < size:
        remaining = until - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Loopback frame deadline exceeded")
        stream.settimeout(remaining)
        chunk = stream.recv(size - len(data))
        if not chunk:
            raise ConnectionError("Incomplete loopback frame")
        data.extend(chunk)
    return bytes(data)


def recv_frame(stream: socket.socket, timeout: float = 2.0) -> bytes:
    size = struct.unpack("!I", _recv_exact(stream, 4, timeout))[0]
    if not 0 < size <= MAX_MESSAGE:
        raise ValueError("Frame exceeds protocol bounds")
    return _recv_exact(stream, size, timeout)


def send_frame(stream: socket.socket, raw: bytes) -> None:
    if not 0 < len(raw) <= MAX_MESSAGE:
        raise ValueError("Frame exceeds protocol bounds")
    stream.sendall(struct.pack("!I", len(raw)) + raw)


class LoopbackServer(socketserver.TCPServer):
    request_queue_size = 8
    timeout = 0.08

    def __init__(self, authority: Authority, private: PrivateListener | None = None, limits: Limits | None = None) -> None:
        self.authority = authority
        self.fence: Fence
        self.binary = TransferBudget(limits or Limits())
        self.private = private
        self.peer_rate = PeerRate()
        super().__init__((private.bind, private.port) if private else (HOST, 0), WorkerRequest)

    def get_request(self):
        stream, address = super().get_request()
        if self.private is None:
            return stream, address
        try:
            if address[0] not in self.private.peers or not self.peer_rate.allow(address[0]):
                raise PermissionError("Peer connection rejected")
            stream.settimeout(2)
            return self.private.tls.wrap_socket(stream, server_side=True), address
        except OSError:
            stream.close()
            raise


class WorkerRequest(socketserver.BaseRequestHandler):
    server: LoopbackServer
    request: socket.socket

    def handle(self) -> None:
        incoming = 0
        outgoing = 0
        try:
            frame = recv_frame(self.request)
            incoming = len(frame) + 4
            request = decode(frame)
            if set(request) != {"schema_version", "node", "credential", "action", "payload"}:
                raise ValueError("Unsupported message fields")
            integer(request["schema_version"], SCHEMA, SCHEMA)
            if not isinstance(request["node"], str) or not isinstance(request["payload"], dict):
                raise ValueError("Invalid request metadata")

            peer = self.client_address[0] if self.server.private is not None else None

            def contact(*, staged: Path | None = None) -> dict[str, Any]:
                if request["action"] == "enroll":
                    if peer is None or request["payload"]:
                        raise PermissionError("Enrollment requires an approved private peer")
                    return {"credential": self.server.authority.enroll(
                        self.server.fence, request["node"], request["credential"], peer,
                    )}
                return self.server.authority.contact(self.server.fence, request["node"], request["credential"],
                                                     request["action"], request["payload"], staged=staged, peer=peer)

            result = contact()
            if request["action"] == "tensor_submit" and result == {"upload": True}:
                artifact = Artifact(**request["payload"]["artifact"])
                budget = self.server.binary
                if artifact.size_bytes > budget.limits.artifact_bytes:
                    raise ValueError("Artifact exceeds the upload byte limit")
                ready = canonical({"status": "upload"})
                send_frame(self.request, ready)
                outgoing += len(ready) + 4
                with receive(self.request, self.server.authority.root / "incoming", artifact, budget, lambda _: None) as path:
                    incoming += artifact.size_bytes
                    result = contact(staged=path)
            if request["action"] == "tensor_model":
                artifact = Artifact(**result["artifact"])
                budget = self.server.binary
                with budget.reserve(artifact), result["path"].open("rb") as source:
                    ready = canonical({"status": "download", "artifact": asdict(artifact)})
                    send_frame(self.request, ready)
                    send(self.request, source, artifact, budget.limits)
                    self.server.authority.traffic(self.server.fence, incoming, len(ready) + 4 + artifact.size_bytes)
                return
            envelope = {"status": "ok", "result": result}
        except PermissionError:
            envelope = {"status": "unauthorized"}
        except Conflict:
            envelope = {"status": "conflict"}
        except sqlite3.Error:
            envelope = {"status": "unavailable"}
        except (ValueError, KeyError, TypeError, RecursionError):
            envelope = {"status": "invalid"}
        except OSError as exc:
            if incoming and self.server.authority.root.joinpath("decoder_worker_config.json").is_file():
                print(f"Decoder connection interrupted: {type(exc).__name__}", flush=True)
            return
        raw = canonical(envelope)
        try:
            send_frame(self.request, raw)
        except OSError:
            return
        try:
            self.server.authority.traffic(self.server.fence, incoming, outgoing + len(raw) + 4)
        except (sqlite3.Error, Conflict):
            return


def request(port: int, node: str, token: str, action: str, payload: dict[str, Any],
            *, peer: PrivatePeer | None = None) -> dict[str, Any]:
    integer(port, 1, 65535)
    with (peer.connect() if peer is not None else socket.create_connection((HOST, port), timeout=2.0)) as stream:
        _send_request(stream, node, token, action, payload)
        response = decode(recv_frame(stream))
    return _result(response)


def _send_request(stream: socket.socket, node: str, token: str, action: str, payload: dict[str, Any]) -> None:
    send_frame(stream, canonical({"schema_version": SCHEMA, "node": node, "credential": token,
                                 "action": action, "payload": payload}))


def _result(response: dict) -> dict[str, Any]:
    status = response.get("status")
    if status == "unauthorized":
        raise PermissionError("Worker authentication rejected")
    if status in {"conflict", "unavailable"}:
        raise Conflict(status)
    if status != "ok" or not isinstance(response.get("result"), dict):
        raise ValueError("Worker message rejected")
    return response["result"]


def serve(root: Path, node: str, token: str, halt_at: int, crash: str,
          *, private: PrivateListener | None = None) -> None:
    check_memory(MIN_AVAILABLE, 200 * MIB)
    authority = Authority(root)
    decoder = authority.coordinator_task(node, token) == DECODER_TASK
    if decoder and private is not None:
        raise ValueError("Private Transformer runs require separately verified physical-pilot provisioning")
    floor = DECODER_FLOOR if decoder or private is not None else MIN_AVAILABLE
    ceiling = DECODER_CEILING if decoder else 200 * MIB
    if decoder:
        check_memory(DECODER_PREFLIGHT, ceiling)
        _torch_threads()
    until = time.monotonic() + MAX_PROCESS_SECONDS
    with LoopbackServer(authority, private, _binary_limits(root) if decoder else None) as server:
        server.fence = authority.activate(node, token, server.server_address[1])
        while time.monotonic() < until:
            server.handle_request()
            try:
                check_memory(floor, ceiling)
                authority.advance(server.fence, halt_at=halt_at, crash=crash)
            except Conflict:
                return
            except sqlite3.Error as exc:
                raise ResourcePause("Durable authority is unavailable") from exc


def _torch_threads() -> None:
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def _binary_limits(root: Path) -> Limits:
    from indian_ai_lab.utils.validation import load_json_config

    path = root / "tensor_limits.json"
    return Limits(**load_json_config(path)) if path.is_file() else Limits()


def work_decoder(root: Path, node: str, token: str, *, one_job: bool, replay: bool, device: str = "cpu",
                 cache_weights: bool = False) -> None:
    check_memory(DECODER_PREFLIGHT, DECODER_CEILING)
    _torch_threads()
    import torch
    from safetensors.torch import load_file, save_file

    from indian_ai_lab.distributed.decoder_run import DecoderRun, gradient_sums, inspect_tensors
    from indian_ai_lab.hardware.memory_budget import check_resource_budget
    from indian_ai_lab.hardware.resource_monitor import sample_resource_usage
    from indian_ai_lab.storage.manifest import compute_sha256
    from indian_ai_lab.training.language_model import tensors_for_split
    from indian_ai_lab.utils.validation import load_json_config

    config = DecoderRun.parse(load_json_config(root / "decoder_worker_config.json"))
    target_device = torch.device(device)
    if device == "cuda":
        if not config.is_canonical or not torch.cuda.is_available():
            raise ValueError("CUDA requires a local canonical run and a compatible installed runtime")
        check_resource_budget(sample_resource_usage(target_device, root), config.lm.resources, device)
    task, model, dataset = config.load_compute(root)
    model.to(target_device)
    data = tensors_for_split(dataset, task.tokenizer, config.lm.context_length, "train")
    budget = TransferBudget(_binary_limits(root))
    until = time.monotonic() + MAX_PROCESS_SECONDS
    registered = None
    last_error = None
    loaded_checkpoint = None
    try:
        while time.monotonic() < until:
            check_memory(DECODER_FLOOR, DECODER_CEILING)
            try:
                endpoint = decode(read(root / "endpoint.json"))
                if endpoint["stopped"]:
                    return
                port, epoch = endpoint["port"], endpoint["epoch"]
                if registered != (port, epoch):
                    result = request(port, node, token, "register",
                                     {"pid": os.getpid(), "device": device, "task": DECODER_TASK, "schema_version": SCHEMA})
                    if result != {"epoch": epoch, "identity": config.identity}:
                        raise Conflict("Coordinator returned an incompatible run identity")
                    registered = (port, epoch)
                response = request(port, node, token, "claim", {})
                if response.get("finished"):
                    return
                if (job := response.get("job")) is None:
                    time.sleep(0.05)
                    continue
                reference = {key: job[key] for key in (*JOB_KEYS, "checkpoint_sha256")}
                reference["identity"] = config.identity
                if not cache_weights or loaded_checkpoint != job["checkpoint_sha256"]:
                    with socket.create_connection((HOST, port), timeout=2) as stream:
                        _send_request(stream, node, token, "tensor_model", reference)
                        reply = decode(recv_frame(stream, budget.limits.timeout_seconds))
                        if reply.get("status") != "download":
                            _result(reply)
                            raise ValueError("Expected binary model download")
                        artifact = Artifact(**reply["artifact"])
                        with receive(stream, root / "incoming", artifact, budget,
                                     lambda path: inspect_tensors(path, model.state_dict())) as path:
                            model.load_state_dict(load_file(path), strict=True)
                    loaded_checkpoint = job["checkpoint_sha256"]
                x, y = config.batch(data, job["round"], job["slot"])
                if (job["count"] != config.count(job["round"], job["slot"])
                        or job["start"] != config.ranges(job["round"])[job["slot"]][0]):
                    raise ValueError("Invalid coordinator window or target count")
                if device == "cuda":
                    check_resource_budget(sample_resource_usage(target_device, root), config.lm.resources, device)
                x, y = x.to(target_device), y.to(target_device)
                started_ns = time.perf_counter_ns()
                gradients, loss, count = gradient_sums(model, x, y, task.tokenizer.pad_id)
                ended_ns = time.perf_counter_ns()
                with tempfile.TemporaryDirectory(dir=root, prefix=".worker-gradient-") as directory:
                    path = Path(directory) / "gradient.safetensors"
                    save_file(gradients, path)
                    artifact = Artifact(path.stat().st_size, compute_sha256(path))
                    payload = {**reference, "count": count, "loss_sum": loss,
                               "start_ns": started_ns, "end_ns": ended_ns, "artifact": asdict(artifact)}
                    try:
                        accepted = _upload(port, node, token, payload, path, artifact, budget.limits)
                    except (ConnectionError, TimeoutError):
                        accepted = _upload(port, node, token, payload, path, artifact, budget.limits)
                    if replay:
                        duplicate = _upload(port, node, token, payload, path, artifact, budget.limits)
                        if duplicate != {**accepted, "duplicate": True}:
                            raise ValueError("Tensor replay did not return the accepted update ID")
                        replay = False
                if one_job:
                    return
            except (OSError, Conflict) as exc:
                if type(exc) is not last_error:
                    print(f"Decoder worker reconnecting: {type(exc).__name__}", flush=True)
                    last_error = type(exc)
                registered = None
                time.sleep(0.1)
    finally:
        if registered is not None:
            try:
                request(registered[0], node, token, "disconnect", {})
            except (OSError, Conflict):
                pass


def _upload(port: int, node: str, token: str, payload: dict, path: Path,
            artifact: Artifact, limits: Limits) -> dict:
    with socket.create_connection((HOST, port), timeout=2) as stream:
        _send_request(stream, node, token, "tensor_submit", payload)
        response = decode(recv_frame(stream, limits.timeout_seconds))
        if response.get("status") == "upload":
            with path.open("rb") as source:
                send(stream, source, artifact, limits)
            response = decode(recv_frame(stream, limits.timeout_seconds))
        return _result(response)


def _submit(port: int, node: str, token: str, contribution: dict[str, Any], retry: bool,
            *, peer: PrivatePeer | None = None) -> None:
    try:
        accepted = request(port, node, token, "submit", contribution, peer=peer)
    except OSError:
        accepted = request(port, node, token, "submit", contribution, peer=peer)
    if retry:
        # The first acknowledgment is deliberately disregarded in the recovery demonstration.
        replay = request(port, node, token, "submit", contribution, peer=peer)
        if replay != {**accepted, "duplicate": True}:
            raise ValueError("Update replay failed to return the original acceptance")


def work(root: Path, node: str, token: str, task: str, *, one_job: bool, delay: float, replay: bool,
         peer: PrivatePeer | None = None, floor: int = MIN_AVAILABLE) -> None:
    ceiling = 1000 * MIB if task == "torch_mlp_fp32" else 200 * MIB
    if task == "torch_mlp_fp32":
        check_memory(TORCH_PREFLIGHT, ceiling)
        _torch_threads()
        check_memory(floor, ceiling)
    until = time.monotonic() + MAX_PROCESS_SECONDS
    registered: tuple[int, int] | None = None
    try:
        while time.monotonic() < until:
            check_memory(floor, ceiling)
            try:
                endpoint = ({"stopped": False, "port": peer.port, "epoch": 0} if peer
                            else decode(read(root / "endpoint.json")))
                if endpoint["stopped"]:
                    return
                port = endpoint["port"]
                identity = (port, endpoint["epoch"])
                if registered != identity:
                    accepted = request(port, node, token, "register",
                                       {"pid": os.getpid(), "device": "cpu", "task": task, "schema_version": SCHEMA}, peer=peer)
                    if peer is None and accepted["epoch"] != endpoint["epoch"]:
                        raise Conflict("Endpoint changed during registration")
                    config = RunConfig(**accepted["config"])
                    registered = identity
                response = request(port, node, token, "claim", {}, peer=peer)
                if response.get("finished"):
                    return
                if (job := response.get("job")) is None:
                    time.sleep(0.025)
                    continue
                reference = {key: job[key] for key in JOB_KEYS}
                model = request(port, node, token, "model", reference, peer=peer)
                checkpoint = verify_generation(model["checkpoint"].encode("utf-8"), config, job["version"],
                                               job["checkpoint_sha256"], job["checkpoint_bytes"])
                if delay:
                    time.sleep(delay)
                    status = request(port, node, token, "status", {}, peer=peer)
                    if status["paused"] or status["round"] != job["version"]:
                        continue
                time.sleep(max(0.0, min(0.1, (job["start_after_ns"] - time.time_ns()) / 1e9)))
                started_ns = time.perf_counter_ns()
                gradient, loss = compute(config, checkpoint["state"]["parameters"], job["start"], job["count"])
                result = {**reference, "names": list(config.names), "count": job["count"],
                          "gradient_sum": gradient, "loss_sum": loss, "start_ns": started_ns,
                          "end_ns": time.perf_counter_ns()}
                _submit(port, node, token, result, replay, peer=peer)
                replay = False
                if one_job:
                    return
            except (PermissionError, ssl.SSLCertVerificationError):
                raise
            except (OSError, Conflict):
                registered = None
                time.sleep(0.04)
    finally:
        if registered is not None:
            try:
                request(registered[0], node, token, "disconnect", {}, peer=peer)
            except (OSError, Conflict):
                pass


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=("host", "worker"))
    parser.add_argument("root", type=Path)
    parser.add_argument("node")
    parser.add_argument("--task", default="linear_fp64")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cache-weights", action="store_true")
    parser.add_argument("--halt-at", type=int, default=1000)
    parser.add_argument("--crash", choices=("before_commit", "after_commit"), default="")
    parser.add_argument("--one-job", action="store_true")
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    token = os.environ.pop("RUDRA_SHARED_NODE_TOKEN", "")
    if not is_hash(token) or not 0 <= args.delay <= 10 or (
        (args.device != "cpu" or args.cache_weights) and (args.role != "worker" or args.task != DECODER_TASK)
    ):
        return 2
    try:
        if args.role == "host":
            serve(args.root, args.node, token, args.halt_at, args.crash)
        elif args.task == DECODER_TASK:
            work_decoder(args.root, args.node, token, one_job=args.one_job, replay=args.replay, device=args.device,
                         cache_weights=args.cache_weights)
        else:
            work(args.root, args.node, token, args.task, one_job=args.one_job, delay=args.delay, replay=args.replay)
    except ResourcePause:
        print("RESOURCE_PAUSE", flush=True)
        return 3
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(type(exc).__name__, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
