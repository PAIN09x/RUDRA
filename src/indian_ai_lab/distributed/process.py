"""Foreground coordinator and worker entry points using framed JSON on loopback."""

from __future__ import annotations

import argparse
import os
import socket
import socketserver
import sqlite3
import struct
import time
from pathlib import Path
from typing import Any

import psutil

from indian_ai_lab.data_factory.config import canonical, is_hash
from indian_ai_lab.distributed.artifacts import MAX_MESSAGE, decode, read, verify_generation
from indian_ai_lab.distributed.authority import Authority, Conflict, Fence
from indian_ai_lab.distributed.training import SCHEMA, RunConfig, compute, integer

HOST = "127.0.0.1"
MIB = 1024**2
MIN_AVAILABLE = 128 * MIB
TORCH_PREFLIGHT = 600 * MIB
MAX_PROCESS_SECONDS = 240
JOB_KEYS = ("round", "epoch", "version", "slot", "attempt")


class ResourcePause(RuntimeError):
    """The local machine cannot safely start or continue this workload."""


def check_memory(floor: int, process_ceiling: int) -> None:
    if psutil.virtual_memory().available < floor or psutil.Process().memory_info().rss > process_ceiling:
        raise ResourcePause("Process or available RAM exceeds the shared training budget")


def _recv_exact(stream: socket.socket, size: int) -> bytes:
    data = bytearray()
    until = time.monotonic() + 2.0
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


def recv_frame(stream: socket.socket) -> bytes:
    size = struct.unpack("!I", _recv_exact(stream, 4))[0]
    if not 0 < size <= MAX_MESSAGE:
        raise ValueError("Frame exceeds protocol bounds")
    return _recv_exact(stream, size)


def send_frame(stream: socket.socket, raw: bytes) -> None:
    if not 0 < len(raw) <= MAX_MESSAGE:
        raise ValueError("Frame exceeds protocol bounds")
    stream.sendall(struct.pack("!I", len(raw)) + raw)


class LoopbackServer(socketserver.TCPServer):
    request_queue_size = 8
    timeout = 0.08

    def __init__(self, authority: Authority) -> None:
        self.authority = authority
        self.fence: Fence
        super().__init__((HOST, 0), WorkerRequest)


class WorkerRequest(socketserver.BaseRequestHandler):
    server: LoopbackServer
    request: socket.socket

    def handle(self) -> None:
        incoming = 0
        try:
            frame = recv_frame(self.request)
            incoming = len(frame) + 4
            request = decode(frame)
            if set(request) != {"schema_version", "node", "credential", "action", "payload"}:
                raise ValueError("Unsupported message fields")
            integer(request["schema_version"], SCHEMA, SCHEMA)
            if not isinstance(request["node"], str) or not isinstance(request["payload"], dict):
                raise ValueError("Invalid request metadata")
            authority = self.server.authority
            result = authority.contact(self.server.fence, request["node"], request["credential"],
                                       request["action"], request["payload"])
            envelope = {"status": "ok", "result": result}
        except PermissionError:
            envelope = {"status": "unauthorized"}
        except Conflict:
            envelope = {"status": "conflict"}
        except sqlite3.Error:
            envelope = {"status": "unavailable"}
        except (ValueError, KeyError, TypeError, RecursionError):
            envelope = {"status": "invalid"}
        except OSError:
            return
        raw = canonical(envelope)
        try:
            send_frame(self.request, raw)
        except OSError:
            return
        try:
            self.server.authority.traffic(self.server.fence, incoming, len(raw) + 4)
        except (sqlite3.Error, Conflict):
            return


def request(port: int, node: str, token: str, action: str, payload: dict[str, Any]) -> dict[str, Any]:
    integer(port, 1, 65535)
    with socket.create_connection((HOST, port), timeout=2.0) as stream:
        send_frame(stream, canonical({"schema_version": SCHEMA, "node": node, "credential": token,
                                     "action": action, "payload": payload}))
        response = decode(recv_frame(stream))
    status = response.get("status")
    if status == "unauthorized":
        raise PermissionError("Worker authentication rejected")
    if status in {"conflict", "unavailable"}:
        raise Conflict(status)
    if status != "ok" or not isinstance(response.get("result"), dict):
        raise ValueError("Worker message rejected")
    return response["result"]


def serve(root: Path, node: str, token: str, halt_at: int, crash: str) -> None:
    check_memory(MIN_AVAILABLE, 200 * MIB)
    authority = Authority(root)
    until = time.monotonic() + MAX_PROCESS_SECONDS
    with LoopbackServer(authority) as server:
        server.fence = authority.activate(node, token, server.server_address[1])
        while time.monotonic() < until:
            server.handle_request()
            try:
                check_memory(MIN_AVAILABLE, 200 * MIB)
                authority.advance(server.fence, halt_at=halt_at, crash=crash)
            except Conflict:
                return
            except sqlite3.Error as exc:
                raise ResourcePause("Durable authority is unavailable") from exc


def _submit(port: int, node: str, token: str, contribution: dict[str, Any], retry: bool) -> None:
    try:
        accepted = request(port, node, token, "submit", contribution)
    except OSError:
        accepted = request(port, node, token, "submit", contribution)
    if retry:
        # The first acknowledgment is deliberately disregarded in the recovery demonstration.
        replay = request(port, node, token, "submit", contribution)
        if replay != {**accepted, "duplicate": True}:
            raise ValueError("Update replay failed to return the original acceptance")


def work(root: Path, node: str, token: str, task: str, *, one_job: bool, delay: float, replay: bool) -> None:
    ceiling = 1000 * MIB if task == "torch_mlp_fp32" else 200 * MIB
    if task == "torch_mlp_fp32":
        check_memory(TORCH_PREFLIGHT, ceiling)
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        check_memory(MIN_AVAILABLE, ceiling)
    until = time.monotonic() + MAX_PROCESS_SECONDS
    registered: tuple[int, int] | None = None
    try:
        while time.monotonic() < until:
            check_memory(MIN_AVAILABLE, ceiling)
            try:
                endpoint = decode(read(root / "endpoint.json"))
                if endpoint["stopped"]:
                    return
                port = endpoint["port"]
                identity = (port, endpoint["epoch"])
                if registered != identity:
                    accepted = request(port, node, token, "register",
                                       {"pid": os.getpid(), "device": "cpu", "task": task, "schema_version": SCHEMA})
                    if accepted["epoch"] != endpoint["epoch"]:
                        raise Conflict("Endpoint changed during registration")
                    config = RunConfig(**accepted["config"])
                    registered = identity
                response = request(port, node, token, "claim", {})
                if response.get("finished"):
                    return
                if (job := response.get("job")) is None:
                    time.sleep(0.025)
                    continue
                reference = {key: job[key] for key in JOB_KEYS}
                model = request(port, node, token, "model", reference)
                checkpoint = verify_generation(model["checkpoint"].encode("utf-8"), config, job["version"],
                                               job["checkpoint_sha256"], job["checkpoint_bytes"])
                if delay:
                    time.sleep(delay)
                    status = request(port, node, token, "status", {})
                    if status["paused"] or status["round"] != job["version"]:
                        continue
                time.sleep(max(0.0, min(0.1, (job["start_after_ns"] - time.time_ns()) / 1e9)))
                started_ns = time.perf_counter_ns()
                gradient, loss = compute(config, checkpoint["state"]["parameters"], job["start"], job["count"])
                result = {**reference, "names": list(config.names), "count": job["count"],
                          "gradient_sum": gradient, "loss_sum": loss, "start_ns": started_ns,
                          "end_ns": time.perf_counter_ns()}
                _submit(port, node, token, result, replay)
                replay = False
                if one_job:
                    return
            except (OSError, Conflict):
                registered = None
                time.sleep(0.04)
    finally:
        if registered is not None:
            try:
                request(registered[0], node, token, "disconnect", {})
            except (OSError, Conflict):
                pass


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("role", choices=("host", "worker"))
    parser.add_argument("root", type=Path)
    parser.add_argument("node")
    parser.add_argument("--task", default="linear_fp64")
    parser.add_argument("--halt-at", type=int, default=1000)
    parser.add_argument("--crash", choices=("before_commit", "after_commit"), default="")
    parser.add_argument("--one-job", action="store_true")
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    token = os.environ.pop("RUDRA_SHARED_NODE_TOKEN", "")
    if not is_hash(token) or not 0 <= args.delay <= 10:
        return 2
    try:
        if args.role == "host":
            serve(args.root, args.node, token, args.halt_at, args.crash)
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
