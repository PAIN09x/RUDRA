"""Narrow worker listener and server-side bridge into the persistent authority."""

from __future__ import annotations

import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from indian_ai_lab.connect.invitations import Invitations
from indian_ai_lab.connect.protocol import (
    HEARTBEAT_SECONDS,
    OPERATIONS,
    VERSION,
    WORKLOAD,
    Policy,
    check_token,
)
from indian_ai_lab.data_factory.config import canonical, identifier, sha256
from indian_ai_lab.distributed.artifacts import MAX_MESSAGE, decode
from indian_ai_lab.distributed.authority import Authority, Conflict
from indian_ai_lab.distributed.process import MIB, ResourcePause, check_memory
from indian_ai_lab.distributed.training import SCHEMA, RunConfig
from indian_ai_lab.utils.validation import load_json_config

if TYPE_CHECKING:
    from indian_ai_lab.connect.network import Ingress

ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/connect.css": ("connect.css", "text/css; charset=utf-8"),
    "/connect.js": ("connect.js", "text/javascript; charset=utf-8"),
    "/compute.js": ("compute.js", "text/javascript; charset=utf-8"),
    "/webgpu.js": ("webgpu.js", "text/javascript; charset=utf-8"),
}
HTTP_PREFIX = "/api/v1/"
PACKAGE_LIMIT = 24 * MIB


@dataclass(frozen=True)
class NativePackage:
    bytes: bytes
    digest: str

    @classmethod
    def load(cls, path: Path) -> NativePackage:
        record = load_json_config(path.with_suffix(".manifest.json"))
        with path.open("rb") as stream:
            payload = stream.read(PACKAGE_LIMIT + 1)
        if (len(payload) > PACKAGE_LIMIT or not payload.startswith(b"MZ")
                or record.get("bytes") != len(payload) or record.get("sha256") != sha256(payload)
                or record.get("protocol") != VERSION):
            raise ValueError("Native package failed its pinned manifest check.")
        return cls(payload, record["sha256"])


@dataclass
class Participation:
    nonce: str
    deadline: float
    heartbeat: float
    policy: Policy
    registration: dict
    next_claim: float = 0


class Pilot:
    """Only the gateway holds ledger credentials, and only for its dedicated run."""

    def __init__(self, root: Path, port: int, rounds: int = 5, *, package: NativePackage | None = None,
                 inviter: str = "TEAM HIND") -> None:
        self.config = RunConfig("rudra_connect", identifier(root.name), WORKLOAD, rounds)
        if root.exists():
            self.authority = Authority(root)
            if self.authority.config() != self.config:
                raise ValueError("Choose a dedicated Connect pilot run with matching settings.")
            self.keys = load_json_config(root / "local_credentials.json")
        else:
            self.authority, self.keys = Authority.create(root, self.config)
        self.invites = Invitations(root)
        self.package = package
        self.inviter = inviter
        self.lock = threading.RLock()
        self.active: dict[str, Participation] = {}
        self.fence = self.authority.activate("host_a", self.keys["host_a"], port)
        self.health = "Ready"

    def _contact(self, node: str, operation: str, data: dict) -> dict:
        return self.authority.contact(self.fence, node, self.keys[node], operation, data, remote=True)

    def _release(self, node: str) -> None:
        if self.active.pop(node, None):
            try:
                self._contact(node, "disconnect", {})
            except Conflict:
                pass

    def _sweep(self) -> None:
        now = time.monotonic()
        for node, state in list(self.active.items()):
            if now >= min(state.heartbeat + HEARTBEAT_SECONDS, state.deadline):
                self._release(node)

    def tick(self) -> None:
        with self.lock:
            self._sweep()
            check_memory(128 * MIB, 240 * MIB)
            self.authority.advance(self.fence, halt_at=self.config.rounds)

    def close(self) -> None:
        with self.lock:
            for node in list(self.active):
                self._release(node)

    def snapshot(self) -> dict:
        with self.lock:
            self._sweep()
            ledger = self.authority.status(self.keys["admin"])
            return {
                "devices": [{**row, "connected": row["status"] == "approved" and row["node"] in self.active}
                            for row in self.invites.list()],
                "round": ledger["round"],
                "rounds": self.config.rounds,
                "bytes": sum(ledger["traffic"].values()),
                "epoch": self.fence.epoch,
                "native_package": self.package is not None,
                "health": self.health,
            }

    def change(self, identifier: str, approve: bool) -> dict:
        with self.lock:
            row = self.invites.change(identifier, approve)
            if not approve:
                self._release(row["node"])
            return row

    def worker(self, operation: str, token: str, audience: str, data: dict) -> dict:
        with self.lock:
            self._sweep()
            if operation not in (OPERATIONS | {"start", "stop"}) or set(data) != {"nonce", "payload"}:
                raise ValueError("Unsupported worker operation.")
            row = self.invites.device(token, audience, worker=True)
            nonce, payload = check_token(data["nonce"]), data["payload"]
            if not isinstance(payload, dict):
                raise ValueError("Invalid worker payload.")
            node = row["node"]
            state = self.active.get(node)
            now = time.monotonic()
            if operation == "start":
                if self.health != "Ready":
                    raise Conflict(self.health)
                if set(payload) != {"mode", "duty", "seconds", "consent"} or payload["mode"] != row["mode"]:
                    raise ValueError("Select the approved compute backend.")
                policy = Policy(payload["duty"], payload["seconds"])
                if payload["consent"] is not True or policy.duty > row["duty"] or policy.seconds > row["seconds"]:
                    raise PermissionError("Compute consent and the approved policy are required.")
                if state is not None:
                    if state.nonce != nonce or state.policy != policy:
                        raise Conflict("This slot is connected in another session.")
                else:
                    remaining = row["enrolled_until"] - time.time()
                    if remaining < policy.seconds:
                        raise PermissionError("This enrollment expires before the requested session ends.")
                    registration = self._contact(node, "register", {
                        "pid": secrets.randbelow(2**32 - 1) + 1, "device": "cpu", "task": WORKLOAD,
                        "schema_version": SCHEMA,
                    })
                    state = Participation(nonce, now + policy.seconds, now, policy, registration)
                    self.active[node] = state
                return {**state.registration, "identity": self.config.identity}
            if operation == "stop":
                if state is not None and state.nonce == nonce:
                    self._release(node)
                return {}
            if state is None or state.nonce != nonce:
                raise Conflict("Session is paused or expired. Start again to contribute.")
            if operation in {"status", "claim"} and payload:
                raise ValueError("This operation has no payload.")
            state.heartbeat = now
            if operation == "claim":
                if self.health != "Ready":
                    return {"job": None, "finished": False}
                if now < state.next_claim:
                    return {"job": None, "finished": False}
                state.next_claim = now + 0.25 * 100 / state.policy.duty
            return self._contact(node, operation, payload)


class WorkerServer(ThreadingHTTPServer):
    request_queue_size = 12
    daemon_threads = True

    def __init__(self, port: int, gate: Ingress | None = None) -> None:
        self.gate = gate
        self.pilot: Pilot
        self.slots = threading.BoundedSemaphore(12)
        self.limits: dict[str, tuple[int, int]] = {}
        self.limit_lock = threading.Lock()
        super().__init__(("127.0.0.1", port), WorkerHandler)
        self.origin = f"http://127.0.0.1:{self.server_port}"

    def process_request(self, request, address) -> None:
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, address) -> None:
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()

    def rate(self, audience: str, sensitive: bool) -> bool:
        bucket = f"{audience}:{sensitive}"
        current = int(time.monotonic()) // 10
        with self.limit_lock:
            window, count = self.limits.get(bucket, (current, 0))
            count = count + 1 if window == current else 1
            self.limits[bucket] = (current, count)
            return count <= (16 if sensitive else 180)

    def service_actions(self) -> None:
        try:
            self.pilot.tick()
        except ResourcePause:
            self.pilot.health = "Coordinator is waiting for available memory."
        except (Conflict, OSError, sqlite3.Error):
            self.pilot.health = "Persistent coordinator is unavailable."
        else:
            self.pilot.health = "Ready"


class WorkerHandler(BaseHTTPRequestHandler):
    server: WorkerServer

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(4)

    def log_message(self, *_args) -> None:
        pass

    def do_GET(self) -> None:
        self._run(False)

    def do_POST(self) -> None:
        self._run(True)

    def _send(self, status: int, payload: bytes, mime: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; "
                         "worker-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        if mime == "application/octet-stream":
            self.send_header("Content-Disposition", 'attachment; filename="RUDRA-Connect.exe"')
        self.end_headers()
        self.wfile.write(payload)

    def _audience(self) -> tuple[str, str]:
        host = self.headers.get_all("Host", [])
        if host == [urlsplit(self.server.origin).netloc] and not self.headers.get("X-Forwarded-Proto"):
            return "local", self.server.origin
        if self.server.gate and self.server.gate.accepts(self.headers):
            return "peer", self.server.gate.origin
        raise PermissionError("This device is outside the approved onboarding route.")

    def _body(self) -> tuple[dict, int]:
        size = self.headers.get_all("Content-Length", [])
        if (self.headers.get_all("Content-Type", []) != ["application/json"]
                or self.headers.get("Transfer-Encoding") or len(size) != 1
                or not size[0].isascii() or not size[0].isdigit() or not 0 < int(size[0]) <= MAX_MESSAGE):
            raise ValueError("Expected bounded JSON.")
        raw = self.rfile.read(int(size[0]))
        return decode(raw), len(raw)

    def _run(self, writing: bool) -> None:
        try:
            audience, origin = self._audience()
            if "?" in self.path or len(self.path) > 80:
                raise KeyError
            if not writing and self.path in ASSETS:
                filename, mime = ASSETS[self.path]
                return self._send(200, files("indian_ai_lab.connect").joinpath("assets", filename).read_bytes(), mime)
            if not self.path.startswith(HTTP_PREFIX):
                raise KeyError
            route = self.path.removeprefix(HTTP_PREFIX)
            if not self.server.rate(audience, route in {"redeem", "activate", "pair", "native"}):
                return self._send(429, canonical({"error": "Too many requests. Wait before retrying."}))
            pilot = self.server.pilot
            if not writing and route == "info":
                return self._send(200, canonical({"inviter": pilot.inviter, "protocol": VERSION, "workload": WORKLOAD}))
            if not writing or self.headers.get_all("Origin", []) != [origin]:
                raise PermissionError("Request origin is outside Connect.")
            body, size = self._body()
            auth = self.headers.get_all("Authorization", [])
            token = auth[0].removeprefix("Bearer ") if len(auth) == 1 and auth[0].startswith("Bearer ") else ""
            if route == "native":
                row = pilot.invites.device(token, audience)
                if row["status"] != "approved" or row["mode"] != "native" or pilot.package is None:
                    raise PermissionError("An approved native invitation and worker package are required.")
                return self._send(200, pilot.package.bytes, "application/octet-stream")
            result = self._dispatch(route, body, token, audience)
            raw = canonical(result)
            if route.startswith("worker/"):
                pilot.authority.traffic(pilot.fence, size, len(raw))
            self._send(200, raw)
        except (ConnectionError, TimeoutError):
            pass
        except KeyError:
            self._send(404, canonical({"error": "Connect endpoint unavailable."}))
        except PermissionError as exc:
            self._send(403, canonical({"error": str(exc)}))
        except Conflict as exc:
            self._send(409, canonical({"error": str(exc)}))
        except sqlite3.IntegrityError:
            self._send(409, canonical({"error": "Enrollment identity is already in use."}))
        except (ValueError, TypeError, RecursionError):
            self._send(400, canonical({"error": "Connect rejected the message or its resource bounds."}))
        except (sqlite3.Error, OSError, RuntimeError):
            self._send(503, canonical({"error": "The pilot coordinator is temporarily unavailable."}))

    def _dispatch(self, route: str, data: dict, token: str, audience: str) -> dict:
        pilot = self.server.pilot
        invites = pilot.invites
        with pilot.lock:
            if route == "redeem" and set(data) == {"invitation", "device"}:
                return invites.redeem(data["invitation"], data["device"], audience)
            if route == "activate" and set(data) == {"code", "worker"}:
                row = invites.activate(data["code"], data["worker"], audience)
                pilot._release(row["node"])
                return row
            if route == "device" and not data:
                return {**invites.device(token, audience),
                        "native_package": {"bytes": len(pilot.package.bytes), "sha256": pilot.package.digest}
                        if pilot.package else None}
            if route == "pair" and not data and pilot.package:
                return {"code": invites.pair(token, audience)}
            if route.startswith("worker/"):
                return pilot.worker(route.removeprefix("worker/"), token, audience, data)
            raise KeyError
