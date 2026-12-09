"""Narrow worker listener and server-side bridge into the persistent authority."""

from __future__ import annotations

import json
import secrets
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from indian_ai_lab.connect.invitations import (
    REINVITABLE,
    SLOT_OWNERS,
    EnrollmentDenied,
    Invitations,
)
from indian_ai_lab.connect.monitoring import (
    HISTORY_LIMIT,
    Monitoring,
    contributions,
    empty_contribution,
)
from indian_ai_lab.connect.protocol import (
    HEARTBEAT_SECONDS,
    MAX_SESSION_SECONDS,
    OPERATIONS,
    VERSION,
    WORKLOAD,
    Policy,
    check_token,
)
from indian_ai_lab.connect.tensors import (
    BEGIN,
    DESCRIBE,
    DOWNLOAD,
    FINISH,
    MAX_ARTIFACT,
    MIME,
    TENSOR_OPERATIONS,
    UPLOAD,
    WIRE,
    Download,
    Upload,
    read_bounded,
    reference,
    unpack,
)
from indian_ai_lab.data_factory.config import canonical, identifier, sha256
from indian_ai_lab.distributed.artifacts import MAX_MESSAGE, decode
from indian_ai_lab.distributed.authority import WORKERS, Authority, Conflict
from indian_ai_lab.distributed.binary_transport import Artifact
from indian_ai_lab.distributed.process import MIB, ResourcePause, check_memory
from indian_ai_lab.distributed.training import SCHEMA, RunConfig, integer, scalar
from indian_ai_lab.hardware.memory_budget import ResourceBudgetExceeded
from indian_ai_lab.utils.validation import load_json_config

if TYPE_CHECKING:
    from indian_ai_lab.connect.decoder import DecoderPilot
    from indian_ai_lab.connect.network import Ingress

ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/theme.css": ("theme.css", "text/css; charset=utf-8"),
    "/connect.css": ("connect.css", "text/css; charset=utf-8"),
    "/connect.js": ("connect.js", "text/javascript; charset=utf-8"),
    "/dropdown.js": ("dropdown.js", "text/javascript; charset=utf-8"),
    "/compute.js": ("compute.js", "text/javascript; charset=utf-8"),
    "/decoder.js": ("decoder.js", "text/javascript; charset=utf-8"),
    "/tensor-client.js": ("tensor-client.js", "text/javascript; charset=utf-8"),
    "/webgpu.js": ("webgpu.js", "text/javascript; charset=utf-8"),
}
HTTP_PREFIX = "/api/v1/"
PACKAGE_LIMIT = 24 * MIB


class SessionConflict(Conflict):
    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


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
    device_id: str
    audience: str
    started: float
    session_id: int
    next_claim: float = 0
    upload: Upload | None = None
    model: Download | None = None
    backend: str | None = None


class Pilot:
    """The local coordinator is the only holder of this pilot's ledger credentials."""

    def __init__(self, root: Path, port: int, rounds: int = 5, *, package: NativePackage | None = None,
                 inviter: str = "TEAM HIND", dynamic: bool = False, decoder: DecoderPilot | None = None) -> None:
        self.decoder = decoder
        self.config = decoder.config if decoder else RunConfig("rudra_connect", identifier(root.name), WORKLOAD, rounds)
        if root.exists():
            self.authority = Authority(root)
            if self.authority.config() != self.config:
                raise ValueError("Choose a dedicated Connect pilot run with matching settings.")
            self.keys = load_json_config(root / "local_credentials.json")
        else:
            self.authority, self.keys = Authority.create(root, self.config)
        self.invites = Invitations(root, self.config.task)
        self.dynamic = dynamic
        self.round_sequence = 0
        self.round_roster: tuple[str, ...] = ()
        with self.authority.session(write=True) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS connect_scheduler (version INTEGER NOT NULL)")
            existing = conn.execute("SELECT version FROM connect_scheduler").fetchone()
            version = 2 if dynamic else 1
            if existing is None:
                conn.execute("INSERT INTO connect_scheduler VALUES (?)", (version,))
            elif existing["version"] != version:
                raise ValueError("Use the scheduler version recorded when this Connect run was created.")
        self.package = package
        self.inviter = inviter
        self.lock = threading.RLock()
        self.active: dict[str, Participation] = {}
        self.fence = self.authority.activate("host_a", self.keys["host_a"], port)
        self.monitoring = Monitoring(self.authority)
        self.health = "Ready"

    def _contact(self, node: str, operation: str, data: dict, **kwargs) -> dict:
        return self.authority.contact(self.fence, node, self.keys[node], operation, data, remote=True, **kwargs)

    def _release(self, node: str, status: str = "Offline", reason: str = "Session disconnected") -> None:
        if state := self.active.get(node):
            if state.upload:
                state.upload.close()
                state.upload = None
            try:
                self._contact(node, "disconnect", {})
            except Conflict:
                pass
            with self.authority.session(write=True) as conn:
                if status == "Offline" and reason == "Session disconnected":
                    if conn.execute("SELECT committed FROM run").fetchone()[0] >= self.config.rounds:
                        reason = "Training complete"
                self.monitoring.end(conn, state.session_id, state.device_id, status, reason)
            del self.active[node]

    def _sweep(self) -> None:
        now = time.monotonic()
        for node, state in list(self.active.items()):
            if now >= state.deadline:
                self._release(node, "Session expired", "Session time limit reached")
            elif now >= state.heartbeat + HEARTBEAT_SECONDS:
                self._release(node, "Reconnecting", "Worker heartbeat timed out")

    def tick(self) -> None:
        with self.lock:
            self._sweep()
            if self.decoder:
                from indian_ai_lab.distributed.process import DECODER_CEILING, DECODER_FLOOR

                check_memory(DECODER_FLOOR, DECODER_CEILING)
            else:
                check_memory(128 * MIB, 240 * MIB)
            self.authority.advance(self.fence, halt_at=self.config.rounds, connect_tracking=True)

    def close(self) -> None:
        with self.lock:
            for node in list(self.active):
                self._release(node, reason="Coordinator stopped")

    def stop_sessions(self) -> int:
        """Disconnect Connect workers through the authority, retaining accepted work."""
        with self.lock:
            nodes = list(self.active)
            for node in nodes:
                self._release(node, reason="Founder stopped all sessions")
            return len(nodes)

    def disconnect_audience(self, audience: str, reason: str = "Gateway disconnected") -> None:
        with self.lock:
            for node, state in list(self.active.items()):
                if state.audience == audience:
                    self._release(node, "Reconnecting", reason)

    def pause_device(self, identifier: str, paused: bool) -> dict:
        with self.lock:
            with self.authority.session(write=True) as conn:
                if conn.execute("UPDATE connect_devices SET paused=? WHERE id=?", (paused, identifier)).rowcount != 1:
                    raise ValueError("Registered device unavailable.")
                status = "Paused" if paused else "Resume requested"
                conn.execute("UPDATE connect_devices SET last_state=? WHERE id=?", (status, identifier))
                self.monitoring.event(conn, identifier, "Founder paused device" if paused else status)
            for node, state in list(self.active.items()):
                if paused and state.device_id == identifier:
                    self._release(node, "Paused", "Founder paused device")
        return {"paused": paused}

    def disconnect_device(self, device: str) -> dict:
        with self.lock:
            with self.authority.session() as conn:
                if not conn.execute("SELECT 1 FROM connect_devices WHERE id=?", (device,)).fetchone():
                    raise ValueError("Registered device unavailable.")
            node = next((node for node, state in self.active.items() if state.device_id == device), None)
            if node:
                self._release(node, "Offline", "Founder disconnected device")
        return {"connected": False}

    def renew_device(self, device: str, *, reconnect: bool = False) -> dict:
        with self.lock:
            row = self.invites.renew(device, reconnect=reconnect)
            with self.authority.session(write=True) as conn:
                self.monitoring.event(conn, device, "Reconnect requested" if reconnect else "Authorization renewed")
            return row

    def release_slot(self, identifier: str) -> dict:
        with self.lock:
            row = self.invites.release(identifier)
            self._end_enrollment_session(identifier, "Founder released slot")
            return row

    def reinvite_device(self, identifier: str) -> str:
        with self.lock:
            secret = self.invites.reissue(identifier)
            self._end_enrollment_session(identifier, "Replacement invitation issued")
            return secret

    def _end_enrollment_session(self, identifier: str, reason: str) -> None:
        node = next((node for node, state in self.active.items() if state.device_id == identifier), None)
        if node:
            self._release(node, reason=reason)
        else:
            with self.authority.session(write=True) as conn:
                self.monitoring.event(conn, identifier, reason)

    def update_policy(self, device: str, duty: int, seconds: int) -> dict:
        with self.lock:
            row = self.invites.update_policy(device, duty, seconds)
            state = self.active.get(row["node"])
            if state and state.device_id == device and (state.policy.duty > row["duty"] or state.policy.seconds > row["seconds"]):
                self._release(row["node"], "Policy updated", "Session limits reduced")
            with self.authority.session(write=True) as conn:
                self.monitoring.event(conn, device, "Policy increase offered" if row["offered_policy"] else "Policy updated")
            return row

    def _slots(self, node: str) -> tuple[int, ...] | None:
        if not self.dynamic:
            return None
        ledger = self.authority.status(self.keys["admin"])
        if ledger["paused"]:
            return ()
        step = ledger["round"] + 1
        if step != self.round_sequence:
            self.round_sequence = step
            self.round_roster = tuple(self.active)
        roster = tuple(worker for worker in self.round_roster if worker in self.active)
        if not roster:
            self.round_roster = roster = tuple(self.active)
        if node not in roster:
            return ()
        preferred = WORKERS.index(node)
        return (preferred, 1 - preferred) if len(roster) == 1 else (preferred,)

    def snapshot(self, *, include_history: bool = False, history_device: str | None = None) -> dict:
        with self.lock:
            self._sweep()
            ledger = self.authority.status(self.keys["admin"])
            devices, rounds = self._records(ledger, include_history, history_device)
            owners = {row["node"]: row["id"] for row in devices if row["status"] in SLOT_OWNERS}
            return {
                "devices": devices,
                "slots": [{"node": node, "owner_id": owners.get(node)} for node in WORKERS],
                "round": ledger["round"],
                "rounds": self.config.rounds,
                "bytes": sum(ledger["traffic"].values()),
                "epoch": self.fence.epoch,
                "coordinator": ledger["coordinator"],
                "run": self.config.run_id,
                "workload": self.config.task,
                "parameters": self.decoder.config.lm.model.parameter_count if self.decoder else len(self.config.names),
                "unit": "tokens" if self.decoder else "samples",
                "model_identity": self.config.identity if self.decoder else None,
                "checkpoint": ledger["checkpoint_sha256"],
                "paused": ledger["paused"],
                "scheduler_version": 2 if self.dynamic else 1,
                "history": rounds,
                "native_package": self.package is not None,
                "local_decoder_worker": self.decoder is not None,
                "health": self.health,
                "training_complete": ledger["round"] >= self.config.rounds,
                "updated_at": time.time(),
                "monitoring_version": 1,
            }

    def _records(self, ledger: dict, include_history: bool, history_device: str | None) -> tuple[list[dict], list[dict]]:
        rows = self.invites.list()
        with self.authority.session() as conn:
            records = {row["id"]: dict(row) for row in conn.execute("SELECT * FROM connect_devices")}
            totals = contributions(conn, ledger["round"], self.fence.epoch)
            histories = {device: self.monitoring.history(conn, device) for device in records
                         if include_history or device == history_device}
            rounds = [dict(row) for row in conn.execute("""SELECT r.round,r.loss,r.count,r.checksum,t.committed,
                json_extract(r.gradient, '$.validation.loss') AS validation_loss,
                json_extract(r.gradient, '$.coordinator_ms') AS coordinator_ms
                FROM rounds r LEFT JOIN connect_round_times t USING(round) ORDER BY round""")]
        devices = []
        for row in rows:
            details = records.get(row["id"], {})
            counts = totals.get(row["id"], empty_contribution())
            state = self.active.get(row["node"])
            connected = bool(state and state.device_id == row["id"])
            status = {"pending": "Pending approval", "approved": details.get("last_state") or "Offline", "revoked": "Revoked",
                      "expired": "Expired", "issued": "Invitation issued", "cancelled": "Cancelled",
                      "released": "Slot released"}[row["status"]]
            if row["status"] == "approved" and details.get("paused"):
                status = "Paused"
            if connected:
                status = "Computing" if counts["assigned_round"] is not None else "Connected"
            hardware = details.get("telemetry")
            seen = details.get("last_seen")
            telemetry_at = details.get("telemetry_at")
            now = time.monotonic()
            devices.append({**row, "device_id": row["id"] if details else None,
                "connected": connected, "connection_state": status,
                "reinvite_eligible": bool(details) and row["status"] in REINVITABLE,
                "backend": state.backend if connected else counts.get("backend"),
                "founder_paused": bool(details.get("paused")), "last_heartbeat": seen,
                "uptime_seconds": now - state.started if connected else None,
                "session_remaining": max(0, state.deadline - now) if connected else None,
                "session_seconds": state.policy.seconds if connected else None,
                "session_duty": state.policy.duty if connected else None,
                "session_reason": details.get("end_reason") or
                ("Session time limit reached" if details.get("last_state") == "Session expired" else None),
                "connection_error": details.get("connection_error"),
                "telemetry_at": telemetry_at,
                "telemetry_stale": bool(hardware and (not connected or telemetry_at is None or
                                                     time.time() - telemetry_at > HEARTBEAT_SECONDS)),
                "upload": details.get("upload", 0), "download": details.get("download", 0),
                "duplicates": details.get("duplicate", 0), "rejected": details.get("rejected", 0),
                "contribution": counts, "hardware": json.loads(hardware) if hardware else None,
                **histories.get(row["id"], {})})
        return devices, rounds

    def report(self, device: str | None = None) -> dict:
        snapshot = self.snapshot(include_history=True)
        fields = ("device_id", "label", "mode", "workload", "backend", "contribution", "rejected", "duplicates",
                  "upload", "download", "sessions", "events", "latency")
        records = [{field: row[field] for field in fields} for row in snapshot["devices"]
                   if row["device_id"] and (device is None or row["device_id"] == device)]
        if device is not None and not records:
            raise KeyError
        totals = {field: sum(row["contribution"][field] for row in records)
                  for field in ("accepted", "committed", "pending", "uncommitted_previous", "samples", "compute_ms")}
        totals["rejected"] = sum(row["rejected"] for row in records)
        return {"schema": 1, **{field: snapshot[field] for field in
                ("run", "workload", "unit", "model_identity", "epoch", "round", "rounds", "checkpoint", "history",
                 "training_complete", "updated_at")},
                "device": device, "devices": records, "totals": totals,
                "traffic_bytes": sum(row["upload"] + row["download"] for row in records),
                "history_limit_per_device": HISTORY_LIMIT}

    def change(self, identifier: str, approve: bool) -> dict:
        with self.lock:
            row = self.invites.change(identifier, approve)
            if not approve:
                state = self.active.get(row["node"])
                if state and state.device_id == identifier:
                    self._release(row["node"], "Revoked", "Founder revoked access")
            with self.authority.session(write=True) as conn:
                if conn.execute("SELECT 1 FROM connect_devices WHERE id=?", (identifier,)).fetchone():
                    self.monitoring.event(conn, identifier, "Authorization approved" if approve else "Access revoked")
            return row

    def _heartbeat(self, device_id: str, telemetry: dict | None = None) -> None:
        with self.authority.session(write=True) as conn:
            now = time.time()
            conn.execute("""UPDATE connect_devices SET last_seen=?, telemetry=coalesce(?,telemetry),
                telemetry_at=coalesce(?,telemetry_at) WHERE id=?""",
                (now, canonical(telemetry).decode() if telemetry else None, now if telemetry else None, device_id))
            if telemetry and "rtt_ms" in telemetry:
                self.monitoring.latency(conn, device_id, now, telemetry["rtt_ms"])

    def browser_progress(self, device_id: str) -> dict:
        with self.authority.session() as conn:
            run = conn.execute("SELECT committed, paused, epoch FROM run").fetchone()
            device = conn.execute("SELECT paused,last_state,end_reason FROM connect_devices WHERE id=?",
                                  (device_id,)).fetchone()
            totals = contributions(conn, run["committed"], run["epoch"], device_id).get(device_id, empty_contribution())
        return {"round": run["committed"], "rounds": self.config.rounds, "paused": bool(run["paused"]),
                "device_paused": bool(device["paused"]), "health": self.health,
                "device_state": device["last_state"], "session_reason": device["end_reason"],
                "contribution": {**{field: totals[field] for field in
                                   ("samples", "accepted", "pending", "compute_ms", "assigned_round", "latest_accepted")},
                                 "completed_assignments": totals["accepted"], "committed_assignments": totals["committed"],
                                 "history": totals["history"][-20:]}}

    def _telemetry(self, payload: dict, row: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("Expected a device telemetry object.")
        limits = {"logical_cpus": (1, 4096), "ram_total_mib": (1, 2**24), "ram_available_mib": (0, 2**24),
                  "rtt_ms": (0, 30000), "cpu_percent": (0, 100), "gpu_percent": (0, 100),
                  "vram_total_mib": (1, 2**20), "vram_used_mib": (0, 2**20), "vram_available_mib": (0, 2**20),
                  "gpu_temperature_c": (0, 130)}
        browser_flags = {"web_worker", "webgpu", "webgpu_fallback", "webgpu_timestamps"}
        browser_labels = {"webgpu_vendor", "webgpu_architecture"}
        limits["webgpu_max_binding_bytes"] = (1, 2**40)
        allowed = {"logical_cpus", "rtt_ms", "estimated_memory_gib", "webgpu_max_binding_bytes",
                   *browser_flags, *browser_labels} if row["mode"] == "browser" else {
            *limits, "hostname", "cpu_model", "gpu_model",
        } - {"webgpu_max_binding_bytes"}
        if set(payload) - allowed:
            raise ValueError("Unsupported device telemetry.")
        result = {}
        for field, value in payload.items():
            if field in browser_flags:
                if type(value) is not bool:
                    raise ValueError("Expected a capability flag.")
                result[field] = value
            elif field == "estimated_memory_gib":
                if type(value) not in (int, float) or not 0.125 <= value <= 1024:
                    raise ValueError("Invalid browser memory estimate.")
                result[field] = value
            elif field in limits:
                result[field] = integer(value, *limits[field])
            else:
                result[field] = self._hardware_label(value)
        if result.get("ram_available_mib", 0) > result.get("ram_total_mib", 2**24):
            raise ValueError("Available RAM exceeds total RAM.")
        if max(result.get("vram_available_mib", 0), result.get("vram_used_mib", 0)) > result.get("vram_total_mib", 2**20):
            raise ValueError("Reported VRAM exceeds the device's total VRAM.")
        return {**result, "source": "browser-reported" if row["mode"] == "browser" else "native-reported"}

    @staticmethod
    def _hardware_label(value: object) -> str:
        if not isinstance(value, str) or not 1 <= len(value) <= 96 or not value.isprintable():
            raise ValueError("Invalid hardware label.")
        return value

    def record_traffic(self, token: str, audience: str, size_in: int, size_out: int) -> None:
        self.authority.traffic(self.fence, size_in, size_out)
        try:
            row = self.invites.device(token, audience, worker=True)
        except PermissionError:
            return
        with self.authority.session(write=True) as conn:
            conn.execute("UPDATE connect_devices SET upload=upload+?,download=download+? WHERE id=?",
                         (size_in, size_out, row["id"]))

    def worker(self, operation: str, token: str, audience: str, data: dict, chunk: bytes | None = None) -> dict | bytes:
        with self.lock:
            self._sweep()
            if operation not in (OPERATIONS | TENSOR_OPERATIONS | {"start", "stop"}) or set(data) != {"nonce", "payload"}:
                raise ValueError("Unsupported worker operation.")
            row = self.invites.device(token, audience, worker=True)
            nonce, payload = check_token(data["nonce"]), data["payload"]
            if not isinstance(payload, dict):
                raise ValueError("Invalid worker payload.")
            node = row["node"]
            device_id = row["id"]
            state = self.active.get(node)
            now = time.monotonic()
            if operation == "policy" and not payload:
                return {field: row[field] for field in ("duty", "seconds", "policy_version", "offered_policy", "enrolled_until")}
            if operation == "policy":
                raise ValueError("This operation has no payload.")
            if operation == "start":
                if self.health != "Ready":
                    raise Conflict(self.health)
                optional = {"telemetry", "workload", "extended_consent", "policy_version", "policy_consent", "capability"}
                if set(payload) - optional != {"mode", "duty", "seconds", "consent"} or (
                    payload["mode"] != row["mode"] or payload.get("workload", WORKLOAD) != self.config.task
                ):
                    raise ValueError("Select the approved compute backend.")
                capability = payload.get("capability")
                backend = None
                if self.decoder:
                    supported = ("browser_cpu",) if row["mode"] == "browser" else ("torch_cpu", "torch_cuda")
                    if not isinstance(capability, dict) or capability.get("backend") not in supported or capability != {
                        "backend": capability.get("backend"), "wire": WIRE, "architecture": "scratch_decoder_v1",
                        "representation": "F32",
                    }:
                        raise ValueError("This worker does not advertise the registered Transformer capability.")
                    backend = capability["backend"]
                elif capability is not None:
                    raise ValueError("Select the linear FP64 worker for this run.")
                telemetry = self._telemetry(payload.get("telemetry", {}), row)
                with self.authority.session() as conn:
                    paused = conn.execute("SELECT paused FROM connect_devices WHERE id=?", (device_id,)).fetchone()[0]
                if paused:
                    raise SessionConflict("Computation paused by the founder for this device.", "device_paused")
                browser = row["mode"] == "browser"
                policy = Policy(payload["duty"], payload["seconds"], browser=browser)
                version = payload.get("policy_version")
                if "policy_version" in payload and (type(version) is not int or version != row["policy_version"]):
                    raise EnrollmentDenied("The policy changed. Review the current session limits.", "policy_changed")
                accepting = payload.get("policy_consent") is True and row["offered_policy"] is not None
                if accepting and version != row["policy_version"]:
                    raise EnrollmentDenied("Review the current policy before approving it.", "policy_changed")
                limits = row["offered_policy"] if accepting else row
                if payload["consent"] is not True or policy.duty > limits["duty"] or policy.seconds > limits["seconds"]:
                    raise PermissionError("Compute consent and the approved policy are required.")
                if browser and policy.seconds > MAX_SESSION_SECONDS and payload.get("extended_consent") is not True:
                    raise PermissionError("Explicit consent for the longer browser session is required.")
                if state is not None:
                    if state.nonce != nonce or state.policy != policy or accepting or state.backend != backend:
                        raise Conflict("This slot is connected in another session.")
                else:
                    remaining = row["enrolled_until"] - time.time()
                    if remaining < policy.seconds:
                        raise EnrollmentDenied("Device approval ends before this session would finish. Choose a shorter duration.",
                                               "session_exceeds_approval")
                    registration = self._contact(node, "register", {
                        "pid": secrets.randbelow(2**32 - 1) + 1,
                        "device": "cuda" if backend == "torch_cuda" else "cpu", "task": self.config.task,
                        "schema_version": SCHEMA,
                    })
                    if accepting:
                        self.invites.accept_policy(device_id, version)
                    with self.authority.session(write=True) as conn:
                        if accepting:
                            self.monitoring.event(conn, device_id, "Participant approved policy increase")
                        session_id = self.monitoring.start(conn, device_id, policy.seconds, policy.duty, row["policy_version"])
                    state = Participation(nonce, now + policy.seconds, now, policy, registration,
                                          device_id, audience, now, session_id, backend=backend)
                    self.active[node] = state
                self._heartbeat(device_id, telemetry)
                return {**state.registration, "identity": self.config.identity, "policy_version": row["policy_version"],
                        "session_remaining": max(0, state.deadline - time.monotonic()),
                        **({"decoder": self.decoder.descriptor} if self.decoder else {})}
            if operation == "stop":
                if payload not in ({}, {"paused": True}, {"expired": True}, {"connection_lost": True}):
                    raise ValueError("Invalid disconnect message.")
                if state is not None and state.nonce == nonce and state.device_id == device_id:
                    if payload.get("expired"):
                        self._release(node, "Session expired", "Session time limit reached")
                    elif payload.get("paused"):
                        self._release(node, "Paused", "Participant paused")
                    elif payload.get("connection_lost"):
                        self._release(node, "Reconnecting", "Participant reported a connection error")
                    else:
                        self._release(node)
                return {}
            if state is None or state.nonce != nonce or state.device_id != device_id:
                with self.authority.session() as conn:
                    device = conn.execute("SELECT paused,last_state FROM connect_devices WHERE id=?", (device_id,)).fetchone()
                if device["paused"]:
                    raise SessionConflict("Computation paused by the founder for this device.", "device_paused")
                if state is None and device["last_state"] == "Session expired":
                    raise SessionConflict("Session time limit reached.", "session_expired")
                if state is None and device["last_state"] == "Policy updated":
                    raise SessionConflict("The founder reduced the session limits. Review them before resuming.", "policy_changed")
                if state is None and device["last_state"] == "Offline":
                    raise SessionConflict("The session was disconnected.", "session_inactive")
                raise SessionConflict("The coordinator no longer has this compute session.", "session_inactive")
            if operation == "claim" and payload:
                raise ValueError("This operation has no payload.")
            telemetry = self._telemetry(payload, row) if operation == "status" and payload else None
            state.heartbeat = now
            self._heartbeat(device_id, telemetry)
            if operation == "claim":
                if self.health != "Ready":
                    return {"job": None, "finished": False}
                if now < state.next_claim:
                    return {"job": None, "finished": False}
                state.next_claim = now + 0.25 * 100 / state.policy.duty
            try:
                if operation in TENSOR_OPERATIONS:
                    if not self.decoder:
                        raise ValueError("This run does not support tensor messages.")
                    result = self._tensor(node, state, operation, payload, chunk)
                    if isinstance(result, bytes):
                        return result
                elif self.decoder and operation in {"model", "submit"}:
                    raise ValueError("Use the registered tensor protocol.")
                else:
                    result = self._contact(node, operation, {} if telemetry else payload,
                                       claim_slots=self._slots(node) if operation == "claim" else None,
                                       connect_device=device_id)
            except (Conflict, ValueError, TypeError):
                if operation in {"submit", FINISH}:
                    with self.authority.session(write=True) as conn:
                        conn.execute("UPDATE connect_devices SET rejected=rejected+1 WHERE id=?", (device_id,))
                raise
            if result.get("duplicate"):
                with self.authority.session(write=True) as conn:
                    conn.execute("UPDATE connect_devices SET duplicate=duplicate+1 WHERE id=?", (device_id,))
            if self.decoder and operation == "claim" and result["job"]:
                if state.upload:
                    state.upload.close()
                    state.upload = None
                state.model = None
                result["job"] = self.decoder.assignment(result["job"])
            if operation == "status" and row["mode"] == "browser":
                result.update(self.browser_progress(device_id), session_remaining=max(0, state.deadline - time.monotonic()),
                              policy={field: row[field] for field in
                                      ("duty", "seconds", "policy_version", "offered_policy", "enrolled_until")})
            return result

    def _tensor(self, node: str, state: Participation, operation: str, payload: dict,
                chunk: bytes | None) -> dict | bytes:
        job = reference(payload)

        def contact(action: str, body: dict, **kwargs) -> dict:
            return self._contact(node, action, body, connect_device=state.device_id, **kwargs)

        if operation == DESCRIBE and payload == job:
            result = contact("tensor_model", job)
            artifact = Artifact(**result["artifact"])
            integer(artifact.size_bytes, 1, MAX_ARTIFACT)
            state.model = Download(result["path"], artifact, job)
            return asdict(artifact)
        if operation == DOWNLOAD and set(payload) == {*job, "offset"}:
            contact("tensor_access", job)
            if state.model is None or state.model.job != job:
                raise Conflict("Describe the assigned checkpoint before fetching its weights.")
            return state.model.read(payload["offset"])
        if operation in {BEGIN, FINISH}:
            submission = {key: value for key, value in payload.items() if key != "timing"}
            metrics = None
            if operation == FINISH:
                timing = payload.get("timing", {})
                if not isinstance(timing, dict) or set(timing) - {"transfer_ms", "serialize_ms"}:
                    raise ValueError("Unexpected worker timing fields.")
                metrics = {key: scalar(value, limit=60_000) for key, value in timing.items()}
                if any(value < 0 for value in metrics.values()):
                    raise ValueError("Worker timing cannot be negative.")
                metrics.update(backend=state.backend, version=job["version"])
            elif submission != payload:
                raise ValueError("Upload timing belongs to the finished transfer.")
            result = contact("tensor_submit", submission)
            if result.get("duplicate"):
                return result
            if operation == BEGIN:
                if state.upload:
                    state.upload.close()
                state.upload = Upload(submission, self.authority.root)
                return {"offset": 0}
            if state.upload is None or state.upload.submit != submission:
                raise Conflict("Begin the assigned gradient upload before publishing.")
            try:
                return contact("tensor_submit", submission, staged=state.upload.complete(), connect_metrics=metrics)
            finally:
                state.upload.close()
                state.upload = None
        if operation == UPLOAD and chunk is not None and set(payload) == {*job, "offset", "sha256"}:
            contact("tensor_access", job)
            if state.upload is None or reference(state.upload.submit) != job:
                raise Conflict("Gradient staging belongs to a different assignment.")
            return {"offset": state.upload.append(payload, chunk)}
        raise ValueError("Invalid tensor operation")


class WorkerServer(ThreadingHTTPServer):
    request_queue_size = 12
    daemon_threads = True

    def __init__(self, port: int, gate: Ingress | None = None, *, handler=None) -> None:
        self.gate = gate
        self.pilot: Pilot
        self.slots = threading.BoundedSemaphore(12)
        self.limits: dict[str, tuple[int, int]] = {}
        self.limit_lock = threading.Lock()
        super().__init__(("127.0.0.1", port), handler or WorkerHandler)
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
        except (ResourcePause, ResourceBudgetExceeded):
            self.pilot.health = "Coordinator is waiting for available memory."
        except (Conflict, OSError, ValueError, sqlite3.Error):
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
        gate = self.server.gate
        if gate and gate.accepts(self.headers):
            return "peer", gate.origin
        raise PermissionError("This device is outside the approved onboarding route.")

    def _body(self) -> tuple[dict, int]:
        raw = read_bounded(self.headers, self.rfile, MAX_MESSAGE, "application/json")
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
            gateway = self.server.gate if audience == "peer" else None
            expires = getattr(gateway, "expires", None)
            gateway_remaining = max(0, expires - time.monotonic()) if expires is not None else None
            if not writing and route == "info":
                return self._send(200, canonical({"inviter": pilot.inviter, "protocol": VERSION, "workload": pilot.config.task,
                                                  "monitoring_version": 1,
                                                  "gateway_remaining": gateway_remaining}))
            if not writing or self.headers.get_all("Origin", []) != [origin]:
                raise PermissionError("Request origin is outside Connect.")
            chunk = None
            if route == "worker/" + UPLOAD:
                frame = read_bounded(self.headers, self.rfile, MAX_MESSAGE, MIME)
                body, chunk = unpack(frame)
                size = len(frame)
            else:
                body, size = self._body()
            auth = self.headers.get_all("Authorization", [])
            token = auth[0].removeprefix("Bearer ") if len(auth) == 1 and auth[0].startswith("Bearer ") else ""
            if route == "native":
                row = pilot.invites.device(token, audience)
                if row["status"] != "approved" or row["mode"] != "native" or pilot.package is None:
                    raise PermissionError("An approved native invitation and worker package are required.")
                return self._send(200, pilot.package.bytes, "application/octet-stream")
            result = self._dispatch(route, body, token, audience, chunk)
            if route in {"device", "worker/start", "worker/status"}:
                result["gateway_remaining"] = gateway_remaining
            raw = result if isinstance(result, bytes) else canonical(result)
            if route.startswith("worker/"):
                pilot.record_traffic(token, audience, size, len(raw))
            self._send(200, raw, MIME if isinstance(result, bytes) else "application/json")
        except (ConnectionError, TimeoutError):
            pass
        except KeyError:
            self._send(404, canonical({"error": "Connect endpoint unavailable."}))
        except EnrollmentDenied as exc:
            self._send(403, canonical({"error": str(exc), "code": exc.code}))
        except PermissionError as exc:
            self._send(403, canonical({"error": str(exc)}))
        except SessionConflict as exc:
            self._send(409, canonical({"error": str(exc), "code": exc.code}))
        except Conflict as exc:
            self._send(409, canonical({"error": str(exc)}))
        except sqlite3.IntegrityError:
            self._send(409, canonical({"error": "Enrollment identity is already in use."}))
        except (ValueError, TypeError, RecursionError):
            self._send(400, canonical({"error": "Connect rejected the message or its resource bounds."}))
        except (sqlite3.Error, OSError, RuntimeError):
            self._send(503, canonical({"error": "The pilot coordinator is temporarily unavailable."}))

    def _dispatch(self, route: str, data: dict, token: str, audience: str, chunk: bytes | None = None) -> dict | bytes:
        pilot = self.server.pilot
        invites = pilot.invites
        with pilot.lock:
            if audience == "peer" and self._audience()[0] != "peer":
                raise PermissionError("The approved onboarding route is unavailable.")
            if route == "redeem" and set(data) in ({"invitation", "device"}, {"invitation", "device", "name", "consent"}):
                needs_consent = "name" in data or (
                    audience == "peer" and getattr(self.server.gate, "require_enrollment_consent", False)
                )
                if needs_consent and (data.get("consent") is not True or data.get("name") is None):
                    raise PermissionError("Device registration consent is required.")
                return invites.redeem(data["invitation"], data["device"], audience, data.get("name"),
                                      consent=data.get("consent") is True)
            if route == "activate" and (not pilot.decoder or audience == "local") and set(data) == {"code", "worker"}:
                row = invites.activate(data["code"], data["worker"], audience)
                pilot._release(row["node"])
                return row
            if route == "device" and not data:
                row = invites.device(token, audience)
                progress = pilot.browser_progress(row["id"]) if row["status"] == "approved" and row["mode"] == "browser" else None
                return {**row, "progress": progress, "local_decoder_worker": bool(pilot.decoder and audience == "local"
                                                                               and row["mode"] == "native"),
                        "native_package": {"bytes": len(pilot.package.bytes), "sha256": pilot.package.digest}
                        if pilot.package else None}
            if route == "pair" and not data and (pilot.package or (pilot.decoder and audience == "local")):
                return {"code": invites.pair(token, audience)}
            if route.startswith("worker/"):
                return pilot.worker(route.removeprefix("worker/"), token, audience, data, chunk)
            raise KeyError
