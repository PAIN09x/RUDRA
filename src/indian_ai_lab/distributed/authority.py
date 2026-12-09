"""Single-machine SQLite authority for leases, fencing and committed rounds."""

from __future__ import annotations

import hmac
import json
import os
import secrets
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from indian_ai_lab.data_factory.config import canonical, digest, identifier, is_hash, sha256
from indian_ai_lab.distributed.artifacts import (
    copy_generation,
    decode,
    publish,
    publish_generation,
    read,
    verified_pair,
)
from indian_ai_lab.distributed.training import (
    AGGREGATION,
    DECODER_TASK,
    SCHEMA,
    Contribution,
    RunConfig,
    integer,
    optimizer_step,
)
from indian_ai_lab.utils.validation import atomic_write_json

if TYPE_CHECKING:
    from indian_ai_lab.distributed.decoder_run import DecoderRun

HOSTS = ("host_a", "host_b")
WORKERS = ("worker_a", "worker_b")
CANONICAL_WORKERS = (*WORKERS, "worker_c", "worker_d", "worker_e")

DDL = """
CREATE TABLE run (
    singleton INTEGER PRIMARY KEY CHECK(singleton = 1), config TEXT NOT NULL,
    host TEXT NOT NULL, epoch INTEGER NOT NULL, instance TEXT NOT NULL, port INTEGER,
    committed INTEGER NOT NULL, checksum TEXT NOT NULL, bytes INTEGER NOT NULL,
    paused INTEGER NOT NULL, stopped INTEGER NOT NULL
);
CREATE TABLE members (node TEXT PRIMARY KEY, role TEXT NOT NULL, credential_hash TEXT NOT NULL);
CREATE TABLE workers (node TEXT PRIMARY KEY REFERENCES members(node), pid INTEGER NOT NULL,
    device TEXT NOT NULL, task TEXT NOT NULL, schema_version INTEGER NOT NULL,
    last_seen REAL NOT NULL, connected INTEGER NOT NULL, epoch INTEGER NOT NULL);
CREATE TABLE jobs (
    round INTEGER NOT NULL, epoch INTEGER NOT NULL, slot INTEGER NOT NULL, node TEXT NOT NULL,
    attempt INTEGER NOT NULL, expiry REAL NOT NULL, start_after_ns INTEGER NOT NULL,
    update_id TEXT UNIQUE, request_hash TEXT, result TEXT,
    PRIMARY KEY (round, epoch, slot)
);
CREATE TABLE rounds (
    round INTEGER PRIMARY KEY, epoch INTEGER NOT NULL, host TEXT NOT NULL, checksum TEXT NOT NULL,
    bytes INTEGER NOT NULL, loss REAL NOT NULL, count INTEGER NOT NULL, gradient TEXT NOT NULL
);
CREATE TABLE transfers (epoch INTEGER PRIMARY KEY, target TEXT NOT NULL, fingerprint TEXT NOT NULL, manifest TEXT NOT NULL);
CREATE TABLE events (sequence INTEGER PRIMARY KEY, kind TEXT NOT NULL, payload TEXT NOT NULL);
CREATE TABLE traffic (singleton INTEGER PRIMARY KEY, request_bytes INTEGER NOT NULL, response_bytes INTEGER NOT NULL);
CREATE TABLE private_enrollment (
    node TEXT PRIMARY KEY REFERENCES members(node), peer TEXT NOT NULL, invitation_hash TEXT,
    expires REAL NOT NULL, enrolled INTEGER NOT NULL CHECK(enrolled IN (0, 1))
);
"""


class Conflict(ValueError):
    """An operation refers to authority or assigned work that has advanced."""


@dataclass(frozen=True)
class Fence:
    host: str
    token: str
    epoch: int
    instance: str


def _encoded(value: Any) -> str:
    return canonical(value).decode("utf-8")


def _row(conn: sqlite3.Connection) -> sqlite3.Row:
    result = conn.execute("SELECT * FROM run WHERE singleton = 1").fetchone()
    if result is None:
        raise sqlite3.DatabaseError("Authority has no run")
    return result


def _event(conn: sqlite3.Connection, kind: str, **payload: Any) -> None:
    conn.execute("INSERT INTO events(kind, payload) VALUES (?, ?)", (kind, _encoded(payload)))


def _auth(conn: sqlite3.Connection, node: str, token: str, role: str) -> None:
    item = conn.execute("SELECT role, credential_hash FROM members WHERE node = ?", (node,)).fetchone()
    if item is None or item["role"] != role or not is_hash(token) or not hmac.compare_digest(
        item["credential_hash"], sha256(token.encode("ascii")),
    ):
        raise PermissionError("Unauthorized node or operation")


def _fence(conn: sqlite3.Connection, authority: Fence) -> sqlite3.Row:
    _auth(conn, authority.host, authority.token, "host")
    run = _row(conn)
    if (run["host"], run["epoch"], run["instance"]) != (authority.host, authority.epoch, authority.instance):
        raise Conflict("Stale coordinator epoch or process instance")
    if run["stopped"]:
        raise Conflict("Run was stopped")
    return run


def _ledger(conn: sqlite3.Connection) -> str:
    """Pin every authoritative round and its applied slot identities in order."""
    import hashlib

    fingerprint = hashlib.sha256()
    for row in conn.execute("""
        SELECT rounds.round, rounds.epoch, rounds.checksum, jobs.slot, jobs.update_id, jobs.request_hash
        FROM rounds JOIN jobs USING (round, epoch) ORDER BY rounds.round, jobs.slot
    """):
        fingerprint.update(canonical(list(row)) + b"\n")
    return fingerprint.hexdigest()


class Authority:
    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self.database = self.root / "authority.sqlite3"

    @classmethod
    def create(cls, root: Path, config: RunConfig | DecoderRun) -> tuple[Authority, dict[str, str]]:
        root.mkdir(parents=True, exist_ok=False)
        authority = cls(root)
        canonical = config.task == DECODER_TASK and config.is_canonical
        workers = CANONICAL_WORKERS if canonical else WORKERS
        credentials = {node: secrets.token_hex(32) for node in ("admin", *HOSTS, *workers)}
        if config.task == DECODER_TASK:
            checksum, size = config.runtime(root).publish(authority.root, HOSTS[0], 1, 0, 0)
            atomic_write_json(authority.root / "decoder_worker_config.json", config.settings)
        else:
            checksum, size = publish_generation(authority.root, HOSTS[0], config, config.initial_state(), 1)
        conn = sqlite3.connect(authority.database)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=FULL")
            conn.executescript(DDL)
            with conn:
                if canonical:
                    conn.execute("CREATE TABLE canonical_membership (node TEXT PRIMARY KEY REFERENCES members(node),"
                                 " first_round INTEGER NOT NULL)")
                conn.execute("INSERT INTO run VALUES (1, ?, ?, 1, '', NULL, 0, ?, ?, 0, 0)",
                             (_encoded(config.settings), HOSTS[0], checksum, size))
                conn.executemany("INSERT INTO members VALUES (?, ?, ?)", (
                    (node, "admin" if node == "admin" else "host" if node in HOSTS else "worker",
                     sha256(token.encode("ascii"))) for node, token in credentials.items()
                ))
                conn.execute("INSERT INTO traffic VALUES (1, 0, 0)")
        finally:
            conn.close()
        # Launcher credentials are local and separate from the portable artifacts.
        atomic_write_json(authority.root / "local_credentials.json", credentials)
        return authority, credentials

    @contextmanager
    def session(self, *, write: bool = False) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(f"{self.database.as_uri()}?mode=rw", uri=True, timeout=2, isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys=ON")
            conn.execute("PRAGMA synchronous=FULL")
            conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
            yield conn
            conn.commit()
        except BaseException:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def _config(run: sqlite3.Row) -> RunConfig | DecoderRun:
        raw = json.loads(run["config"])
        if raw.get("task") == DECODER_TASK:
            from indian_ai_lab.distributed.decoder_run import DecoderRun

            return DecoderRun.parse(raw)
        return RunConfig(**raw)

    def config(self) -> RunConfig | DecoderRun:
        with self.session() as conn:
            return self._config(_row(conn))

    def _current(self, run: sqlite3.Row, *, host: str | None = None) -> tuple[bytes | Path, dict[str, Any]]:
        config = self._config(run)
        host = host or run["host"]
        if config.task == DECODER_TASK:
            from indian_ai_lab.distributed.decoder_run import checkpoint

            path, verified = checkpoint(self.root, host, config, run["committed"], run["checksum"], run["bytes"])
            return path, {**verified, "committed_epoch": verified["epoch"]}
        return verified_pair(self.root, host, config,
                             run["committed"], run["checksum"], run["bytes"])

    @staticmethod
    def _activation(conn: sqlite3.Connection, host: str, token: str) -> tuple[sqlite3.Row, sqlite3.Row | None]:
        _auth(conn, host, token, "host")
        run = _row(conn)
        if run["stopped"]:
            raise Conflict("Run was stopped")
        ticket = conn.execute("SELECT * FROM transfers WHERE epoch = ?", (run["epoch"],)).fetchone()
        if run["host"] != host and (ticket is None or ticket["target"] != host or not run["paused"]):
            raise PermissionError("Target has no authorized transfer")
        return run, ticket

    def coordinator_task(self, host: str, token: str) -> str:
        """Reject stale coordinator restarts before importing a compute runtime."""
        with self.session() as conn:
            run, _ = self._activation(conn, host, token)
            return json.loads(run["config"]).get("task", "linear_fp64")

    def activate(self, host: str, token: str, port: int) -> Fence:
        """Start/restart the authorized host, or verify and consume a transfer ticket."""
        integer(port, 1, 65535)
        instance = secrets.token_hex(16)
        with self.session() as conn:
            run, ticket = self._activation(conn, host, token)
            previous_epoch = run["epoch"]
            config = self._config(run)
            if run["host"] == host:
                self._current(run)
        if run["host"] != host:
            path = self.root / "migration" / f"epoch_{previous_epoch:04d}.json"
            manifest = decode(read(path))
            if manifest != json.loads(ticket["manifest"]) or digest(manifest) != ticket["fingerprint"]:
                raise ValueError("Migration manifest failed integrity verification")
            if config.task == DECODER_TASK:
                from indian_ai_lab.distributed.decoder_run import replicate

                replicate(self.root, run["host"], host, config, run["committed"], run["checksum"], run["bytes"])
            else:
                copy_generation(self.root, run["host"], host, config, run["committed"], run["checksum"], run["bytes"])
        with self.session(write=True) as conn:
            _auth(conn, host, token, "host")
            current = _row(conn)
            if current["epoch"] != previous_epoch or current["stopped"] or current["host"] != run["host"]:
                raise Conflict("Authority changed while the coordinator was preparing")
            epoch = previous_epoch
            if current["host"] != host:
                grant = conn.execute("SELECT * FROM transfers WHERE epoch = ?", (epoch,)).fetchone()
                if (grant is None or grant["target"] != host or not current["paused"]
                        or digest(manifest) != grant["fingerprint"] or manifest["ledger_sha256"] != _ledger(conn)
                        or (current["committed"], current["checksum"], current["bytes"]) !=
                        (manifest["committed_round"], manifest["checkpoint_sha256"], manifest["checkpoint_bytes"])):
                    raise Conflict("Transfer authorization or durable ledger has changed")
                self._current(current, host=host)
                epoch += 1
                _event(conn, "transferred", source=current["host"], target=host, epoch=epoch,
                       committed_round=current["committed"], pid=os.getpid(), checkpoint_bytes=current["bytes"])
                conn.execute("UPDATE run SET paused = 0")
            else:
                self._current(current)
            _event(conn, "coordinator_online", host=host, epoch=epoch, pid=os.getpid(), round=current["committed"])
            conn.execute("UPDATE run SET host = ?, epoch = ?, instance = ?, port = ?", (host, epoch, instance, port))
        self.publish_endpoint(Fence(host, token, epoch, instance))
        return Fence(host, token, epoch, instance)

    def publish_endpoint(self, fence: Fence) -> None:
        with self.session(write=True) as conn:
            run = _fence(conn, fence)
            atomic_write_json(self.root / "endpoint.json", {"port": run["port"], "epoch": run["epoch"], "stopped": False})

    def prepare(self, token: str, target: str, *, trigger: str = "planned",
                expected_epoch: int | None = None, expected_round: int | None = None) -> dict[str, Any]:
        identifier(target)
        if trigger not in {"planned", "simulated_thermal_warning"}:
            raise ValueError("Unknown transfer trigger")
        with self.session(write=True) as conn:
            _auth(conn, "admin", token, "admin")
            run = _row(conn)
            if (expected_epoch is not None and run["epoch"] != expected_epoch) or (
                expected_round is not None and run["committed"] != expected_round
            ):
                raise Conflict("The committed boundary changed. Refresh the cluster and confirm again.")
            pending = conn.execute("SELECT 1 FROM transfers WHERE epoch=?", (run["epoch"],)).fetchone()
            if (target not in HOSTS or target == run["host"] or run["stopped"] or pending is not None
                    or run["committed"] == 0 or run["port"] is None):
                raise Conflict("Transfer requires an active committed boundary and an eligible standby")
            _, checkpoint = self._current(run)
            config = self._config(run)
            canonical_run = config.task == DECODER_TASK and config.is_canonical
            strategy = config.execution if config.task == DECODER_TASK else AGGREGATION.strategy_id
            applied = conn.execute("SELECT count(*) FROM rounds JOIN jobs USING (round, epoch)").fetchone()[0]
            manifest = {
                "schema_version": SCHEMA, "identity": config.identity, "membership_version": 2 if canonical_run else 1,
                "source": run["host"], "target": target, "epoch": run["epoch"], "committed_round": run["committed"],
                "model_version": run["committed"], "checkpoint_sha256": run["checksum"], "checkpoint_bytes": run["bytes"],
                "checkpoint_committed_epoch": checkpoint["committed_epoch"], "ledger_sha256": _ledger(conn),
                "applied_count": applied, "aggregation": strategy,
            }
            publish(self.root / "migration" / f"epoch_{run['epoch']:04d}.json", canonical(manifest))
            conn.execute("INSERT INTO transfers VALUES (?, ?, ?, ?)",
                         (run["epoch"], target, digest(manifest), _encoded(manifest)))
            unfinished = conn.execute("SELECT count(*) FROM jobs WHERE round = ? AND epoch = ?",
                                      (run["committed"] + 1, run["epoch"])).fetchone()[0]
            conn.execute("UPDATE run SET paused = 1")
            _event(conn, "quiesced", target=target, round=run["committed"], trigger=trigger, aborted_assignments=unfinished)
            return manifest

    def pause(self, token: str, paused: bool) -> None:
        with self.session(write=True) as conn:
            _auth(conn, "admin", token, "admin")
            run = _row(conn)
            transfer = conn.execute("SELECT 1 FROM transfers WHERE epoch=?", (run["epoch"],)).fetchone()
            if run["stopped"] or transfer is not None:
                raise Conflict("Scheduling is controlled by the active transfer or stop")
            conn.execute("UPDATE run SET paused=?", (int(paused),))
            _event(conn, "scheduling_paused" if paused else "scheduling_resumed", round=run["committed"])

    def stop(self, token: str) -> None:
        with self.session(write=True) as conn:
            _auth(conn, "admin", token, "admin")
            if _row(conn)["stopped"]:
                return
            conn.execute("UPDATE run SET paused = 1, stopped = 1")
            conn.execute("UPDATE workers SET connected = 0")
            _event(conn, "stopped")
            atomic_write_json(self.root / "endpoint.json", {"port": 0, "epoch": _row(conn)["epoch"], "stopped": True})

    def record_restart(self, token: str, node: str, exit_code: int) -> None:
        with self.session(write=True) as conn:
            _auth(conn, "admin", token, "admin")
            _event(conn, "process_restart", node=node, exit_code=exit_code, round=_row(conn)["committed"])

    def invite(self, admin: str, node: str, peer: str, seconds: int) -> str:
        from indian_ai_lab.distributed.private_network import overlay_address

        overlay_address(peer)
        integer(seconds, 30, 3600)
        if node not in WORKERS:
            raise ValueError("Select an approved worker slot")
        invitation = secrets.token_hex(32)
        with self.session(write=True) as conn:
            _auth(conn, "admin", admin, "admin")
            conn.execute("INSERT OR REPLACE INTO private_enrollment VALUES (?, ?, ?, ?, 0)",
                         (node, peer, sha256(invitation.encode("ascii")), time.time() + seconds))
            conn.execute("UPDATE workers SET connected=0 WHERE node=?", (node,))
            _event(conn, "worker_invited", worker=node)
        return invitation

    def enroll(self, fence: Fence, node: str, invitation: str, peer: str) -> str:
        credential = secrets.token_hex(32)
        with self.session(write=True) as conn:
            run = _fence(conn, fence)
            row = conn.execute("SELECT * FROM private_enrollment WHERE node = ?", (node,)).fetchone()
            if (row is None or row["peer"] != peer or row["enrolled"] or row["expires"] <= time.time()
                    or not is_hash(invitation)
                    or not hmac.compare_digest(row["invitation_hash"], sha256(invitation.encode("ascii")))):
                raise PermissionError("Invitation expired or unavailable")
            conn.execute("UPDATE members SET credential_hash=? WHERE node=? AND role='worker'",
                         (sha256(credential.encode("ascii")), node))
            conn.execute("UPDATE private_enrollment SET invitation_hash=NULL, enrolled=1 WHERE node=?", (node,))
            _event(conn, "worker_enrolled", worker=node, epoch=run["epoch"])
        return credential

    def revoke(self, admin: str, node: str) -> None:
        with self.session(write=True) as conn:
            _auth(conn, "admin", admin, "admin")
            if node not in WORKERS:
                raise ValueError("Select an approved worker slot")
            conn.execute("DELETE FROM private_enrollment WHERE node=?", (node,))
            conn.execute("UPDATE members SET credential_hash=? WHERE node=? AND role='worker'",
                         (sha256(secrets.token_bytes(32)), node))
            conn.execute("UPDATE workers SET connected=0 WHERE node=?", (node,))
            _event(conn, "worker_revoked", worker=node)

    def contact(self, fence: Fence, node: str, token: str, action: str, payload: dict[str, Any],
                *, staged: Path | None = None, peer: str | None = None, remote: bool = False,
                claim_slots: tuple[int, ...] | None = None, connect_device: str | None = None,
                connect_metrics: dict | None = None) -> dict[str, Any]:
        with self.session(write=True) as conn:
            _auth(conn, node, token, "worker")
            run = _fence(conn, fence)
            if peer is not None and conn.execute(
                "SELECT 1 FROM private_enrollment WHERE node=? AND peer=? AND enrolled=1", (node, peer),
            ).fetchone() is None:
                raise PermissionError("Worker is not enrolled from this peer")
            config = self._config(run)
            canonical = config.task == DECODER_TASK and config.is_canonical
            if canonical and (remote or peer is not None):
                raise PermissionError("Canonical decoder execution is restricted to local workers")
            if action == "register":
                devices = {"cpu", "cuda"} if canonical or (remote and config.task == DECODER_TASK) else {"cpu"}
                if set(payload) != {"pid", "device", "task", "schema_version"} or payload["device"] not in devices:
                    raise ValueError("Worker capabilities are incompatible")
                integer(payload["schema_version"], SCHEMA, SCHEMA)
                pid = integer(payload["pid"], 1, 2**32 - 1)
                if payload["task"] != config.task:
                    raise ValueError("Worker does not support the registered workload")
                conn.execute("INSERT OR REPLACE INTO workers VALUES (?, ?, ?, ?, ?, ?, 1, ?)",
                             (node, pid, payload["device"], config.task, SCHEMA, time.time(), run["epoch"]))
                if canonical:
                    step = run["committed"] + 1
                    started = conn.execute("SELECT 1 FROM jobs WHERE round=? AND epoch=? LIMIT 1",
                                           (step, run["epoch"])).fetchone() is not None
                    conn.execute("INSERT OR IGNORE INTO canonical_membership VALUES (?,?)", (node, step + started))
                _event(conn, "worker_registered", worker=node, pid=pid, device=payload["device"], epoch=fence.epoch)
                result = {"identity": config.identity} if config.task == DECODER_TASK else {"config": config.settings}
                return {"epoch": fence.epoch, **result}
            worker = conn.execute("SELECT * FROM workers WHERE node = ?", (node,)).fetchone()
            if worker is None or not worker["connected"] or worker["epoch"] != run["epoch"]:
                raise Conflict("Worker must register with the current authority")
            conn.execute("UPDATE workers SET last_seen = ? WHERE node = ?", (time.time(), node))
            if action == "disconnect":
                conn.execute("UPDATE workers SET connected = 0 WHERE node = ?", (node,))
                if remote or canonical:
                    conn.execute("UPDATE jobs SET expiry=0 WHERE node=? AND epoch=? AND update_id IS NULL",
                                 (node, run["epoch"]))
                _event(conn, "worker_disconnected", worker=node)
                return {}
            if action == "status":
                return {"paused": bool(run["paused"]), "round": run["committed"], "epoch": run["epoch"]}
            if action == "claim":
                result = self._claim(conn, run, config, node, private=peer is not None or remote, slots=claim_slots)
                if connect_device and (job := result["job"]):
                    conn.execute("INSERT INTO connect_jobs VALUES (?,?,?,?,?,?)",
                                 (job["round"], job["epoch"], job["slot"], job["attempt"], connect_device, time.time()))
                return result
            if action in {"model", "submit", "tensor_model", "tensor_submit", "tensor_access"}:
                if connect_device and not conn.execute("""SELECT 1 FROM connect_jobs
                    WHERE round=? AND epoch=? AND slot=? AND attempt=? AND device=?""",
                    (*(payload.get(key) for key in ("round", "epoch", "slot", "attempt")), connect_device),
                ).fetchone():
                    raise Conflict("Assignment belongs to a different enrollment or epoch")
                return self._work(conn, run, config, node, action, payload, staged, connect_metrics)
            raise ValueError("Unsupported protocol operation")

    def _claim(
        self, conn: sqlite3.Connection, run: sqlite3.Row, config: RunConfig | DecoderRun, node: str,
        *, private: bool = False, slots: tuple[int, ...] | None = None,
    ) -> dict[str, Any]:
        step = run["committed"] + 1
        if run["paused"] or step > config.rounds:
            return {"job": None, "finished": step > config.rounds}
        now = time.time()
        canonical = config.task == DECODER_TASK and config.is_canonical
        if canonical:
            if conn.execute("SELECT first_round FROM canonical_membership WHERE node=?", (node,)).fetchone()[0] > step:
                return {"job": None, "finished": False}
            size = len(config.ranges(step))
            candidates = tuple((CANONICAL_WORKERS.index(node) + offset) % size for offset in range(size))
        else:
            candidates = (WORKERS.index(node),) if slots is None else slots
        if slots is not None and (config.task not in {"linear_fp64", DECODER_TASK} or not private
                                  or any(slot not in (0, 1) for slot in slots)):
            raise ValueError("Flexible slots require a supported Connect workload")
        jobs = {job["slot"]: job for job in conn.execute("SELECT * FROM jobs WHERE round=? AND epoch=?",
                                                       (step, run["epoch"]))}
        available = [slot for slot in candidates if slot not in jobs or
                     (jobs[slot]["update_id"] is None and jobs[slot]["expiry"] <= now)]
        if not available or ((canonical or slots is not None) and any(
            job["node"] == node and job["update_id"] is None and job["expiry"] > now for job in jobs.values()
        )):
            return {"job": None, "finished": False}
        slot = available[0]
        job = jobs.get(slot)
        attempt = 1 if job is None else job["attempt"] + 1
        if attempt > 8:
            conn.execute("UPDATE run SET paused = 1")
            _event(conn, "lease_retries_exhausted", worker=node, round=step)
            return {"job": None, "finished": False}
        start_after = conn.execute("SELECT min(start_after_ns) FROM jobs WHERE round = ? AND epoch = ?",
                                   (step, run["epoch"])).fetchone()[0] or time.time_ns() + 50_000_000
        if job is not None:
            _event(conn, "lease_reissued", worker=node, round=step, attempt=attempt)
        lease_seconds = 50 if config.task == DECODER_TASK else 15 if private else {
            "torch_mlp_fp32": 12.0,
        }.get(config.task, 0.8)
        conn.execute("INSERT OR REPLACE INTO jobs VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL)",
                     (step, run["epoch"], slot, node, attempt, now + lease_seconds, start_after))
        start, count = config.ranges(step)[slot]
        if config.task == DECODER_TASK:
            count = config.count(step, slot)
        _event(conn, "job_assigned", worker=node, round=step, epoch=run["epoch"], attempt=attempt, start=start, count=count)
        return {"job": {"round": step, "epoch": run["epoch"], "version": run["committed"], "slot": slot,
                        "attempt": attempt, "start": start, "count": count, "start_after_ns": start_after,
                        "checkpoint_sha256": run["checksum"], "checkpoint_bytes": run["bytes"]}}

    def _work(
        self, conn: sqlite3.Connection, run: sqlite3.Row, config: RunConfig | DecoderRun, node: str,
        action: str, payload: dict[str, Any], staged: Path | None, connect_metrics: dict | None,
    ) -> dict[str, Any]:
        job_fields = {"round", "epoch", "version", "slot", "attempt"}
        update_fields = {"names", "count", "gradient_sum", "loss_sum", "start_ns", "end_ns"}
        binary = config.task == DECODER_TASK
        if action.startswith("tensor_") != binary:
            raise ValueError("Requested operation is incompatible with the workload")
        if binary:
            job_fields |= {"checkpoint_sha256", "identity"}
            update_fields = (update_fields - {"names", "gradient_sum"}) | {"artifact"}
        submitting = action in {"submit", "tensor_submit"}
        if set(payload) != (job_fields | update_fields if submitting else job_fields):
            raise ValueError("Unexpected job message fields")
        integer(payload["epoch"], 1, 2**63 - 1)
        if payload["epoch"] != run["epoch"]:
            raise Conflict("Stale leadership epoch")
        step = integer(payload["round"], 1, config.rounds)
        slot = integer(payload["slot"], 0, len(config.ranges(step)) - 1)
        attempt = integer(payload["attempt"], 1, 8)
        job = conn.execute("SELECT * FROM jobs WHERE round = ? AND epoch = ? AND slot = ?",
                           (step, run["epoch"], slot)).fetchone()
        if job is None or job["node"] != node or job["attempt"] != attempt:
            raise Conflict("Unknown assignment or stale job attempt")
        integer(payload["version"], step - 1, step - 1)
        request_hash = digest(payload)
        if submitting and job["update_id"] is not None:
            if job["request_hash"] != request_hash:
                raise Conflict("A different update has already been accepted for this job")
            _event(conn, "duplicate_acknowledged", worker=node, round=step)
            return {"update_id": job["update_id"], "duplicate": True}
        if run["paused"] or step != run["committed"] + 1 or job["expiry"] <= time.time():
            raise Conflict("Job expired or model version is no longer active")
        if binary and (payload["checkpoint_sha256"] != run["checksum"] or payload["identity"] != config.identity):
            raise Conflict("Decoder identity or checkpoint version differs from the assignment")
        if action == "tensor_access":
            return {}
        if action == "model":
            raw, _ = self._current(run)
            return {"checkpoint": raw.decode("utf-8")}
        if action == "tensor_model":
            path, checkpoint = self._current(run)
            metadata = checkpoint["manifest"]["files"]["model.safetensors"]
            return {"path": path / "model.safetensors", "artifact": metadata}
        start_ns = integer(payload["start_ns"], 1, 2**63 - 1)
        end_ns = integer(payload["end_ns"], start_ns, 2**63 - 1)
        if binary:
            from indian_ai_lab.distributed.binary_transport import Artifact
            from indian_ai_lab.distributed.decoder_run import (
                inspect_tensors,
                parameter_layout,
                store_gradient,
            )
            from indian_ai_lab.distributed.training import scalar

            count = integer(payload["count"], config.count(step, slot), config.count(step, slot))
            loss = scalar(payload["loss_sum"], limit=1e8)
            if loss < 0:
                raise ValueError("Cross-entropy sum cannot be negative")
            receipt = Artifact(**payload["artifact"])
            if not config.lm.estimate()["gradient_bytes"] <= receipt.size_bytes <= (
                config.lm.estimate()["gradient_bytes"] + 64 * 1024
            ):
                raise ValueError("Gradient byte count differs from the assigned parameter layout")
            if staged is None:
                return {"upload": True}
            inspect_tensors(staged, parameter_layout(config.lm.model))
            artifact = store_gradient(self.root, staged)
            if artifact != payload["artifact"]:
                raise ValueError("Staged gradient receipt mismatch")
            data = {"artifact": artifact, "count": count, "loss_sum": loss, "start_ns": start_ns, "end_ns": end_ns}
            if config.is_canonical:
                data["window"] = config.ranges(step)[slot][0]
            if connect_metrics is not None:
                data["connect"] = connect_metrics
        else:
            _, count = config.ranges(step)[slot]
            item = Contribution.parse(payload, config, count)
            data = {"gradient_sum": item.gradient_sum, "loss_sum": item.loss_sum, "count": item.count,
                    "start_ns": start_ns, "end_ns": end_ns}
        update_id = digest([config.run_id, step, run["epoch"], slot, attempt, request_hash])
        conn.execute("UPDATE jobs SET update_id = ?, request_hash = ?, result = ? WHERE round = ? AND epoch = ? AND slot = ?",
                     (update_id, request_hash, _encoded(data), step, run["epoch"], slot))
        return {"update_id": update_id, "duplicate": False}

    def advance(self, fence: Fence, *, halt_at: int, crash: str = "", connect_tracking: bool = False) -> bool:
        with self.session(write=True) as conn:
            run = _fence(conn, fence)
            config = self._config(run)
            step = run["committed"] + 1
            if run["paused"] or step > min(config.rounds, halt_at):
                return False
            jobs = conn.execute("""
                SELECT * FROM jobs WHERE round = ? AND epoch = ? AND update_id IS NOT NULL ORDER BY slot
            """, (step, run["epoch"])).fetchall()
            if [job["slot"] for job in jobs] != list(range(len(config.ranges(step)))):
                return False
            previous, checkpoint = self._current(run)
            if config.task == DECODER_TASK:
                from indian_ai_lab.distributed.decoder_run import commit_step

                started = time.perf_counter()
                aggregate, loss, count, checksum, size = commit_step(
                    self.root, fence.host, fence.epoch, config, previous, step, [json.loads(job["result"]) for job in jobs],
                )
                if connect_tracking:
                    aggregate["coordinator_ms"] = (time.perf_counter() - started) * 1000
            else:
                contributions = []
                for slot, job in enumerate(jobs):
                    value = json.loads(job["result"])
                    _, count = config.ranges(step)[slot]
                    contributions.append(Contribution.parse({**value, "names": list(config.names)}, config, count))
                aggregate, loss, count = AGGREGATION.aggregate(contributions)
                state = optimizer_step(checkpoint["state"], aggregate, count)
                checksum, size = publish_generation(self.root, fence.host, config, state, fence.epoch)
            if crash == "before_commit":
                os._exit(71)
            conn.execute("INSERT INTO rounds VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                         (step, fence.epoch, fence.host, checksum, size, loss, count, _encoded(aggregate)))
            conn.execute("UPDATE run SET committed = ?, checksum = ?, bytes = ?", (step, checksum, size))
            if connect_tracking:
                conn.execute("INSERT INTO connect_round_times VALUES (?,?)", (step, time.time()))
        if crash == "after_commit":
            os._exit(72)
        return True

    def traffic(self, fence: Fence, size_in: int, size_out: int) -> None:
        with self.session(write=True) as conn:
            _fence(conn, fence)
            conn.execute("UPDATE traffic SET request_bytes=request_bytes+?, response_bytes=response_bytes+?",
                         (size_in, size_out))

    def status(self, token: str, *, full: bool = False, topology: bool = False) -> dict[str, Any]:
        with self.session() as conn:
            _auth(conn, "admin", token, "admin")
            run = _row(conn)
            config = self._config(run)
            grant = conn.execute("SELECT target FROM transfers WHERE epoch = ?", (run["epoch"],)).fetchone()
            progress = conn.execute("SELECT count(*) AS assigned, count(update_id) AS completed FROM jobs WHERE round=? AND epoch=?",
                                    (run["committed"] + 1, run["epoch"])).fetchone()
            latest = conn.execute("SELECT loss, count FROM rounds ORDER BY round DESC LIMIT 1").fetchone()
            notable = conn.execute("""
                SELECT sequence, kind, payload FROM events WHERE kind NOT IN ('job_assigned', 'worker_registered',
                'worker_disconnected') ORDER BY sequence DESC LIMIT 1
            """).fetchone()
            result = {
                **config.identity, "task": config.task, "coordinator": run["host"], "epoch": run["epoch"],
                "pending_target": grant["target"] if grant is not None else None,
                "round": run["committed"], "model_version": run["committed"], "checkpoint_bytes": run["bytes"],
                "checkpoint_sha256": run["checksum"], "checkpoint_status": "committed",
                "paused": bool(run["paused"]), "stopped": bool(run["stopped"]),
                "workers": [{**dict(item), "connected": bool(item["connected"] and item["epoch"] == run["epoch"]
                             and time.time() - item["last_seen"] < 15)}
                            for item in conn.execute("SELECT * FROM workers ORDER BY node")],
                "membership_version": 2 if config.task == DECODER_TASK and config.is_canonical else 1,
                "current_work": dict(progress), "last_round": dict(latest) if latest else None,
                "last_event": {"sequence": notable["sequence"], "kind": notable["kind"], **json.loads(notable["payload"])}
                if notable else None,
                "traffic": dict(conn.execute("SELECT request_bytes, response_bytes FROM traffic").fetchone()),
            }
            if topology:
                result["members"] = [dict(item) for item in conn.execute("SELECT node, role FROM members ORDER BY role, node")]
                result["worker_work"] = [dict(item) for item in conn.execute("""
                    SELECT m.node,
                           sum(CASE WHEN j.round=? AND j.epoch=? THEN 1 ELSE 0 END) AS assigned,
                           sum(CASE WHEN j.update_id IS NOT NULL AND r.epoch=j.epoch THEN 1 ELSE 0 END) AS committed
                    FROM members m LEFT JOIN jobs j ON j.node=m.node LEFT JOIN rounds r ON r.round=j.round
                    WHERE m.role='worker' GROUP BY m.node ORDER BY m.node
                """, (run["committed"] + 1, run["epoch"]))]
            if full:
                path, checkpoint = self._current(run)
                result["state"] = checkpoint["state"]
                if isinstance(path, Path):
                    result["generation_dir"] = str(path)
                    result["generation_bytes"] = checkpoint["total_size_bytes"]
                result["events"] = [{"kind": row["kind"], **json.loads(row["payload"])} for row in
                                    conn.execute("SELECT kind, payload FROM events ORDER BY sequence")]
                result["rounds"] = []
                for record in conn.execute("SELECT * FROM rounds ORDER BY round"):
                    row = dict(record)
                    row["gradient"] = json.loads(row["gradient"])
                    row["updates"] = [{**dict(job), "result": json.loads(job["result"])} for job in conn.execute(
                        "SELECT slot, node, attempt, update_id, result FROM jobs WHERE round=? AND epoch=? ORDER BY slot",
                        (row["round"], row["epoch"]),
                    )]
                    result["rounds"].append(row)
            return result
