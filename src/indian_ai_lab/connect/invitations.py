"""Durable short-lived invitations and approved device credentials."""

from __future__ import annotations

import re
import secrets
import sqlite3
import time
from pathlib import Path

from indian_ai_lab.connect.protocol import (
    MAX_BROWSER_SESSION_SECONDS,
    MAX_SESSION_SECONDS,
    WORKLOAD,
    Policy,
    check_token,
)
from indian_ai_lab.data_factory.config import sha256
from indian_ai_lab.distributed.authority import WORKERS, Authority
from indian_ai_lab.distributed.training import integer

DDL = """
CREATE TABLE IF NOT EXISTS connect_invitations (
    id TEXT PRIMARY KEY, invitation_hash TEXT UNIQUE, expires REAL NOT NULL,
    node TEXT NOT NULL, label TEXT NOT NULL, mode TEXT NOT NULL, audience TEXT NOT NULL,
    duty INTEGER NOT NULL, seconds INTEGER NOT NULL, status TEXT NOT NULL,
    device_hash TEXT UNIQUE, enrolled_until REAL, pair_hash TEXT UNIQUE, pair_until REAL,
    worker_hash TEXT UNIQUE, route_retired INTEGER NOT NULL DEFAULT 0
)
"""
ENROLLMENT_SECONDS = 3600
SLOT_OWNERS = ("issued", "pending", "approved")
REINVITABLE = ("approved", "expired", "revoked", "released", "cancelled")


class EnrollmentDenied(PermissionError):
    def __init__(self, message: str, code: str) -> None:
        super().__init__(message)
        self.code = code


def enrollment_duration(row: sqlite3.Row) -> int:
    return max(ENROLLMENT_SECONDS, (row["offered_seconds"] or row["seconds"]) + 300)


def device_name(value: object) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[\w .'-]{1,48}", value) or not value.strip():
        raise ValueError("Choose a valid device display name.")
    return value.strip()


def token_hash(token: object) -> str:
    return sha256(check_token(token).encode("ascii"))


def _check_identifier(identifier: object) -> None:
    if not isinstance(identifier, str) or not re.fullmatch(r"[a-f0-9]{24}", identifier):
        raise ValueError("Invalid invitation identifier.")


class Invitations:
    def __init__(self, root: Path, workload: str = WORKLOAD) -> None:
        self.authority = Authority(root)
        self.workload = workload
        with self.authority.session(write=True) as conn:
            conn.execute(DDL)
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(connect_invitations)")}
            for name, declaration in {
                "route_retired": "INTEGER NOT NULL DEFAULT 0",
                "policy_version": "INTEGER NOT NULL DEFAULT 1",
                "offered_duty": "INTEGER",
                "offered_seconds": "INTEGER",
            }.items():
                if name not in columns:
                    conn.execute(f"ALTER TABLE connect_invitations ADD COLUMN {name} {declaration}")
            conn.execute("""CREATE TABLE IF NOT EXISTS connect_devices (
                id TEXT PRIMARY KEY, enrolled REAL NOT NULL, alias TEXT NOT NULL,
                paused INTEGER NOT NULL DEFAULT 0, last_seen REAL, last_state TEXT,
                upload INTEGER NOT NULL DEFAULT 0, download INTEGER NOT NULL DEFAULT 0,
                duplicate INTEGER NOT NULL DEFAULT 0, rejected INTEGER NOT NULL DEFAULT 0,
                telemetry TEXT
            )""")
            conn.execute("""INSERT OR IGNORE INTO connect_devices (id,enrolled,alias)
                SELECT id, expires, label FROM connect_invitations
                WHERE status IN ('pending','approved') OR device_hash IS NOT NULL
                    OR enrolled_until IS NOT NULL OR route_retired=1""")
            conn.execute("""CREATE TABLE IF NOT EXISTS connect_jobs (
                round INTEGER NOT NULL, epoch INTEGER NOT NULL, slot INTEGER NOT NULL,
                attempt INTEGER NOT NULL, device TEXT NOT NULL, assigned REAL NOT NULL,
                PRIMARY KEY (round,epoch,slot,attempt)
            )""")
            conn.execute("""CREATE TABLE IF NOT EXISTS connect_round_times (
                round INTEGER PRIMARY KEY, committed REAL NOT NULL
            )""")

    @staticmethod
    def _expire(conn: sqlite3.Connection, now: float) -> None:
        conn.execute("""
            UPDATE connect_invitations SET status='expired', invitation_hash=NULL,
              worker_hash=NULL, pair_hash=NULL
            WHERE (status IN ('issued','pending') AND expires<=?)
            """, (now,))
        conn.execute("""UPDATE connect_invitations SET status='expired', pair_hash=NULL
            WHERE status='approved' AND enrolled_until<=?""", (now,))

    def create(self, data: dict) -> tuple[str, str]:
        if set(data) != {"node", "label", "mode", "audience", "workload", "expires", "duty", "seconds"}:
            raise ValueError("Complete all invitation fields.")
        name, node, mode, audience = (data[field] for field in ("label", "node", "mode", "audience"))
        name = device_name(name)
        if (node not in WORKERS or mode not in ("browser", "native")
                or audience not in ("local", "peer") or data["workload"] != self.workload
                or (self.workload != WORKLOAD and mode == "native" and audience != "local")):
            raise ValueError("Choose a valid device name, slot, mode and workload.")
        expiration = integer(data["expires"], 30, 3600)
        policy = Policy(data["duty"], data["seconds"], browser=mode == "browser")
        invitation, identifier = secrets.token_hex(32), secrets.token_hex(12)
        now = time.time()
        with self.authority.session(write=True) as conn:
            self._expire(conn, now)
            self._check_slot(conn, node)
            conn.execute("""DELETE FROM connect_invitations WHERE expires<? AND status IN ('revoked','expired','cancelled')
                            AND id NOT IN (SELECT id FROM connect_devices)""",
                         (now - 86400,))
            if conn.execute("SELECT count(*) FROM connect_invitations WHERE expires>=?", (now - 86400,)).fetchone()[0] >= 256:
                raise ValueError("The invitation history has reached its daily limit.")
            conn.execute("""
                INSERT INTO connect_invitations
                 (id, invitation_hash, expires, node, label, mode, audience, duty, seconds, status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'issued')
                """, (identifier, token_hash(invitation), now + expiration, node, name, mode,
                      audience, policy.duty, policy.seconds))
        return identifier, invitation

    @staticmethod
    def _check_slot(conn: sqlite3.Connection, node: str, *, except_id: str = "") -> None:
        owner = conn.execute("""SELECT label,status FROM connect_invitations
            WHERE node=? AND id!=? AND status IN (?,?,?)""", (node, except_id, *SLOT_OWNERS)).fetchone()
        if owner:
            next_step = {
                "issued": "Cancel the unused invitation, wait for it to expire, or choose a free slot.",
                "pending": "Review the pending approval or choose a free slot.",
                "approved": "Reconnect or re-invite this device, release its slot, or choose a free slot.",
            }[owner["status"]]
            slot = "Worker A" if node == "worker_a" else "Worker B"
            state = {"issued": "an unused invitation", "pending": "a pending approval", "approved": "an approved enrollment"}
            raise ValueError(f"{slot} is reserved for {owner['label']} by {state[owner['status']]}. {next_step}")

    def redeem(self, invitation: str, device: str, audience: str, name: str | None = None, *, consent: bool = False) -> dict:
        with self.authority.session(write=True) as conn:
            now = time.time()
            row = conn.execute("""
                SELECT * FROM connect_invitations WHERE invitation_hash=? AND audience=?
                  AND status='issued' AND expires>?
                """, (token_hash(invitation), audience, now)).fetchone()
            if row is None:
                raise EnrollmentDenied("Invitation expired, was revoked, or has already been used. Ask for a fresh link.",
                                       "invitation_unavailable")
            if not consent and conn.execute("SELECT 1 FROM connect_devices WHERE id=?", (row["id"],)).fetchone():
                raise PermissionError("Device registration consent is required for a replacement invitation.")
            alias = device_name(name) if name is not None else row["label"]
            conn.execute("""
                UPDATE connect_invitations SET status='pending', invitation_hash=NULL, device_hash=?, label=?
                WHERE id=?
                """, (token_hash(device), alias, row["id"]))
            conn.execute("""INSERT INTO connect_devices (id,enrolled,alias) VALUES (?,?,?)
                ON CONFLICT(id) DO UPDATE SET alias=excluded.alias""", (row["id"], now, alias))
            return {**self._public(row, status="pending"), "label": alias}

    def rename(self, identifier: str, name: str) -> dict:
        alias = device_name(name)
        with self.authority.session(write=True) as conn:
            if conn.execute("UPDATE connect_devices SET alias=? WHERE id=?", (alias, identifier)).rowcount != 1:
                raise ValueError("Registered device unavailable.")
            conn.execute("UPDATE connect_invitations SET label=? WHERE id=?", (alias, identifier))
        return {"id": identifier, "label": alias}

    def retire_remote(self) -> None:
        """Invalidate a retired internet route while retaining device and job history."""
        with self.authority.session(write=True) as conn:
            conn.execute("""UPDATE connect_invitations SET status=CASE WHEN status='expired' THEN status ELSE 'revoked' END,
                            invitation_hash=NULL,
                            device_hash=NULL, worker_hash=NULL, pair_hash=NULL,
                            route_retired=CASE WHEN mode='browser' AND (enrolled_until IS NOT NULL OR route_retired=1)
                                               THEN 1 ELSE 0 END
                            WHERE audience='peer' AND (status IN ('issued','pending','approved')
                                OR (status='expired' AND device_hash IS NOT NULL))""")

    def reissue(self, identifier: str) -> str:
        """Issue a fresh approval challenge on the existing device record and route type."""
        _check_identifier(identifier)
        secret = secrets.token_hex(32)
        now = time.time()
        with self.authority.session(write=True) as conn:
            self._expire(conn, now)
            row = conn.execute("""SELECT i.* FROM connect_invitations i JOIN connect_devices d USING(id)
                WHERE i.id=?""", (identifier,)).fetchone()
            if row is None or row["status"] not in REINVITABLE:
                raise ValueError("Re-invite a registered device after its current invitation is resolved.")
            self._check_slot(conn, row["node"], except_id=identifier)
            self._end_access(conn, identifier, "issued")
            conn.execute("""UPDATE connect_invitations SET invitation_hash=?, expires=?, enrolled_until=NULL
                WHERE id=?""", (token_hash(secret), now + 300, identifier))
        return secret

    @staticmethod
    def _end_access(conn: sqlite3.Connection, identifier: str, status: str) -> None:
        conn.execute("""UPDATE connect_invitations SET status=?, invitation_hash=NULL, device_hash=NULL,
            worker_hash=NULL, pair_hash=NULL, pair_until=NULL WHERE id=?""", (status, identifier))

    def cancel(self, identifier: str) -> dict:
        return self._end_reservation(identifier, "issued", "cancelled",
                                     "Only an unused invitation can be cancelled. Refresh Connect to review its status.")

    def release(self, identifier: str) -> dict:
        return self._end_reservation(identifier, "approved", "released",
                                     "This device no longer holds an approved slot. Refresh Connect to review its owner.")

    def _end_reservation(self, identifier: str, expected: str, status: str, message: str) -> dict:
        _check_identifier(identifier)
        with self.authority.session(write=True) as conn:
            self._expire(conn, time.time())
            row = conn.execute("SELECT * FROM connect_invitations WHERE id=?", (identifier,)).fetchone()
            if row is None or row["status"] != expected:
                raise ValueError(message)
            self._end_access(conn, identifier, status)
            return self._public(row, status=status)

    def renew(self, identifier: str, *, reconnect: bool = False) -> dict:
        _check_identifier(identifier)
        now = time.time()
        with self.authority.session(write=True) as conn:
            self._expire(conn, now)
            row = conn.execute("SELECT * FROM connect_invitations WHERE id=?", (identifier,)).fetchone()
            if (row is None or row["status"] not in ("approved", "expired") or row["device_hash"] is None
                    or row["enrolled_until"] is None):
                raise ValueError("This device cannot be renewed.")
            self._check_slot(conn, row["node"], except_id=identifier)
            expires = now + enrollment_duration(row)
            conn.execute("UPDATE connect_invitations SET status='approved', enrolled_until=? WHERE id=?",
                         (expires, identifier))
            if reconnect:
                conn.execute("UPDATE connect_devices SET paused=0 WHERE id=?", (identifier,))
            return {"id": identifier, "enrolled_until": expires}

    def update_policy(self, identifier: str, duty: int, seconds: int) -> dict:
        with self.authority.session(write=True) as conn:
            self._expire(conn, time.time())
            row = conn.execute("SELECT * FROM connect_invitations WHERE id=?", (identifier,)).fetchone()
            if row is None or row["status"] != "approved":
                raise ValueError("Renew the device authorization before updating its policy.")
            policy = Policy(duty, seconds, browser=row["mode"] == "browser")
            effective_duty = min(row["duty"], policy.duty)
            effective_seconds = min(row["seconds"], policy.seconds)
            increase = (effective_duty, effective_seconds) != (policy.duty, policy.seconds)
            conn.execute("""UPDATE connect_invitations SET duty=?, seconds=?, offered_duty=?, offered_seconds=?,
                policy_version=policy_version+1 WHERE id=?""",
                (effective_duty, effective_seconds, policy.duty if increase else None,
                 policy.seconds if increase else None, identifier))
            return self._public(conn.execute("SELECT * FROM connect_invitations WHERE id=?", (identifier,)).fetchone())

    def accept_policy(self, identifier: str, version: int) -> None:
        with self.authority.session(write=True) as conn:
            if conn.execute("""UPDATE connect_invitations SET duty=offered_duty, seconds=offered_seconds,
                offered_duty=NULL, offered_seconds=NULL WHERE id=? AND policy_version=? AND status='approved'
                AND enrolled_until>? AND offered_seconds IS NOT NULL""", (identifier, version, time.time())).rowcount != 1:
                raise EnrollmentDenied("The policy changed. Review the current session limits.", "policy_changed")

    def change(self, identifier: str, approve: bool) -> dict:
        _check_identifier(identifier)
        now = time.time()
        with self.authority.session(write=True) as conn:
            self._expire(conn, now)
            row = conn.execute("SELECT * FROM connect_invitations WHERE id=?", (identifier,)).fetchone()
            if row is None or row["status"] == "revoked" or (approve and row["status"] != "pending"):
                raise ValueError("The invitation is no longer eligible for this action.")
            if approve:
                expires = now + enrollment_duration(row)
                conn.execute("""
                    UPDATE connect_invitations SET status='approved', enrolled_until=?, route_retired=0,
                        worker_hash=CASE WHEN mode='browser' THEN device_hash ELSE NULL END WHERE id=?
                    """, (expires, identifier))
                return {**self._public(row, status="approved"), "enrolled_until": expires, "route_retired": False}
            else:
                self._end_access(conn, identifier, "revoked")
                conn.execute("UPDATE connect_invitations SET route_retired=0 WHERE id=?", (identifier,))
            return self._public(row, status="approved" if approve else "revoked")

    def device(self, token: str, audience: str, *, worker: bool = False) -> dict:
        column = "worker_hash" if worker else "device_hash"
        with self.authority.session() as conn:
            row = conn.execute(f"SELECT * FROM connect_invitations WHERE {column}=? AND audience=?",
                               (token_hash(token), audience)).fetchone()
        now = time.time()
        if row and ((row["status"] == "approved" and row["enrolled_until"] > now)
                    or (not worker and row["status"] == "pending" and row["expires"] > now)):
            return self._public(row)
        if row and row["enrolled_until"] is not None and row["enrolled_until"] <= now:
            raise EnrollmentDenied("Device approval expired. Ask your inviter to renew it.", "approval_expired")
        if row and row["enrolled_until"] is None and row["status"] in ("expired", "pending") and row["expires"] <= now:
            raise EnrollmentDenied("Invitation expired while awaiting approval. Ask for a fresh link.", "invitation_unavailable")
        raise EnrollmentDenied("This device needs founder approval. Ask for a new invitation if its access ended.",
                               "approval_unavailable")

    def pair(self, device: str, audience: str) -> str:
        code = secrets.token_hex(32)
        now = time.time()
        with self.authority.session(write=True) as conn:
            changed = conn.execute("""
                UPDATE connect_invitations SET pair_hash=?, pair_until=?
                WHERE device_hash=? AND audience=? AND mode='native' AND status='approved'
                  AND enrolled_until>?
                """, (token_hash(code), now + 120, token_hash(device), audience, now)).rowcount
            if changed != 1:
                raise PermissionError("Native pairing is unavailable or already complete.")
        return code

    def activate(self, code: str, worker: str, audience: str) -> dict:
        now = time.time()
        with self.authority.session(write=True) as conn:
            row = conn.execute("""
                SELECT * FROM connect_invitations
                WHERE pair_hash=? AND audience=? AND pair_until>? AND enrolled_until>?
                  AND status='approved' AND mode='native'
                """, (token_hash(code), audience, now, now)).fetchone()
            if row is None:
                raise PermissionError("Native pairing expired or has already been used.")
            conn.execute("UPDATE connect_invitations SET pair_hash=NULL, worker_hash=? WHERE id=?",
                         (token_hash(worker), row["id"]))
            return self._public(row)

    def list(self) -> list[dict]:
        with self.authority.session(write=True) as conn:
            self._expire(conn, time.time())
            return [self._public(row) for row in conn.execute(
                "SELECT * FROM connect_invitations ORDER BY expires DESC",
            )]

    def audience(self, identifier: str) -> str:
        _check_identifier(identifier)
        with self.authority.session() as conn:
            row = conn.execute("SELECT audience FROM connect_invitations WHERE id=?", (identifier,)).fetchone()
            if row is None:
                raise ValueError("Registered device unavailable.")
            return row["audience"]

    def _public(self, row: sqlite3.Row, *, status: str | None = None) -> dict:
        return {
            **{key: row[key] for key in ("id", "node", "label", "mode", "audience", "duty", "seconds", "expires")},
            "status": status or row["status"],
            "enrolled_until": row["enrolled_until"],
            "native_paired": row["mode"] == "native" and row["worker_hash"] is not None,
            "workload": self.workload,
            "policy_version": row["policy_version"],
            "offered_policy": {"duty": row["offered_duty"], "seconds": row["offered_seconds"]}
            if row["offered_seconds"] is not None else None,
            "device_id": row["id"] if row["status"] != "issued" or status == "pending" or row["route_retired"] else None,
            "route_retired": bool(row["route_retired"]),
            "renewable": row["status"] in ("approved", "expired") and row["device_hash"] is not None
            and row["enrolled_until"] is not None,
            "max_session_seconds": MAX_BROWSER_SESSION_SECONDS if row["mode"] == "browser" else MAX_SESSION_SECONDS,
        }
