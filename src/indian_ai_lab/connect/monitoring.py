"""Coordinator ledger projections and bounded participation history."""

from __future__ import annotations

import sqlite3
import time

from indian_ai_lab.distributed.authority import Authority

HISTORY_LIMIT = 120
LATENCY_INTERVAL = 5


class Monitoring:
    def __init__(self, authority: Authority) -> None:
        self.authority = authority
        with authority.session(write=True) as conn:
            schema = """
                CREATE TABLE IF NOT EXISTS connect_sessions (
                    id INTEGER PRIMARY KEY, device TEXT NOT NULL, started REAL NOT NULL, ended REAL,
                    seconds INTEGER NOT NULL, duty INTEGER NOT NULL, policy_version INTEGER NOT NULL, reason TEXT
                );
                CREATE INDEX IF NOT EXISTS connect_sessions_device ON connect_sessions(device,id);
                CREATE TABLE IF NOT EXISTS connect_events (
                    id INTEGER PRIMARY KEY, device TEXT NOT NULL, recorded REAL NOT NULL, event TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS connect_events_device ON connect_events(device,id);
                CREATE TABLE IF NOT EXISTS connect_latency (
                    id INTEGER PRIMARY KEY, device TEXT NOT NULL, recorded REAL NOT NULL, rtt_ms INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS connect_latency_device ON connect_latency(device,id);
                """
            for statement in schema.strip().removesuffix(";").split(";"):
                conn.execute(statement)
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(connect_devices)")}
            for name, declaration in {"telemetry_at": "REAL", "connection_error": "TEXT",
                                      "end_reason": "TEXT"}.items():
                if name not in columns:
                    conn.execute(f"ALTER TABLE connect_devices ADD COLUMN {name} {declaration}")
            for row in conn.execute("SELECT id,device FROM connect_sessions WHERE ended IS NULL").fetchall():
                self.end(conn, row["id"], row["device"], "Reconnecting", "Coordinator restarted")

    @staticmethod
    def _trim(conn: sqlite3.Connection, table: str, device: str) -> None:
        conn.execute(f"""DELETE FROM {table} WHERE device=? AND id <= (
            SELECT id FROM {table} WHERE device=? ORDER BY id DESC LIMIT 1 OFFSET ?)""",
            (device, device, HISTORY_LIMIT))

    def event(self, conn: sqlite3.Connection, device: str, event: str) -> None:
        conn.execute("INSERT INTO connect_events(device,recorded,event) VALUES (?,?,?)", (device, time.time(), event))
        self._trim(conn, "connect_events", device)

    def start(self, conn: sqlite3.Connection, device: str, seconds: int, duty: int, version: int) -> int:
        cursor = conn.execute("""INSERT INTO connect_sessions(device,started,seconds,duty,policy_version)
            VALUES (?,?,?,?,?)""", (device, time.time(), seconds, duty, version))
        self._trim(conn, "connect_sessions", device)
        conn.execute("UPDATE connect_devices SET end_reason=NULL,connection_error=NULL WHERE id=?", (device,))
        self.event(conn, device, "Session connected")
        return cursor.lastrowid

    def end(self, conn: sqlite3.Connection, session: int, device: str, status: str, reason: str) -> None:
        conn.execute("UPDATE connect_sessions SET ended=?,reason=? WHERE id=? AND ended IS NULL",
                     (time.time(), reason, session))
        conn.execute("UPDATE connect_devices SET last_state=?,end_reason=?,connection_error=? WHERE id=?",
                     (status, reason, reason if status == "Reconnecting" else None, device))
        self.event(conn, device, reason)

    def latency(self, conn: sqlite3.Connection, device: str, now: float, rtt: int) -> None:
        last = conn.execute("SELECT recorded FROM connect_latency WHERE device=? ORDER BY id DESC LIMIT 1",
                            (device,)).fetchone()
        if last is None or now - last["recorded"] >= LATENCY_INTERVAL:
            conn.execute("INSERT INTO connect_latency(device,recorded,rtt_ms) VALUES (?,?,?)", (device, now, rtt))
            self._trim(conn, "connect_latency", device)

    @staticmethod
    def history(conn: sqlite3.Connection, device: str) -> dict:
        tables = {
            "sessions": ("connect_sessions", "started,ended,seconds,duty,policy_version,reason"),
            "events": ("connect_events", "recorded,event"),
            "latency": ("connect_latency", "recorded,rtt_ms"),
        }
        return {name: [dict(row) for row in conn.execute(
            f"SELECT {fields} FROM {table} WHERE device=? ORDER BY id", (device,))]
            for name, (table, fields) in tables.items()}


def contributions(conn: sqlite3.Connection, committed: int, epoch: int, device: str | None = None) -> dict:
    """Attribute only matching accepted attempts to the immutable committed round."""
    attempts = conn.execute("""
        SELECT c.device,c.round,c.epoch,c.slot,c.attempt,c.assigned,j.update_id,j.expiry,
               json_extract(j.result,'$.count') AS samples,
               (json_extract(j.result,'$.end_ns')-json_extract(j.result,'$.start_ns'))/1e6 AS compute_ms,
               json_extract(j.result,'$.connect.backend') AS backend,
               json_extract(j.result,'$.connect.transfer_ms') AS transfer_ms,
               json_extract(j.result,'$.connect.serialize_ms') AS serialize_ms,
               json_extract(j.result,'$.connect.version') AS model_version,
               r.round AS committed_round,t.committed AS committed_at
        FROM connect_jobs c LEFT JOIN jobs j USING(round,epoch,slot,attempt)
        LEFT JOIN rounds r ON r.round=c.round AND r.epoch=c.epoch
        LEFT JOIN connect_round_times t ON t.round=r.round
        WHERE (? IS NULL OR c.device=?) ORDER BY c.assigned,c.round,c.slot,c.attempt
        """, (device, device))
    now = time.time()
    totals = {}
    for item in attempts:
        counts = totals.setdefault(item["device"], empty_contribution())
        counts["assigned"] += 1
        current = item["round"] == committed + 1 and item["epoch"] == epoch
        if item["update_id"] is None:
            if current and (item["expiry"] or 0) > now:
                counts["assigned_round"] = item["round"]
            continue
        point = counts["by_round"].setdefault(item["round"], {"accepted": 0, "committed": 0, "samples": 0,
                                                             "compute_ms": 0.0})
        counts["accepted"] += 1
        point["accepted"] += 1
        counts["compute_ms"] += item["compute_ms"]
        point["compute_ms"] += item["compute_ms"]
        counts["latest_accepted"] = {field: item[field] for field in ("round", "slot", "attempt", "samples", "compute_ms")}
        if item["backend"] is not None:
            counts["backend"] = item["backend"]
            counts["latest_accepted"].update({field: item[field] for field in ("model_version", "transfer_ms", "serialize_ms")})
            for name in ("transfer_ms", "serialize_ms"):
                if item[name] is not None:
                    counts[name] = counts.get(name, 0.0) + item[name]
        if item["committed_round"] is not None:
            counts["committed"] += 1
            point["committed"] += 1
            counts["samples"] += item["samples"]
            point["samples"] += item["samples"]
            counts["compute_ms_reported"] += item["compute_ms"]
            if item["committed_at"] is not None:
                day = time.strftime("%Y-%m-%d", time.gmtime(item["committed_at"]))
                counts["daily"][day] = counts["daily"].get(day, 0) + item["samples"]
        elif current:
            counts["pending"] += 1
        else:
            counts["uncommitted_previous"] += 1
    for counts in totals.values():
        points = counts["by_round"]
        counts["history"] = [{"round": number, **value} for number, value in sorted(points.items())]
        counts["by_round"] = {number: value["samples"] for number, value in points.items() if value["committed"]}
        counts["accepted_by_round"] = {number: value["accepted"] for number, value in points.items()}
    return totals


def empty_contribution() -> dict:
    return {"assigned": 0, "accepted": 0, "pending": 0, "committed": 0, "uncommitted_previous": 0,
            "samples": 0, "compute_ms": 0.0, "compute_ms_reported": 0.0, "daily": {}, "by_round": {},
            "accepted_by_round": {}, "history": [], "assigned_round": None, "latest_accepted": None}
