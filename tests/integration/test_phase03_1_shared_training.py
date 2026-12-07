"""Use real localhost child processes for shared training, fencing and recovery."""

from __future__ import annotations

import os
import socket
import sqlite3
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from indian_ai_lab.distributed.artifacts import MAX_MESSAGE, decode, read
from indian_ai_lab.distributed.authority import Authority, Conflict
from indian_ai_lab.distributed.process import ResourcePause, recv_frame, request
from indian_ai_lab.distributed.runner import ProcessGroup, compare, recovery_demo, run_shared
from indian_ai_lab.distributed.training import RunConfig, compute


def test_two_worker_training_matches_reference_and_migrates_both_directions(tmp_path: Path) -> None:
    cfg = RunConfig("cluster", "control", "linear_fp64", 30)
    plain = run_shared(tmp_path / "control", cfg, visible=False)
    cfg_migrated = RunConfig("cluster", "migrated", "linear_fp64", 30)
    migrated = run_shared(tmp_path / "migration", cfg_migrated, migrate=True, visible=False)
    assert compare(cfg, plain)["numerically_equivalent"]
    assert compare(cfg_migrated, migrated)["numerically_equivalent"]
    assert plain["state"] == migrated["state"]
    assert [row["gradient"] for row in plain["rounds"]] == [row["gradient"] for row in migrated["rounds"]]
    assert [row["round"] for row in migrated["rounds"]] == list(range(1, 31))
    assert [row["epoch"] for row in migrated["rounds"]] == [1] * 10 + [2] * 10 + [3] * 10
    assert {job["node"] for row in migrated["rounds"] for job in row["updates"]} == {"worker_a", "worker_b"}
    assert len({job["update_id"] for row in migrated["rounds"] for job in row["updates"]}) == 60
    assert [item["trigger"] for item in migrated["transfers"]] == ["planned", "simulated_thermal_warning"]
    workers = [item for item in migrated["processes"] if item["role"] == "worker"]
    assert len({item["launcher_pid"] for item in workers}) == 2
    assert {item["work_directory"] for item in migrated["processes"] if item["role"] == "host"} == {
        "hosts/host_a", "hosts/host_b",
    }
    registered = {event["pid"] for event in migrated["events"] if event["kind"] == "worker_registered"}
    assert len(registered) == 2
    online = [event for event in migrated["events"] if event["kind"] == "coordinator_online"]
    assert [event["host"] for event in online] == ["host_a", "host_b", "host_a"]
    assert len({item["pid"] for item in online}) == 3
    assert migrated["state"]["cursor"] == 419_850
    assert all(event["stale_restart_rejected"] for event in migrated["transfers"])
    assert migrated["traffic"]["response_bytes"] > 0
    assert all(row["exit_code"] == 0 for row in workers)


def test_worker_reconnect_and_crash_boundaries(tmp_path: Path) -> None:
    result = recovery_demo(tmp_path / "recovery")
    assert result["committed_rounds"] == [1, 2]
    assert result["committed_updates"] == 4
    assert result["crash_exit_codes"] == [71, 72]
    assert result["worker_terminated"] and result["lease_reissued"] and result["duplicate_acknowledged"]
    workers = [row["pid"] for row in result["events"] if row["kind"] == "worker_registered" and row["worker"] == "worker_a"]
    assert len(set(workers)) >= 2
    assert result["terminated_worker_pid"] in workers
    assert sum(row["kind"] == "process_restart" for row in result["events"]) == 3


def _port(group: ProcessGroup) -> int:
    try:
        return decode(read(group.root / "endpoint.json"))["port"]
    except FileNotFoundError:
        return 0


def test_real_transport_rejects_wrong_scope_frames_attempts_and_retries(tmp_path: Path) -> None:
    config = RunConfig("cluster", "protocol", "linear_fp64", 1)
    with ProcessGroup(tmp_path / "protocol", config, visible=False) as group:
        group.launch("host", "host_a", "--halt-at", "1")
        group.wait(lambda _: _port(group) > 0)
        port = _port(group)
        with pytest.raises(PermissionError):
            request(port, "worker_a", group.keys["admin"], "status", {})
        with socket.create_connection(("127.0.0.1", port), timeout=2) as stream:
            stream.sendall(struct.pack("!I", MAX_MESSAGE + 1))
            assert decode(recv_frame(stream))["status"] == "invalid"
        token = group.keys["worker_a"]
        request(port, "worker_a", token, "register",
                {"pid": os.getpid(), "device": "cpu", "task": config.task, "schema_version": 1})
        job = request(port, "worker_a", token, "claim", {})["job"]
        identity = {key: job[key] for key in ("round", "epoch", "version", "slot", "attempt")}
        for change in ({"attempt": 2}, {"slot": 1}, {"epoch": 2}):
            with pytest.raises(Conflict):
                request(port, "worker_a", token, "model", {**identity, **change})
        with pytest.raises(ValueError):
            request(port, "worker_a", token, "model", {**identity, "version": 1})
        gradient, loss = compute(config, config.initial_state()["parameters"], job["start"], job["count"])
        contribution = {**identity, "names": list(config.names), "count": job["count"],
                        "gradient_sum": gradient, "loss_sum": loss, "start_ns": 1, "end_ns": 2}
        with pytest.raises(ValueError):
            request(port, "worker_a", token, "submit", {**contribution, "count": 1})
        receipt = request(port, "worker_a", token, "submit", contribution)
        assert request(port, "worker_a", token, "submit", contribution) == {**receipt, "duplicate": True}
        with pytest.raises(Conflict):
            request(port, "worker_a", token, "submit", {**contribution, "loss_sum": 0.5})
        assert group.status()["round"] == 0
        with pytest.raises(PermissionError):
            group.authority.prepare(token, "host_b")


def test_corrupt_and_interrupted_transfer_and_stale_transaction(tmp_path: Path) -> None:
    config = RunConfig("cluster", "artifacts", "linear_fp64", 2)
    with ProcessGroup(tmp_path / "artifacts", config, visible=False) as group:
        group.launch("host", "host_a", "--halt-at", "1")
        group.wait(lambda _: _port(group) > 0)
        wrong = group.launch("host", "host_b")
        assert wrong.wait(timeout=10) == 1
        group.launch("worker", "worker_a")
        group.launch("worker", "worker_b")
        group.wait(lambda status: status["round"] == 1)
        old_port = _port(group)
        with group.authority.session() as conn:
            stale_instance = conn.execute("SELECT instance FROM run").fetchone()[0]
        manifest = group.authority.prepare(group.keys["admin"], "host_b")
        path = group.root / "migration/epoch_0001.json"
        valid_manifest = path.read_bytes()
        path.write_bytes(b'{"corrupt":true}')
        assert group.launch("host", "host_b").wait(timeout=10) == 1
        assert group.status()["paused"] and group.status()["epoch"] == 1
        path.write_bytes(valid_manifest)
        target = group.root / "hosts/host_b/generations"
        target.mkdir(parents=True)
        (target / ".interrupted-copy.tmp").write_bytes(b"partial bytes from an interrupted copy")
        partial = target / f"round_0001_{manifest['checkpoint_sha256']}.json"
        partial.write_bytes(b"truncated checkpoint pretending to be published")
        assert group.launch("host", "host_b").wait(timeout=10) == 1
        assert group.status()["paused"] and group.status()["epoch"] == 1
        partial.rename(target / ".invalid-generation")
        group.launch("host", "host_b")
        group.wait(lambda status: status["epoch"] == 2 and _port(group) != old_port)
        code = """
import os
import sys
from pathlib import Path
from indian_ai_lab.distributed.authority import Authority, Conflict, Fence
try:
    Authority(Path(sys.argv[1])).advance(Fence('host_a', os.environ['RUDRA_SHARED_NODE_TOKEN'], 1, sys.argv[2]), halt_at=2)
except Conflict:
    sys.exit(0)
sys.exit(1)
"""
        result = subprocess.run([sys.executable, "-c", code, str(group.root), stale_instance],
                                env={**os.environ, "RUDRA_SHARED_NODE_TOKEN": group.keys["host_a"]},
                                check=False, timeout=10)
        assert result.returncode == 0
        with pytest.raises(Conflict):
            request(_port(group), "worker_a", group.keys["worker_a"], "model",
                    {"round": 2, "epoch": 1, "version": 1, "slot": 0, "attempt": 1})
        group.wait(lambda status: status["round"] == 2)
        assert [row["epoch"] for row in group.status(full=True)["rounds"]] == [1, 2]


def test_unavailable_authority_never_initializes_a_new_run_and_limits_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "missing"
    root.mkdir()
    authority = Authority(root)
    with pytest.raises(sqlite3.OperationalError):
        authority.status("a" * 64)
    assert not authority.database.exists()

    with ProcessGroup(tmp_path / "locked_authority", RunConfig("cluster", "locked", "linear_fp64", 1), visible=False) as group:
        host = group.launch("host", "host_a")
        group.wait(lambda _: _port(group) > 0)
        with group.authority.session(write=True) as conn:
            assert host.wait(timeout=8) == 3
            assert conn.execute("SELECT committed FROM run").fetchone()[0] == 0
        assert group.status()["round"] == 0

    class UnavailableMemory:
        available = 1

    monkeypatch.setattr("indian_ai_lab.distributed.process.psutil.virtual_memory", UnavailableMemory)
    with pytest.raises(ResourcePause):
        ProcessGroup(tmp_path / "budget", RunConfig("cluster", "budget", "linear_fp64", 1))
    assert not (tmp_path / "budget").exists()
