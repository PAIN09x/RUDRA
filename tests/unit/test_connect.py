"""Connect protocol, approval, isolation and persistent ledger gates."""

from __future__ import annotations

import http.client
import io
import json
import os
import secrets
import shutil
import socket
import ssl
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from indian_ai_lab.connect import internet
from indian_ai_lab.connect.gateway import Gateway, GatewayLink
from indian_ai_lab.connect.internet import LocalPilotLink
from indian_ai_lab.connect.native import HTTPSWorker, Rejected
from indian_ai_lab.connect.network import TailscaleIngress
from indian_ai_lab.connect.protocol import JOB_FIELDS, Policy
from indian_ai_lab.connect.service import NativePackage, Pilot, WorkerServer
from indian_ai_lab.data_factory.config import sha256
from indian_ai_lab.distributed.artifacts import verify_generation
from indian_ai_lab.distributed.authority import Conflict
from indian_ai_lab.distributed.process import ResourcePause
from indian_ai_lab.distributed.training import RunConfig, compute, reference
from indian_ai_lab.web.server import COOKIE, Server
from indian_ai_lab.web.state import Workspace

INVITE = {"audience": "local", "node": "worker_a", "label": "Research PC", "mode": "browser",
          "workload": "linear_fp64", "expires": 300, "duty": 50, "seconds": 60}


@pytest.fixture
def pilot(tmp_path):
    instance = Pilot(tmp_path / "connect_test", 18766)
    yield instance
    instance.close()


def enroll(pilot, **settings):
    invitation, secret = pilot.invites.create({**INVITE, **settings})
    device = secrets.token_hex(32)
    row = pilot.invites.redeem(secret, device, settings.get("audience", "local"))
    return invitation, secret, device, row


def test_one_time_approval_role_and_revocation(pilot):
    invitation, secret, token, row = enroll(pilot, audience="peer")
    assert row["status"] == "pending"
    with pytest.raises(PermissionError):
        pilot.invites.redeem(secret, secrets.token_hex(32), "peer")
    with pytest.raises(PermissionError):
        pilot.invites.device(token, "peer", worker=True)
    with pytest.raises(PermissionError):
        pilot.invites.device(token, "local")
    pilot.change(invitation, True)
    nonce = secrets.token_hex(32)
    start = {"mode": "browser", "consent": True, "seconds": 40, "duty": 30}
    assert pilot.worker("start", token, "peer", {"nonce": nonce, "payload": start})["epoch"] == 1
    assert pilot.snapshot()["devices"][0]["connected"]
    pilot.change(invitation, False)
    assert not pilot.snapshot()["devices"][0]["connected"]
    with pytest.raises(PermissionError):
        pilot.worker("claim", token, "peer", {"nonce": nonce, "payload": {}})


def test_expired_invitations_and_scoped_pairing(pilot):
    invitation, secret = pilot.invites.create(INVITE)
    with pilot.authority.session(write=True) as conn:
        conn.execute("UPDATE connect_invitations SET expires=?", (time.time() - 1,))
    with pytest.raises(PermissionError):
        pilot.invites.redeem(secret, secrets.token_hex(32), "local")
    assert pilot.snapshot()["devices"][0]["status"] == "expired"
    invitation, _, device, _ = enroll(pilot, mode="native")
    pilot.change(invitation, True)
    pair_code = pilot.invites.pair(device, "local")
    first = secrets.token_hex(32)
    with pytest.raises(PermissionError):
        pilot.invites.activate(pair_code, first, "peer")
    pilot.invites.activate(pair_code, first, "local")
    with pytest.raises(PermissionError):
        pilot.invites.activate(pair_code, secrets.token_hex(32), "local")
    second = secrets.token_hex(32)
    pilot.invites.activate(pilot.invites.pair(device, "local"), second, "local")
    with pytest.raises(PermissionError):
        pilot.invites.device(first, "local", worker=True)
    assert pilot.invites.device(second, "local", worker=True)["native_paired"]


def test_consent_limits_pause_heartbeat_and_reconnect(pilot):
    invite, _, token, _ = enroll(pilot)
    pilot.change(invite, True)
    nonce = secrets.token_hex(32)

    def send(operation, body, current=nonce):
        return pilot.worker(operation, token, "local", {"nonce": current, "payload": body})

    request = {"mode": "browser", "consent": True, "seconds": 60, "duty": 50}
    with pytest.raises(PermissionError):
        send("start", {**request, "consent": False})
    with pytest.raises(PermissionError):
        send("start", {**request, "duty": 51})
    with pytest.raises(ValueError):
        Policy(25, 241)
    send("start", request)
    job = send("claim", {})["job"]
    send("stop", {})
    with pytest.raises(Conflict):
        send("model", {field: job[field] for field in JOB_FIELDS})
    next_nonce = secrets.token_hex(32)
    send("start", request, next_nonce)
    assert send("claim", {}, next_nonce)["job"]["attempt"] == job["attempt"] + 1
    assert send("stop", {}) == {}
    assert pilot.snapshot()["devices"][0]["connected"]
    pilot.active["worker_a"].heartbeat = time.monotonic() - 16
    assert not pilot.snapshot()["devices"][0]["connected"]
    with pytest.raises(Conflict):
        send("status", {}, next_nonce)


def test_browser_duration_expiry_and_manual_resume(pilot):
    invitation, _, token, _ = enroll(pilot, seconds=3600)
    approved = pilot.change(invitation, True)
    assert approved["enrolled_until"] - time.time() > 3600
    nonce = secrets.token_hex(32)
    payload = {"mode": "browser", "consent": True, "seconds": 3600, "duty": 30}
    with pytest.raises(PermissionError, match="Explicit consent"):
        pilot.worker("start", token, "local", {"nonce": nonce, "payload": payload})
    assert pilot.worker("start", token, "local", {
        "nonce": nonce, "payload": {**payload, "extended_consent": True},
    })["session_remaining"] > 3599
    pilot.active["worker_a"].deadline = time.monotonic() - 1
    with pytest.raises(Conflict) as expired:
        pilot.worker("status", token, "local", {"nonce": nonce, "payload": {}})
    assert expired.value.code == "session_expired"
    assert pilot.invites.device(token, "local")["id"] == invitation
    nonce = secrets.token_hex(32)
    pilot.worker("start", token, "local", {"nonce": nonce, "payload": {**payload, "seconds": 120}})
    assert pilot.worker("status", token, "local", {"nonce": nonce, "payload": {}})["contribution"]["samples"] == 0


def test_pending_invitation_expiry_cannot_be_renewed(pilot):
    identifier, _, token, _ = enroll(pilot)
    with pilot.authority.session(write=True) as conn:
        conn.execute("UPDATE connect_invitations SET expires=?", (time.time() - 1,))
    assert pilot.invites.list()[0]["status"] == "expired"
    with pytest.raises(PermissionError) as denied:
        pilot.invites.device(token, "local")
    assert denied.value.code == "invitation_unavailable"
    with pytest.raises(ValueError, match="cannot be renewed"):
        pilot.invites.renew(identifier)
    assert pilot.invites.create(INVITE)[0] != identifier


def test_slot_owners_and_invitation_transitions_survive_restart(pilot):
    first, cancelled_link = pilot.invites.create(INVITE)
    assert pilot.snapshot()["slots"] == [{"node": "worker_a", "owner_id": first}, {"node": "worker_b", "owner_id": None}]
    with pytest.raises(ValueError, match="Worker A.*Research PC.*Cancel the unused invitation"):
        pilot.invites.create(INVITE)
    pilot.invites.cancel(first)
    with pytest.raises(PermissionError):
        pilot.invites.redeem(cancelled_link, secrets.token_hex(32), "local")
    expired, expired_link = pilot.invites.create(INVITE)
    with pilot.authority.session(write=True) as conn:
        conn.execute("UPDATE connect_invitations SET expires=? WHERE id=?", (time.time() - 1, expired))
    with pytest.raises(PermissionError):
        pilot.invites.redeem(expired_link, secrets.token_hex(32), "local")
    owner, _, token, _ = enroll(pilot)
    with pytest.raises(ValueError, match="pending approval"):
        pilot.invites.create(INVITE)
    with pytest.raises(ValueError, match="Only an unused invitation"):
        pilot.invites.cancel(owner)
    pilot.change(owner, True)

    reopened = Pilot(pilot.authority.root, 18766)
    try:
        snapshot = reopened.snapshot()
        rows = {row["id"]: row for row in snapshot["devices"]}
        assert rows[first]["status"] == "cancelled" and rows[first]["device_id"] is None
        assert rows[expired]["status"] == "expired" and rows[expired]["device_id"] is None
        assert rows[owner]["status"] == "approved" and not rows[owner]["connected"]
        assert snapshot["slots"][0]["owner_id"] == owner
        with pytest.raises(ValueError, match="Worker A.*Research PC.*Reconnect or re-invite"):
            reopened.invites.create(INVITE)
        with reopened.authority.session(write=True) as conn:
            conn.execute("UPDATE connect_invitations SET enrolled_until=0 WHERE id=?", (owner,))
        assert reopened.snapshot()["slots"][0]["owner_id"] is None
        reopened.renew_device(owner, reconnect=True)
        assert reopened.invites.device(token, "local", worker=True)["id"] == owner
    finally:
        reopened.close()


def test_release_and_reinvite_keep_committed_and_pending_updates(pilot, monkeypatch):
    monkeypatch.setattr("indian_ai_lab.connect.service.check_memory", lambda *_: None)
    start = {"mode": "browser", "consent": True, "seconds": 60, "duty": 50}
    sessions = {}

    def send(node, operation, payload):
        _, token, nonce = sessions[node]
        return pilot.worker(operation, token, "local", {"nonce": nonce, "payload": payload})

    def submit(node):
        pilot.active[node].next_claim = 0
        job = send(node, "claim", {})["job"]
        assignment = {field: job[field] for field in JOB_FIELDS}
        raw = send(node, "model", assignment)["checkpoint"].encode()
        checkpoint = verify_generation(raw, pilot.config, job["version"], job["checkpoint_sha256"], job["checkpoint_bytes"])
        gradient, loss = compute(pilot.config, checkpoint["state"]["parameters"], job["start"], job["count"])
        return send(node, "submit", {**assignment, "count": job["count"], "gradient_sum": gradient, "loss_sum": loss,
                                    "names": list(pilot.config.names), "start_ns": 1, "end_ns": 2})["update_id"]

    for node in ("worker_a", "worker_b"):
        identifier, _, token, _ = enroll(pilot, node=node)
        sessions[node] = (identifier, token, secrets.token_hex(32))
        pilot.change(identifier, True)
        send(node, "start", start)
        submit(node)
    pilot.tick()
    checkpoint = pilot.snapshot()["checkpoint"]
    pending = submit("worker_a")
    identifier, old_token, _ = sessions["worker_a"]
    assert pilot.release_slot(identifier)["status"] == "released"
    with pytest.raises(PermissionError):
        send("worker_a", "claim", {})
    assert pilot.snapshot()["slots"][0]["owner_id"] is None

    replacement, _ = pilot.invites.create({**INVITE, "label": "Another laptop"})
    with pytest.raises(ValueError, match="Another laptop"):
        pilot.reinvite_device(identifier)
    pilot.invites.cancel(replacement)
    secret = pilot.reinvite_device(identifier)
    new_token = secrets.token_hex(32)
    with pytest.raises(PermissionError, match="consent"):
        pilot.invites.redeem(secret, new_token, "local")
    assert pilot.invites.redeem(secret, new_token, "local", consent=True)["id"] == identifier
    with pytest.raises(PermissionError):
        pilot.invites.device(new_token, "local", worker=True)
    pilot.change(identifier, True)
    pilot.close()

    with pilot.authority.session() as conn:
        assert conn.execute("SELECT 1 FROM jobs WHERE update_id=?", (pending,)).fetchone()
    reopened = Pilot(pilot.authority.root, 18766)
    try:
        report = reopened.report(identifier)
        assert (report["round"], report["checkpoint"]) == (1, checkpoint)
        record = report["devices"][0]
        assert record["device_id"] == identifier
        assert (record["contribution"]["committed"], record["contribution"]["pending"]) == (1, 1)
        assert record["sessions"][0]["reason"] == "Founder released slot"
        with pytest.raises(PermissionError):
            reopened.invites.device(old_token, "local", worker=True)
        request = {"nonce": secrets.token_hex(32), "payload": start}
        with pytest.raises(PermissionError):
            reopened.worker("start", new_token, "local", {**request, "payload": {**start, "consent": False}})
        reopened.worker("start", new_token, "local", request)
        assert reopened.stop_sessions() == 1
        assert reopened.report(identifier)["totals"]["pending"] == 1
    finally:
        reopened.close()


def test_stop_all_and_release_require_founder_confirmation(tmp_path, pilot):
    local, _, local_token, _ = enroll(pilot)
    remote, _, remote_token, _ = enroll(pilot, node="worker_b", audience="peer")
    start = {"mode": "browser", "consent": True, "seconds": 60, "duty": 50}
    for identifier, credential, audience in ((local, local_token, "local"), (remote, remote_token, "peer")):
        pilot.change(identifier, True)
        pilot.worker("start", credential, audience, {"nonce": secrets.token_hex(32), "payload": start})

    workspace = Workspace(tmp_path)
    with Server(workspace, 0) as studio, WorkerServer(0) as worker, Gateway(
        0, "https://pilot.trycloudflare.com", secrets.token_hex(32), pilot.config.run_id, participant_only=True,
    ) as gateway:
        worker.pilot = pilot
        studio.connect = worker
        studio.internet = tunnel = internet.InternetPilot(tmp_path, worker)
        worker.gate = link = LocalPilotLink(gateway)

        def retire_route():
            if tunnel.stop.wait(5):
                tunnel._retire(gateway, link)

        tunnel.thread = threading.Thread(target=retire_route)
        tunnel.thread.start()
        listener = threading.Thread(target=studio.serve_forever, kwargs={"poll_interval": 0.02})
        listener.start()
        session, csrf = studio.login()
        headers = {"Origin": studio.url, "Content-Type": "application/json", "Cookie": f"{COOKIE}={session}"}

        def post(operation, data, token=csrf):
            connection = http.client.HTTPConnection("127.0.0.1", studio.server_port, timeout=5)
            try:
                connection.request("POST", "/api/connect/" + operation, json.dumps(data), {**headers, "X-CSRF-Token": token})
                response = connection.getresponse()
                return response.status, json.loads(response.read())
            finally:
                connection.close()

        try:
            assert post("stop_sessions", {"confirm": True}, token="wrong")[0] == 403
            assert post("stop_sessions", {"confirm": False})[0] == 400
            assert post("release_slot", {"id": local})[0] == 400
            assert len(pilot.active) == 2 and link.enabled
            status, result = post("stop_sessions", {"confirm": True})
            assert status == 200 and result["disconnected"] == 2
            assert not pilot.active and not link.enabled
            tunnel.thread.join(5)
            assert not tunnel.thread.is_alive() and worker.gate is None
            rows = {row["id"]: row for row in pilot.snapshot()["devices"]}
            assert (rows[local]["status"], rows[remote]["status"]) == ("approved", "revoked")
            assert rows[local]["session_reason"] == rows[remote]["session_reason"] == "Founder stopped all sessions"
            assert post("reconnect", {"id": local})[1]["link"] == worker.origin + "/"
            assert post("release_slot", {"id": local, "confirm": True})[0] == 200
            assert pilot.snapshot()["slots"][0]["owner_id"] is None
        finally:
            tunnel.shutdown()
            studio.shutdown()
            listener.join(5)


def test_studio_manages_local_shared_ledger(tmp_path, monkeypatch):
    monkeypatch.setattr("indian_ai_lab.web.server.ensure_resources", lambda *_: None)
    settings = {"run": "studio_local", "rounds": 2, "workload": "linear_fp64", "dynamic": True, "resume": False}
    with Server(Workspace(tmp_path), 0) as studio:
        with pytest.raises(ValueError, match="verified workload"):
            studio.open_local_connect({**settings, "workload": "decoder_fp32_single_window_v1"})
        with pytest.raises(ValueError, match="No existing shared ledger"):
            studio.open_local_connect({**settings, "resume": True})
        opened = studio.open_local_connect(settings)
        assert opened["local_origin"].startswith("http://127.0.0.1:")
        assert studio.connect.gate is None
        first = studio.connect.pilot.snapshot()
        with pytest.raises(RuntimeError, match="Close the active shared run"):
            studio.open_local_connect(settings)
        studio.close_local_connect()
        assert studio.connect is None
        with pytest.raises(ValueError, match="already exists"):
            studio.open_local_connect(settings)
        with pytest.raises(ValueError, match="scheduler version"):
            studio.open_local_connect({**settings, "resume": True, "dynamic": False})
        studio.open_local_connect({**settings, "resume": True})
        resumed = studio.connect.pilot.snapshot()
        assert resumed["checkpoint"] == first["checkpoint"] and resumed["round"] == first["round"] == 0
        assert resumed["paused"] and resumed["scheduler_version"] == 2


def test_versioned_policy_requires_consent_and_preserves_identity(pilot):
    identifier, _, token, _ = enroll(pilot, seconds=120, duty=25)
    pilot.change(identifier, True)
    nonce = secrets.token_hex(32)

    def send(operation, payload):
        return pilot.worker(operation, token, "local", {"nonce": nonce, "payload": payload})

    initial = {"mode": "browser", "consent": True, "seconds": 120, "duty": 25}
    send("start", initial)
    proposed = pilot.update_policy(identifier, 50, 900)
    assert proposed["offered_policy"] == {"duty": 50, "seconds": 900}
    assert proposed["seconds"] == 120
    assert send("status", {})["policy"]["policy_version"] == 2
    assert send("status", {})["session_remaining"] <= 120
    send("stop", {})
    nonce = secrets.token_hex(32)
    request = {**initial, "seconds": 900, "duty": 50, "extended_consent": True, "policy_version": 2}
    with pytest.raises(PermissionError):
        send("start", request)
    with pytest.raises(PermissionError, match="policy changed"):
        send("start", {**request, "policy_version": 1, "policy_consent": True})
    with pytest.raises(PermissionError, match="Explicit consent"):
        send("start", {**request, "extended_consent": False, "policy_consent": True})
    assert 899 < send("start", {**request, "policy_consent": True})["session_remaining"] <= 900
    assert send("policy", {})["offered_policy"] is None
    pilot.update_policy(identifier, 10, 300)
    with pytest.raises(Conflict) as reduced:
        send("claim", {})
    assert reduced.value.code == "policy_changed"
    pilot.pause_device(identifier, True)
    with pytest.raises(Conflict):
        send("start", {**initial, "duty": 10})
    pilot.pause_device(identifier, False)
    assert not pilot.snapshot()["devices"][0]["connected"]
    send("start", {**initial, "duty": 10})
    pilot.disconnect_device(identifier)
    with pytest.raises(Conflict):
        send("claim", {})
    assert pilot.renew_device(identifier)["id"] == identifier
    assert pilot.invites.device(token, "local", worker=True)["id"] == identifier
    history = pilot.report(identifier)["devices"][0]
    assert [session["seconds"] for session in history["sessions"]] == [120, 900, 120]
    assert history["sessions"][-1]["reason"] == "Founder disconnected device"


def test_live_telemetry_and_accepted_commit_accounting(pilot, monkeypatch):
    monkeypatch.setattr("indian_ai_lab.connect.service.check_memory", lambda *_: None)
    clients = []
    for node in ("worker_a", "worker_b"):
        identifier, secret, token, _ = enroll(pilot, node=node)
        pilot.change(identifier, True)
        nonce = secrets.token_hex(32)

        def send(operation, payload, token=token, nonce=nonce):
            return pilot.worker(operation, token, "local", {"nonce": nonce, "payload": payload})

        send("start", {"mode": "browser", "consent": True, "seconds": 60, "duty": 50})
        with pytest.raises(ValueError):
            send("status", {"gpu_percent": 25})
        send("status", {"logical_cpus": 12, "estimated_memory_gib": 16, "webgpu": True,
                        "webgpu_architecture": "gen-12lp", "rtt_ms": 170})
        pilot.record_traffic(token, "local", 24, 60)
        clients.append((identifier, secret, token, nonce, send))

    for index, (identifier, secret, token, nonce, send) in enumerate(clients):
        job = send("claim", {})["job"]
        payload = {field: job[field] for field in JOB_FIELDS}
        assert pilot.browser_progress(identifier)["contribution"]["assigned_round"] == 1
        assert pilot.browser_progress(identifier)["contribution"]["pending"] == 0
        gradient, loss = compute(pilot.config, pilot.config.initial_state()["parameters"], job["start"], job["count"])
        result = {**payload, "count": job["count"], "gradient_sum": gradient, "loss_sum": loss,
                  "names": list(pilot.config.names), "start_ns": 1, "end_ns": 13900001}
        with pytest.raises(ValueError):
            send("submit", {**result, "count": 0})
        send("submit", result)
        assert send("submit", result)["duplicate"]
        if index == 0:
            pilot.tick()
            report = pilot.report(identifier)
            row = report["devices"][0]
            counts = row["contribution"]
            assert (counts["accepted"], counts["pending"], counts["committed"], counts["samples"]) == (1, 1, 0, 0)
            assert counts["latest_accepted"]["round"] == 1
            assert counts["compute_ms"] == 13.9
            assert report["traffic_bytes"] == 84
            assert row["latency"][0]["rtt_ms"] == 170
            assert row["rejected"] == row["duplicates"] == 1
            serialized = json.dumps(report)
            assert all(value not in serialized for value in (secret, token, nonce, "webgpu_architecture"))
    pilot.tick()
    report = pilot.report()
    assert report["round"] == 1
    assert report["traffic_bytes"] == 168
    assert sum(row["contribution"]["samples"] for row in report["devices"]) == report["history"][0]["count"]
    assert all(row["contribution"]["committed"] == 1 and row["contribution"]["pending"] == 0 for row in report["devices"])
    device = pilot.snapshot()["devices"][0]
    assert device["hardware"]["estimated_memory_gib"] == 16
    assert not device["telemetry_stale"]
    pilot.active[device["node"]].heartbeat = time.monotonic() - 16
    rows = {row["id"]: row for row in pilot.snapshot()["devices"]}
    assert rows[device["id"]]["telemetry_stale"]
    assert rows[device["id"]]["connection_error"] == "Worker heartbeat timed out"


@pytest.mark.parametrize("scenario", ["recovery", "replacement", "public_dns_fallback"])
def test_internet_dns_retry_and_owned_connector_cleanup(tmp_path, pilot, monkeypatch, scenario):
    monkeypatch.setattr("indian_ai_lab.connect.service.check_memory", lambda *_: None)
    local, _, local_token, _ = enroll(pilot)
    invitation, _, token, _ = enroll(pilot, node="worker_b", audience="peer")
    for identifier, credential, audience in ((local, local_token, "local"), (invitation, token, "peer")):
        pilot.change(identifier, True)
        nonce = secrets.token_hex(32)

        def send(operation, payload, credential=credential, audience=audience, nonce=nonce):
            return pilot.worker(operation, credential, audience, {"nonce": nonce, "payload": payload})

        send("start", {"mode": "browser", "consent": True, "seconds": 40, "duty": 30})
        job = send("claim", {})["job"]
        assignment = {field: job[field] for field in JOB_FIELDS}
        raw = send("model", assignment)["checkpoint"].encode()
        checkpoint = verify_generation(raw, pilot.config, 0, job["checkpoint_sha256"], job["checkpoint_bytes"])
        gradient, loss = compute(pilot.config, checkpoint["state"]["parameters"], job["start"], job["count"])
        send("submit", {**assignment, "count": job["count"], "gradient_sum": gradient, "loss_sum": loss,
                        "names": list(pilot.config.names), "start_ns": 1, "end_ns": 200001})
    pilot.tick()
    totals = pilot.browser_progress(invitation)["contribution"]
    assert totals["committed_assignments"] == totals["accepted"] == 1
    assert totals["compute_ms"] == 0.2
    active_local = pilot.active["worker_a"]
    before = pilot.snapshot()
    assert before["round"] == 1
    pids = []
    lookups = []
    transitions = []

    class Connector:
        def __init__(self, *_args, **_kwargs):
            self.pid = 0
            self.returncode = None
            self.hostname = f"tunnel-{len(pids) + 1}.trycloudflare.com"
            assert all(child.returncode is not None for child in pids)
            pids.append(self)
            self.stdout = io.BytesIO(f"| https://{self.hostname} |\nRegistered tunnel connection\n".encode())

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = 0

        def wait(self, timeout):
            return self.returncode

    def system_dns(host, *_args, **_kwargs):
        lookups.append(host)
        if (scenario == "public_dns_fallback" or (scenario == "replacement" and host == pids[0].hostname)
                or len(lookups) == 1):
            raise socket.gaierror(11001, "unknown hostname")
        return ["address"]

    def verify(origin, address):
        assert address == ("1.1.1.1" if scenario == "public_dns_fallback" else None)
        assert origin == f"https://{pids[-1].hostname}"
        assert tunnel.status()["origin"] is None
        assert tunnel.status()["state"] == "https_verifying"

    with WorkerServer(0) as worker:
        worker.pilot = pilot
        tunnel = internet.InternetPilot(tmp_path, worker)
        publish = tunnel._publish

        def record(state, message, **details):
            transitions.append((state, message))
            publish(state, message, **details)
            if state == "ready":
                tunnel.stop.set()

        monkeypatch.setattr(internet.subprocess, "Popen", Connector)
        monkeypatch.setattr(internet, "DNS_BACKOFF", (0, 0))
        answer = (internet.DNSAnswer("NXDOMAIN") if scenario == "replacement" else
                  internet.DNSAnswer("resolved", "1.1.1.1"))
        monkeypatch.setattr(internet, "public_dns", lambda *_: answer)
        # Patch through the internet module only. Gateway loopback connections still use real sockets.
        monkeypatch.setattr(internet, "socket", type("Resolver", (), {
            "getaddrinfo": staticmethod(system_dns), "SOCK_STREAM": socket.SOCK_STREAM, "gaierror": socket.gaierror,
        }))
        monkeypatch.setattr(internet, "check_participant", verify)
        monkeypatch.setattr(tunnel, "_publish", record)
        monkeypatch.setattr(internet.LocalPilotLink, "ready", lambda *_: True)
        tunnel._run(tmp_path / "cloudflared.exe")
        assert worker.gate is None
    assert len(pids) == (2 if scenario == "replacement" else 1)
    assert all(child.returncode == 0 and child.stdout.closed for child in pids)
    assert transitions[-1][0] == "ready"
    assert {state for state, _ in transitions} >= {"starting", "connector_registered", "dns_resolving", "https_verifying"}
    expected = "Both public resolvers" if scenario == "replacement" else "local resolver or cache"
    assert any(expected in message for _, message in transitions)
    assert tunnel.status()["origin"] is None
    assert tunnel.status()["state"] == "idle"
    assert not list(tmp_path.glob("quick-*"))
    after = pilot.snapshot()
    for field in ("run", "round", "checkpoint", "epoch", "paused"):
        assert before[field] == after[field]
    assert pilot.active["worker_a"] is active_local
    assert pilot.browser_progress(invitation)["contribution"] == totals
    with pytest.raises(PermissionError):
        pilot.invites.device(token, "peer")
    replacement_link = pilot.invites.reissue(invitation)
    new_token = secrets.token_hex(32)
    assert pilot.invites.redeem(replacement_link, new_token, "peer", consent=True)["id"] == invitation
    with pytest.raises(PermissionError):
        pilot.invites.device(new_token, "peer", worker=True)
    pilot.change(invitation, True)
    assert pilot.invites.device(new_token, "peer", worker=True)["id"] == invitation


def test_mixed_rounds_duplicate_stale_and_weighted_reference(pilot, monkeypatch):
    monkeypatch.setattr("indian_ai_lab.connect.service.check_memory", lambda *_: None)
    calls = []
    for slot, mode in (("worker_a", "native"), ("worker_b", "browser")):
        invite, _, token, _ = enroll(pilot, mode=mode, node=slot)
        pilot.change(invite, True)
        if mode == "native":
            worker = secrets.token_hex(32)
            pilot.invites.activate(pilot.invites.pair(token, "local"), worker, "local")
            token = worker
        nonce = secrets.token_hex(32)
        calls.append((slot, token, nonce))
        pilot.worker("start", token, "local", {"nonce": nonce, "payload": {
            "mode": mode, "consent": True, "seconds": 60, "duty": 50,
        }})

    for step in range(1, 6):
        for slot, token, nonce in calls:
            def send(operation, payload, token=token, nonce=nonce):
                return pilot.worker(operation, token, "local", {"nonce": nonce, "payload": payload})

            pilot.active[slot].next_claim = 0
            job = send("claim", {})["job"]
            assignment = {field: job[field] for field in JOB_FIELDS}
            with pytest.raises(Conflict, match="epoch"):
                send("model", {**assignment, "epoch": 2})
            with pytest.raises(ValueError):
                send("model", {**assignment, "version": step})
            model = send("model", assignment)["checkpoint"].encode("utf-8")
            pack = verify_generation(model, pilot.config, step - 1, job["checkpoint_sha256"], job["checkpoint_bytes"])
            gradient, loss = compute(pilot.config, pack["state"]["parameters"], job["start"], job["count"])
            update = {**assignment, "count": job["count"], "gradient_sum": gradient, "loss_sum": loss,
                      "names": list(pilot.config.names), "start_ns": 1, "end_ns": 2}
            with pytest.raises(ValueError):
                send("submit", {**update, "gradient_sum": [1, float("inf")]})
            assert send("submit", update)["duplicate"] is False
            assert send("submit", update)["duplicate"] is True
            with pytest.raises(Conflict):
                send("submit", {**update, "end_ns": 3})
        pilot.tick()
    assert pilot.snapshot()["round"] == 5
    expected, _ = reference(pilot.config)
    ledger = pilot.authority.status(pilot.keys["admin"], full=True)
    checkpoint = ledger["rounds"][-1]
    assert checkpoint["count"] == sum(count for _, count in pilot.config.ranges(5))
    with pilot.authority.session() as conn:
        row = conn.execute("SELECT * FROM run").fetchone()
        assert pilot.authority._current(row)[1]["state"] == expected


@contextmanager
def service(pilot, gate=None, context=None):
    with WorkerServer(0, gate) as listener:
        listener.pilot = pilot
        if context is not None:
            listener.socket = context.wrap_socket(listener.socket, server_side=True)
        thread = threading.Thread(target=listener.serve_forever, kwargs={"poll_interval": .02})
        thread.start()
        try:
            yield listener
        finally:
            listener.shutdown()
            thread.join()


def test_worker_listener_does_not_serve_studio(pilot):
    import http.client

    gate = TailscaleIngress("founder.example.ts.net", "100.64.0.2", "approved@example.net", "100.64.0.1", True)
    identity = {"Host": gate.host, "X-Forwarded-Proto": "https", "X-Forwarded-For": gate.peer,
                "Tailscale-User-Login": gate.login}
    with service(pilot, gate) as listener:
        def request(method, route, **headers):
            connection = http.client.HTTPConnection("127.0.0.1", listener.server_port)
            try:
                connection.request(method, route, headers=headers)
                response = connection.getresponse()
                return response.status, response.read()
            finally:
                connection.close()

        for path in ("/api/login", "/api/connect", "/api/cluster", "/control/shutdown", "/ca.pem", "/server.key"):
            assert request("GET", path, **identity)[0] == 404
        assert request("GET", "/", **identity)[0] == 200
        assert request("GET", "/", **{**identity, "X-Forwarded-For": "100.64.0.3"})[0] == 403
        assert request("GET", "/", **{**identity, "Tailscale-User-Login": "different@example.net"})[0] == 403
        assert request("POST", "/api/v1/redeem", Origin="https://unrelated.example")[0] == 403
        assert request("POST", "/api/v1/redeem", Origin=listener.origin,
                       **{"Content-Type": "application/json", "Content-Length": str(32769)})[0] == 400


def test_serve_status_only_accepts_the_private_worker_route(monkeypatch):
    gate = TailscaleIngress("founder.example.ts.net", "100.64.0.2", "approved@example.net", "100.64.0.1", True)
    backend = "http://127.0.0.1:18766"
    route = {"TCP": {"443": {"HTTPS": True}},
             "Web": {gate.host + ":443": {"Handlers": {"/": {"Proxy": backend}}}}}
    settings = {"Foreground": {"pilot": route}}
    monkeypatch.setattr("indian_ai_lab.connect.network._tailscale", lambda: "tailscale")
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: json.dumps(settings).encode())
    assert gate.ready(backend)
    assert not gate.ready("http://127.0.0.1:8765")
    settings["AllowFunnel"] = {gate.host + ":443": True}
    assert not gate.ready(backend)
    settings.pop("AllowFunnel")
    route["Web"][gate.host + ":443"]["Handlers"]["/admin"] = {"Proxy": "http://127.0.0.1:8765"}
    assert not gate.ready(backend)


def test_tailscale_discovery_matches_the_cli_device_name(monkeypatch):
    snapshot = {
        "BackendState": "Running",
        "Self": {"DNSName": "Founder.Example.ts.net.", "TailscaleIPs": ["100.64.0.1"]},
        "Peer": {"known": {"HostName": "WINDOWS-RESEARCH", "DNSName": "research.example.ts.net.",
                           "Online": False, "TailscaleIPs": ["100.64.0.2"], "UserID": 2}},
        "User": {"2": {"LoginName": "approved@example.net"}},
    }
    monkeypatch.setattr("indian_ai_lab.connect.network._tailscale", lambda: "tailscale")
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: json.dumps(snapshot).encode())
    gate = TailscaleIngress.discover("research")
    assert gate == TailscaleIngress.discover("windows-research")
    assert gate.origin == "https://founder.example.ts.net"
    assert gate.peer == "100.64.0.2"
    assert not gate.peer_online
    with pytest.raises(ValueError, match="unique"):
        TailscaleIngress.discover("someone-else")


@pytest.fixture
def connect_tls(tmp_path):
    import importlib.util

    openssl = shutil.which("openssl")
    if not openssl and os.name == "nt":
        candidate = Path(os.environ["ProgramFiles"]) / "Git/usr/bin/openssl.exe"
        openssl = str(candidate) if candidate.is_file() else None
    if not openssl:
        pytest.skip("OpenSSL is needed to provision the TLS identity fixture")
    path = Path(__file__).resolve().parents[2] / "scripts/provision_private_tls.py"
    spec = importlib.util.spec_from_file_location("provision_private_tls", path)
    provision = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(provision)
    certificate, key, ca = provision.issue(Path(openssl), tmp_path, "127.0.0.1")
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(certificate, key)
    return tls, ca


def test_native_tls_identity_reuses_public_ca_fixture(pilot, connect_tls):
    tls, ca = connect_tls
    with service(pilot, context=tls) as listener:
        unknown = HTTPSWorker(f"https://127.0.0.1:{listener.server_port}")
        with pytest.raises(ssl.SSLCertVerificationError):
            unknown.call("device", {})
        wrong_host = HTTPSWorker(f"https://localhost:{listener.server_port}")
        wrong_host.tls.load_verify_locations(ca)
        with pytest.raises(ssl.SSLCertVerificationError):
            wrong_host.call("device", {})
        unknown.tls.load_verify_locations(ca)
        with pytest.raises(Rejected, match="outside"):
            unknown.call("device", {})


def test_gateway_separates_routes_and_relays_approved_worker(pilot, connect_tls, monkeypatch):
    # The in-process fixture shares pytest's imported runtimes. Check host limits separately.
    monkeypatch.setattr("indian_ai_lab.connect.service.check_memory", lambda *_: None)
    tls, ca = connect_tls
    trust = ssl.create_default_context(cafile=str(ca))
    with socket.socket() as reserve:
        reserve.bind(("127.0.0.1", 0))
        port = reserve.getsockname()[1]
    origin = f"https://127.0.0.1:{port}"
    key = secrets.token_hex(32)
    link = GatewayLink(origin, key, pilot.config.run_id, context=trust)
    pilot.package = NativePackage(b"MZ-test-payload", sha256(b"MZ-test-payload"))
    with Gateway(port, origin, key, pilot.config.run_id, tls=tls) as gateway, service(pilot, link) as worker:
        server = threading.Thread(target=gateway.serve_forever)
        server.start()
        agent = threading.Thread(target=link.run, args=(worker.origin,))

        def request(path, body=None, context=trust, **headers):
            connection = http.client.HTTPSConnection("127.0.0.1", port, context=context, timeout=5)
            try:
                connection.request("GET" if body is None else "POST", path, body, headers)
                response = connection.getresponse()
                return response.status, response.read()
            finally:
                connection.close()

        try:
            with pytest.raises(ssl.SSLCertVerificationError):
                request("/", context=ssl.create_default_context())
            assert request("/relay/v1/pull")[0] == 403
            assert request("/relay/v1/pull", Authorization="Bearer " + secrets.token_hex(32))[0] == 403
            assert request("/relay/v1/pull", Authorization="Bearer " + key, **{"X-Rudra-Run": "other_run"})[0] == 403
            assert request("/api/v1/info")[0] == 503
            for route in ("/api/connect", "/control/shutdown", "/api/login", "/../server.key"):
                assert request(route)[0] == 404
            assert request("/api/v1/redeem", b"{}", Origin="https://wrong.example")[0] == 403
            # Reject the advertised size before reading the body. Sending a full
            # TLS record while the server closes makes the assertion race Winsock.
            assert request("/api/v1/redeem", b"{}", Origin=origin, **{
                "Content-Type": "application/json", "Content-Length": "32769",
            })[0] == 400
            agent.start()
            for _ in range(100):
                if link.ready(worker.origin):
                    break
                time.sleep(.03)
            assert request("/api/v1/info")[0] == 200
            invitation, secret = pilot.invites.create({**INVITE, "audience": "peer", "mode": "native"})
            client = HTTPSWorker(origin)
            client.tls = trust
            device = secrets.token_hex(32)
            with pytest.raises(Rejected, match="consent"):
                client.call("redeem", {"invitation": secret, "device": device})
            assert client.call("redeem", {"invitation": secret, "device": device,
                                          "name": "QA Windows", "consent": True})["label"] == "QA Windows"
            pilot.change(invitation, True)
            headers = {"Content-Type": "application/json", "Origin": origin, "Authorization": "Bearer " + device}
            assert request("/api/v1/native", b"{}", **headers) == (200, b"MZ-test-payload")
            client.token = device
            pair = client.call("pair", {})["code"]
            client.token = secrets.token_hex(32)
            client.call("activate", {"code": pair, "worker": client.token})
            with pytest.raises(Rejected, match="used"):
                client.call("activate", {"code": pair, "worker": client.token})
            nonce = secrets.token_hex(32)
            client.call("worker/start", {"nonce": nonce, "payload": {
                "mode": "native", "consent": True, "seconds": 60, "duty": 50,
                "telemetry": {"logical_cpus": 8, "ram_total_mib": 8000, "ram_available_mib": 2500},
            }})
            assert client.call("worker/claim", {"nonce": nonce, "payload": {}})["job"]["round"] == 1
            row = pilot.snapshot()["devices"][0]
            assert row["connected"] and row["upload"] > 0 and row["download"] > 0
            assert row["hardware"]["ram_available_mib"] == 2500
            link.enabled = False
            pilot.disconnect_audience("peer")
            assert not pilot.snapshot()["devices"][0]["connected"]
        finally:
            link.stop.set()
            if agent.ident:
                agent.join(timeout=5)
            gateway.shutdown()
            server.join()


def test_tensor_worker_uses_the_existing_tls_gateway(tmp_path, connect_tls, monkeypatch):
    from dataclasses import asdict

    from indian_ai_lab.connect.decoder import DecoderPilot, debug_config
    from indian_ai_lab.connect.native_decoder import TorchDecoder
    from indian_ai_lab.connect.tensors import CHUNK, MIME, WIRE, pack, unpack, validate_chunk
    from indian_ai_lab.connect.tensors import reference as tensor_reference
    from indian_ai_lab.data_factory.config import canonical
    from indian_ai_lab.distributed.binary_transport import Artifact

    monkeypatch.setattr("indian_ai_lab.connect.service.check_memory", lambda *_: None)
    monkeypatch.setattr("indian_ai_lab.distributed.process.check_memory", lambda *_: None)
    monkeypatch.setattr("indian_ai_lab.connect.native_decoder.check_memory", lambda *_: None)
    config = debug_config(Path(__file__).resolve().parents[2], tmp_path / "fixture", "decoder_tls", 1)
    pilot = Pilot(tmp_path / "decoder_tls", 18766, decoder=DecoderPilot(config), dynamic=True)
    tls, ca = connect_tls
    trust = ssl.create_default_context(cafile=str(ca))
    key = secrets.token_hex(32)
    with Gateway(0, None, key, config.run_id, tls=tls) as gateway:
        origin = gateway.origin = f"https://127.0.0.1:{gateway.server_port}"
        link = GatewayLink(origin, key, config.run_id, context=trust)
        with service(pilot, link) as worker:
            listener = threading.Thread(target=gateway.serve_forever, kwargs={"poll_interval": 0.02})
            relay = threading.Thread(target=link.run, args=(worker.origin,))
            listener.start()
            relay.start()
            try:
                until = time.monotonic() + 4
                while not link.ready(worker.origin) and time.monotonic() < until:
                    time.sleep(0.03)
                identifier, _, token, _ = enroll(pilot, audience="peer", workload=config.task, duty=100)
                pilot.change(identifier, True)
                client = HTTPSWorker(origin, token)
                client.tls = trust
                nonce = secrets.token_hex(32)

                def call(operation, data):
                    return client.call("worker/" + operation, {"nonce": nonce, "payload": data})

                info = call("start", {"mode": "browser", "duty": 100, "seconds": 60, "consent": True,
                                      "workload": config.task,
                                      "capability": {"backend": "browser_cpu", "architecture": "scratch_decoder_v1",
                                                     "representation": "F32", "wire": WIRE}})
                task = TorchDecoder("cpu")
                for slot in (0, 1):
                    job = call("claim", {})["job"]
                    assert job["slot"] == slot
                    bound = tensor_reference({**job, "identity": info["identity"]})
                    artifact = Artifact(**call("tensor_describe", bound))
                    weights = bytearray()
                    for offset in range(0, artifact.size_bytes, CHUNK):
                        raw = client.request("worker/tensor_get", canonical({
                            "nonce": nonce, "payload": {**bound, "offset": offset},
                        }), "application/json")
                        header, chunk = unpack(raw)
                        validate_chunk(header, chunk, offset, artifact.size_bytes)
                        weights.extend(chunk)
                    assert sha256(weights) == artifact.sha256
                    report, gradient, _ = task.compute(info["decoder"], job, bytes(weights))
                    report.pop("serialize_ms")
                    submission = {**bound, **report, "artifact": asdict(Artifact(len(gradient), sha256(gradient)))}
                    assert call("tensor_begin", submission) == {"offset": 0}
                    for offset in range(0, len(gradient), CHUNK):
                        chunk = gradient[offset:offset + CHUNK]
                        frame = pack({"nonce": nonce, "payload": {**bound, "offset": offset, "sha256": sha256(chunk)}}, chunk)
                        if slot == offset == 0:
                            # The gateway rejects the media type from the headers.
                            # A full body can race TLS shutdown before the client reads the rejection.
                            connection = http.client.HTTPSConnection(
                                "127.0.0.1", gateway.server_port, timeout=4, context=trust,
                            )
                            try:
                                connection.request("POST", "/api/v1/worker/tensor_put", headers={
                                    "Origin": origin, "Authorization": "Bearer " + token,
                                    "Content-Type": "application/json", "Content-Length": str(len(frame)),
                                })
                                assert connection.getresponse().status == 400
                            finally:
                                connection.close()
                        receipt = client.request("worker/tensor_put", frame, MIME)
                        assert json.loads(receipt)["offset"] == offset + len(chunk)
                    ack = call("tensor_finish", submission)
                    assert call("tensor_finish", submission) == {**ack, "duplicate": True}
                    time.sleep(0.26)
                until = time.monotonic() + 5
                while pilot.snapshot()["round"] == 0 and time.monotonic() < until:
                    time.sleep(0.03)
                assert pilot.report()["devices"][0]["contribution"]["committed"] == 2
                checkpoint = pilot.snapshot()["checkpoint"]
                assert pilot.stop_sessions() == 1
                assert pilot.release_slot(identifier)["status"] == "released"
            finally:
                link.stop.set()
                relay.join(5)
                gateway.shutdown()
                listener.join(5)
                pilot.close()
    reopened = Pilot(pilot.authority.root, 18766, decoder=DecoderPilot(config), dynamic=True)
    try:
        assert reopened.snapshot()["checkpoint"] == checkpoint
        assert reopened.report(identifier)["totals"]["committed"] == 2
    finally:
        reopened.close()


def test_temporary_gateway_public_routes_and_exact_origin(pilot):
    origin = "https://verified-name.trycloudflare.com"
    key = secrets.token_hex(32)
    with Gateway(0, None, key, pilot.config.run_id, participant_only=True) as gateway:
        with service(pilot) as worker:
            listener = threading.Thread(target=gateway.serve_forever, kwargs={"poll_interval": 0.02})
            listener.start()

            def request(path, body=None, host="verified-name.trycloudflare.com", **extra):
                client = http.client.HTTPConnection("127.0.0.1", gateway.server_port, timeout=3)
                headers = {"Host": host, "Content-Type": "application/json", "Origin": origin, **extra}
                try:
                    client.request("GET" if body is None else "POST", path, body, headers)
                    reply = client.getresponse()
                    return reply.status, reply.read()
                finally:
                    client.close()

            link = None
            relay = None
            try:
                assert request("/")[0] == 403
                gateway.origin = origin
                link = worker.gate = LocalPilotLink(gateway)
                relay = threading.Thread(target=link.run, args=(worker.origin,))
                relay.start()
                deadline = time.monotonic() + 3
                while not link.ready(worker.origin) and time.monotonic() < deadline:
                    time.sleep(0.02)
                status, page = request("/")
                assert status == 200 and b"RUDRA Connect" in page
                assert key.encode() not in page and link.local_key.encode() not in page
                assert request("/theme.css")[0] == 200
                status, info = request("/api/v1/info")
                assert status == 200 and json.loads(info)["workload"] == "linear_fp64"
                assert request("/", host="wrong.trycloudflare.com")[0] == 403
                for path in ("/api/studio", "/api/connect", "/checkpoints/step_000024/model.safetensors",
                             "/.env", "/relay/v1/pull"):
                    assert request(path, **{"Authorization": f"Bearer {key}", "X-Rudra-Run": pilot.config.run_id})[0] == 404
                assert request("/api/v1/native", b"{}")[0] == 404
                assert request("/api/v1/device", b"{}", Origin="https://other.trycloudflare.com")[0] == 403
                assert request("/api/v1/device", b"{")[0] == 400
                assert request("/api/v1/device", b"x" * 70_000)[0] == 400
                assert request("/api/v1/worker/claim", b"{}")[0] in {400, 403}
                codes = {request("/api/v1/redeem", b"{}")[0] for _ in range(40)}
                assert 429 in codes
            finally:
                if link and relay:
                    link.stop.set()
                    relay.join(4)
                gateway.shutdown()
                listener.join(4)


def test_retiring_remote_invitations_preserves_local_access_and_device_identity(pilot):
    peer, secret, peer_token, _ = enroll(pilot, audience="peer")
    pilot.change(peer, True)
    pilot.invites.rename(peer, "Remote research PC")
    local_id, _, local_token, _ = enroll(pilot, node="worker_b")
    pilot.change(local_id, True)

    pilot.invites.retire_remote()
    assert pilot.invites.device(local_token, "local", worker=True)["id"] == local_id
    with pytest.raises(PermissionError):
        pilot.invites.device(peer_token, "peer", worker=True)
    with pytest.raises(PermissionError):
        pilot.invites.redeem(secret, secrets.token_hex(32), "peer")
    row = next(row for row in pilot.snapshot()["devices"] if row["id"] == peer)
    assert (row["device_id"], row["label"], row["status"]) == (peer, "Remote research PC", "revoked")
    pending, old_link = pilot.invites.create({**INVITE, "audience": "peer"})
    pilot.invites.retire_remote()
    _, replacement = pilot.invites.create({**INVITE, "audience": "peer"})
    with pytest.raises(PermissionError):
        pilot.invites.redeem(old_link, secrets.token_hex(32), "peer")
    assert pilot.invites.redeem(replacement, secrets.token_hex(32), "peer")["id"] != pending


def test_connect_worker_listener_recovers_after_memory_pressure(pilot, monkeypatch):
    with WorkerServer(0) as listener:
        listener.pilot = pilot

        def low_memory(*_):
            raise ResourcePause("Resource floor reached")

        monkeypatch.setattr("indian_ai_lab.connect.service.check_memory", low_memory)
        listener.service_actions()
        assert "waiting for available memory" in pilot.snapshot()["health"]
        monkeypatch.setattr("indian_ai_lab.connect.service.check_memory", lambda *_: None)
        listener.service_actions()
        assert pilot.snapshot()["health"] == "Ready"


def test_dynamic_round_roster_and_persistent_accounting(tmp_path, monkeypatch):
    monkeypatch.setattr("indian_ai_lab.connect.service.check_memory", lambda *_: None)
    root = tmp_path / "dynamic"
    pilot = Pilot(root, 18766, rounds=3, dynamic=True)
    sessions = {}
    for node in ("worker_a", "worker_b"):
        invitation, _, token, _ = enroll(pilot, node=node)
        pilot.change(invitation, True)
        sessions[node] = (invitation, token, secrets.token_hex(32))

    def send(node, operation, payload):
        _, token, nonce = sessions[node]
        return pilot.worker(operation, token, "local", {"nonce": nonce, "payload": payload})

    def claim(node):
        pilot.active[node].next_claim = 0
        return send(node, "claim", {})["job"]

    def update(node, job):
        assignment = {field: job[field] for field in JOB_FIELDS}
        checkpoint = send(node, "model", assignment)["checkpoint"].encode()
        state = verify_generation(checkpoint, pilot.config, job["version"], job["checkpoint_sha256"], job["checkpoint_bytes"])
        gradient, loss = compute(pilot.config, state["state"]["parameters"], job["start"], job["count"])
        receipt = {**assignment, "count": job["count"], "gradient_sum": gradient, "loss_sum": loss,
                   "names": list(pilot.config.names), "start_ns": 1, "end_ns": 2}
        assert not send(node, "submit", receipt)["duplicate"]
        assert send(node, "submit", receipt)["duplicate"]

    start = {"mode": "browser", "consent": True, "seconds": 60, "duty": 50, "workload": "linear_fp64"}
    with pytest.raises(ValueError, match="backend"):
        send("worker_a", "start", {**start, "workload": "decoder"})
    send("worker_a", "start", start)
    pilot.authority.pause(pilot.keys["admin"], True)
    assert claim("worker_a") is None
    assert pilot.round_sequence == 0
    pilot.authority.pause(pilot.keys["admin"], False)
    first = claim("worker_a")
    send("worker_b", "start", start)
    assert claim("worker_b") is None
    update("worker_a", first)
    update("worker_a", claim("worker_a"))
    pilot.tick()
    replacement = claim("worker_b")
    assert replacement["round"] == 2
    send("worker_b", "stop", {})
    update("worker_a", claim("worker_a"))
    reissued = claim("worker_a")
    assert reissued["attempt"] == replacement["attempt"] + 1
    update("worker_a", reissued)
    pilot.tick()
    send("worker_b", "start", start)
    for node in sessions:
        update(node, claim(node))
    pilot.tick()
    expected, _ = reference(pilot.config)
    ledger = pilot.authority.status(pilot.keys["admin"], full=True)
    assert ledger["state"] == expected
    a, token, _ = sessions["worker_a"]
    pilot.invites.rename(a, "Renamed device")
    pilot.close()
    reopened = Pilot(root, 18766, rounds=3, dynamic=True)
    try:
        assert reopened.invites.device(token, "local")["label"] == "Renamed device"
        result = next(row for row in reopened.snapshot()["devices"] if row["device_id"] == a)
        assert result["contribution"]["committed"] == result["duplicates"] == 5
        assert result["contribution"]["samples"] == sum(result["contribution"]["daily"].values())
        with reopened.authority.session(write=True) as conn:
            conn.execute("UPDATE connect_invitations SET enrolled_until=0 WHERE id=?", (a,))
        with pytest.raises(PermissionError):
            reopened.invites.device(token, "local")
        reopened.invites.renew(a)
        assert reopened.invites.device(token, "local")["device_id"] == a
    finally:
        reopened.close()


def test_native_package_checks_manifest(tmp_path):
    launcher = tmp_path / "RUDRA-Connect.exe"
    payload = b"MZtest"
    launcher.write_bytes(payload)
    launcher.with_suffix(".manifest.json").write_text(json.dumps(
        {"bytes": len(payload), "sha256": sha256(payload), "protocol": 1},
    ), encoding="utf-8")
    assert NativePackage.load(launcher).digest == sha256(payload)
    launcher.write_bytes(b"MZedit")
    with pytest.raises(ValueError, match="manifest"):
        NativePackage.load(launcher)


def test_browser_cpu_matches_python():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node is required to exercise the browser module in this unit test")
    uri = (Path(__file__).resolve().parents[2] / "src/indian_ai_lab/connect/assets/compute.js").as_uri()
    source = f"""
import {{linearGradient}} from {json.dumps(uri)};
const config = new Float64Array([0.1, -0.08]);
for (const invalid of [{{p: config, n: -1}}, {{p: new Float64Array([Infinity, 1]), n: 10}}]) {{
  let rejected = false;
  try {{ linearGradient(invalid.p, 101, 0, invalid.n); }} catch {{ rejected = true; }}
  if (!rejected) process.exit(2);
}}
console.log(JSON.stringify([[0, 8192], [8192, 8192], [34816, 6144], [40960, 1025]].map(
  ([start, count]) => linearGradient(config, 101, start, count))));
"""
    actual = json.loads(subprocess.check_output([node, "--input-type=module", "-e", source], timeout=10))
    config = RunConfig("rudra_connect", "test", "linear_fp64", 3)
    for output, (start, count) in zip(actual, [(0, 8192), (8192, 8192), (34816, 6144), (40960, 1025)], strict=True):
        gradient, loss = compute(config, [0.1, -0.08], start, count)
        assert output["gradient_sum"] == pytest.approx(gradient, abs=1e-12)
        assert output["loss_sum"] == pytest.approx(loss, abs=1e-12)
