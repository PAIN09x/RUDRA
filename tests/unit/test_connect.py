"""Connect protocol, approval, isolation and persistent ledger gates."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import ssl
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest

from indian_ai_lab.connect.native import HTTPSWorker, Rejected
from indian_ai_lab.connect.network import TailscaleIngress
from indian_ai_lab.connect.protocol import JOB_FIELDS, Policy
from indian_ai_lab.connect.service import NativePackage, Pilot, WorkerServer
from indian_ai_lab.data_factory.config import sha256
from indian_ai_lab.distributed.artifacts import verify_generation
from indian_ai_lab.distributed.authority import Conflict
from indian_ai_lab.distributed.training import RunConfig, compute, reference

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


def test_native_tls_identity_reuses_public_ca_fixture(pilot, tmp_path):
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
