"""Exercise transfer limits, private enrollment and loopback web controls."""

from __future__ import annotations

import hashlib
import io
import json
import socket
import threading
from http.client import HTTPConnection

import pytest

from indian_ai_lab.distributed.authority import HOSTS, WORKERS, Authority, Conflict
from indian_ai_lab.distributed.binary_transport import (
    HEADER,
    Artifact,
    Limits,
    TransferBudget,
    receive,
    send,
)
from indian_ai_lab.distributed.private_network import overlay_address
from indian_ai_lab.distributed.training import RunConfig, compute
from indian_ai_lab.utils.validation import atomic_write_json
from indian_ai_lab.web.server import Server
from indian_ai_lab.web.state import ChatStore, Workspace


def test_binary_payload_round_trip_releases_staging_and_credit(tmp_path):
    payload = b"tensor data" * 37
    receipt = Artifact(len(payload), hashlib.sha256(payload).hexdigest())
    limits = Limits(chunk_bytes=17, artifact_bytes=1024, in_flight_bytes=1024)
    budget = TransferBudget(limits)
    sender, reader = socket.socketpair()
    with sender, reader:
        worker = threading.Thread(target=send, args=(sender, io.BytesIO(payload), receipt, limits))
        worker.start()
        with receive(reader, tmp_path, receipt, budget, lambda path: None) as path:
            assert path.read_bytes() == payload
            with pytest.raises(ValueError, match="budget"), budget.reserve(Artifact(1024, receipt.sha256)):
                pytest.fail("Concurrent reservation exceeded the configured inflight budget")
        worker.join(timeout=3)
        assert not worker.is_alive()
    assert not list(tmp_path.iterdir())
    with budget.reserve(Artifact(1024, receipt.sha256)):
        pass


@pytest.mark.parametrize(("frame", "error"), [
    (HEADER.pack(0, 0), "Truncated"),
    (HEADER.pack(1, 1) + b"a", "Out-of-order"),
    (HEADER.pack(0, 4) + b"aaaa", "oversized"),
    (HEADER.pack(0, 2) + b"aa" + HEADER.pack(0, 1) + b"a", "overlapping"),
    (HEADER.pack(0, 3) + b"bad" + HEADER.pack(3, 0), "checksum"),
])
def test_invalid_chunks_never_publish(tmp_path, frame, error):
    receipt = Artifact(3, hashlib.sha256(b"abc").hexdigest())
    budget = TransferBudget(Limits(chunk_bytes=3, artifact_bytes=8, in_flight_bytes=8))
    sender, reader = socket.socketpair()
    with sender, reader:
        sender.sendall(frame)
        with pytest.raises(ValueError, match=error), receive(reader, tmp_path, receipt, budget, lambda _: None):
            pytest.fail("An invalid chunk reached artifact publication")
    assert not list(tmp_path.iterdir())


def test_private_enrollment_one_time_peer_and_role(tmp_path):
    authority, keys = Authority.create(tmp_path / "private", RunConfig("pilot", "run", "linear_fp64", 2))
    fence = authority.activate(HOSTS[0], keys[HOSTS[0]], 12345)
    node = WORKERS[0]
    peer = "100.64.0.1"
    invite = authority.invite(keys["admin"], node, peer, 90)
    with pytest.raises(PermissionError):
        authority.enroll(fence, node, invite, "100.64.0.2")
    worker = authority.enroll(fence, node, invite, peer)
    with pytest.raises(PermissionError):
        authority.enroll(fence, node, invite, peer)
    fields = {"pid": 1, "device": "cpu", "task": "linear_fp64", "schema_version": 1}
    with pytest.raises(PermissionError):
        authority.contact(fence, node, keys["admin"], "register", fields, peer=peer)
    with pytest.raises(PermissionError):
        authority.contact(fence, node, worker, "register", fields, peer="100.64.0.2")
    assert authority.contact(fence, node, worker, "register", fields, peer=peer)["epoch"] == 1
    authority.revoke(keys["admin"], node)
    with pytest.raises(PermissionError):
        authority.contact(fence, node, worker, "claim", {}, peer=peer)
    with pytest.raises(ValueError):
        overlay_address("8.8.8.8")


def test_conversation_search_persistence_and_delete(tmp_path):
    filename = tmp_path / "chats.sqlite3"
    chats = ChatStore(filename)
    chat = chats.create()
    chats.rename(chat, "A title with 60%_")
    chats.append(chat, "Prompt", "model", {"completion": "<script>local</script>", "token_ids": [7],
                                         "cancelled": True, "stopped_at_eos": False}, False)
    reopened = ChatStore(filename)
    assert reopened.list("%_")[0]["id"] == chat
    assert reopened.list("local")[0]["id"] == chat
    assert reopened.detail(chat)["messages"][-1]["meta"]["token_ids"] == [7]
    reopened.delete(chat)
    assert reopened.list() == []


def test_loopback_web_auth_origin_request_bounds_and_static_scope(tmp_path):
    workspace = Workspace(tmp_path)
    config = RunConfig("studio_qa", "web_cluster", "linear_fp64", 2)
    authority, keys = Authority.create(tmp_path / "runs" / "web_cluster", config)
    fence = authority.activate(HOSTS[0], keys[HOSTS[0]], 12345)
    for worker in WORKERS:
        auth = keys[worker]
        authority.contact(fence, worker, auth, "register", {
            "pid": 1, "device": "cpu", "task": config.task, "schema_version": 1,
        })
        job = authority.contact(fence, worker, auth, "claim", {})["job"]
        gradient, loss = compute(config, config.initial_state()["parameters"], job["start"], job["count"])
        authority.contact(fence, worker, auth, "submit", {
            **{field: job[field] for field in ("round", "epoch", "version", "slot", "attempt", "count")},
            "names": list(config.names), "gradient_sum": gradient, "loss_sum": loss, "start_ns": 1, "end_ns": 2,
        })
    assert authority.advance(fence, halt_at=1)
    atomic_write_json(workspace.directory / "cluster.json", {"mode": "local", "run": "web_cluster"})
    with Server(workspace, 0, bootstrap=True) as server:
        # Exercise the same approval method as the console without needing a TTY in CI.
        server.service_actions = workspace.expire_model
        thread = threading.Thread(target=server.serve_forever)
        thread.start()

        def request(method, path, body=None, headers=None):
            conn = HTTPConnection("127.0.0.1", server.server_port, timeout=5)
            try:
                conn.request(method, path, body=body, headers=headers or {})
                response = conn.getresponse()
                return response.status, dict(response.getheaders()), response.read()
            finally:
                conn.close()

        try:
            assert request("GET", "/api/chats")[0] == 403
            assert request("GET", "/", headers={"Host": "arjun.other.test"})[0] == 403
            assert request("GET", "/")[1]["Content-Security-Policy"].startswith("default-src 'none'")
            assert request("GET", "/api/../../runs/arjun_web/conversations.sqlite3")[0] == 403
            headers = {"Content-Type": "application/json"}
            assert request("POST", "/api/login", json.dumps({"secret": server.login_secret}), headers)[0] == 403
            headers["Origin"] = server.url
            code, cookies, raw = request("POST", "/api/bootstrap/start", b"{}", headers)
            assert code == 200 and "HttpOnly" in cookies["Set-Cookie"]
            bootstrap_cookie = cookies["Set-Cookie"].split(";", 1)[0]
            assert request("POST", "/api/bootstrap/redeem", b"{}", headers)[0] == 403
            bootstrap_headers = {**headers, "Cookie": bootstrap_cookie}
            assert request("POST", "/api/bootstrap/redeem", b"{}", bootstrap_headers)[0] == 202
            assert not server.approve_bootstrap("1234567")
            assert server.approve_bootstrap(json.loads(raw)["code"])
            assert request("POST", "/api/bootstrap/redeem", b"{}", {**bootstrap_headers, "Origin": "https://other.test"})[0] == 403
            code, cookies, raw = request("POST", "/api/bootstrap/redeem", b"{}", bootstrap_headers)
            # Read the session cookie from the issued server session. The response also clears the bootstrap cookie.
            session = next(iter(server.sessions))
            assert code == 200 and "Max-Age=0" in cookies["Set-Cookie"]
            assert request("POST", "/api/bootstrap/redeem", b"{}", bootstrap_headers)[0] == 403
            signed_in = {**headers, "Cookie": f"arjun_session={session}", "X-CSRF-Token": json.loads(raw)["csrf"]}
            assert request("GET", "/api/session", headers=signed_in)[0] == 200
            assert request("POST", "/api/logout", b"{}", {**signed_in, "X-CSRF-Token": "wrong"})[0] == 403
            assert request("POST", "/api/logout", b"{}", signed_in)[0] == 200
            assert request("GET", "/api/session", headers=signed_in)[0] == 403
            assert request("POST", "/api/login", b" " * 25_000, headers)[0] == 400
            code, cookies, raw = request("POST", "/api/login", json.dumps({"secret": server.login_secret}), headers)
            assert code == 200 and "HttpOnly" in cookies["Set-Cookie"] and "SameSite=Strict" in cookies["Set-Cookie"]
            headers["Cookie"] = cookies["Set-Cookie"].split(";", 1)[0]
            assert request("POST", "/api/chat", b"{}", headers)[0] == 403
            headers["X-CSRF-Token"] = json.loads(raw)["csrf"]
            assert request("POST", "/api/chat", b"{}", headers)[0] == 200
            assert request("GET", "/runs/arjun_web/conversations.sqlite3", headers=headers)[0] == 404
            assert request("POST", "/api/cluster/pause", b"{}", headers)[0] == 200
            transfer = {"confirm": True, "round": 1, "epoch": 2, "target": HOSTS[1]}
            assert request("POST", "/api/cluster/transfer", json.dumps(transfer), headers)[0] == 400
            transfer["epoch"] = 1
            assert request("POST", "/api/cluster/transfer", json.dumps(transfer), headers)[0] == 200
            new_fence = authority.activate(HOSTS[1], keys[HOSTS[1]], 12346)
            assert new_fence.epoch == 2
            snapshot = json.loads(request("GET", "/api/cluster", headers=headers)[2])["cluster"]
            assert snapshot["coordinator"] == HOSTS[1] and snapshot["round"] == 1
            assert {item["role"] for item in snapshot["members"]} == {"admin", "host", "worker"}
            assert [item["committed"] for item in snapshot["worker_work"]] == [1, 1]
            with pytest.raises(Conflict):
                authority.advance(fence, halt_at=2)
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_context_budget_uses_complete_recent_turns_and_excludes_regenerated_turn():
    from indian_ai_lab.web.state import prompt_context

    class Tokenizer:
        def encode(self, text, *, bos=False):
            return ([256] if bos else []) + list(text.encode("utf-8"))

    messages = [{"role": "user", "text": "A" * 128}, {"role": "model", "text": "old"},
                {"role": "user", "text": "B"}, {"role": "model", "text": "last"}]
    prefix, info = prompt_context(Tokenizer(), 32, "abc", 5, messages, "history")
    assert bytes(prefix) == b"User\nB\nModel\nlast\n\n"
    assert info == {"mode": "history", "limit": 32, "prompt_tokens": 4, "history_tokens": 19,
                    "truncated_turns": 1, "output_budget": 9}
    assert prompt_context(Tokenizer(), 32, "B", 5, messages, "history", True)[0] == []
    assert prompt_context(Tokenizer(), 32, "abc", 5, messages, "base")[1]["output_budget"] == 28
