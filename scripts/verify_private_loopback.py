"""Exercise verified TLS, enrollment and the lightweight workload on one machine."""

from __future__ import annotations

import argparse
import ipaddress
import json
import ssl
import subprocess
import threading
import time
from pathlib import Path
from unittest.mock import patch

from indian_ai_lab.distributed.authority import HOSTS, WORKERS, Authority
from indian_ai_lab.distributed.private_network import PrivateListener, PrivatePeer
from indian_ai_lab.distributed.process import DECODER_FLOOR, LoopbackServer, request, work
from indian_ai_lab.distributed.training import RunConfig, reference
from indian_ai_lab.utils.validation import atomic_write_json


def verify(output: Path, openssl: Path) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    certificate, private_key = output / "test.pem", output / "test.key"
    subprocess.run(
        [str(openssl), "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1",
         "-subj", "/CN=RUDRA Loopback QA", "-addext", "subjectAltName=IP:127.0.0.1",
         "-keyout", str(private_key), "-out", str(certificate)],
        stderr=subprocess.DEVNULL, check=True, timeout=15,
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.load_cert_chain(certificate, private_key)
    client = ssl.create_default_context(cafile=str(certificate))
    client.minimum_version = ssl.TLSVersion.TLSv1_3
    config = RunConfig("tls_loopback", "qa", "linear_fp64", 5)
    cluster = output / "cluster"
    authority, keys = Authority.create(cluster, config)
    listener = PrivateListener("127.0.0.1", 0, frozenset({"127.0.0.1"}), context)
    start = time.perf_counter()
    issues = []
    with LoopbackServer(authority, listener) as server:
        port = server.server_address[1]
        server.fence = authority.activate(HOSTS[0], keys[HOSTS[0]], port)
        finished = threading.Event()

        def coordinate() -> None:
            while not finished.is_set():
                try:
                    server.handle_request()
                    authority.advance(server.fence, halt_at=config.rounds)
                except Exception as exc:
                    issues.append(exc)
                    return

        leader = threading.Thread(target=coordinate, daemon=True)
        leader.start()
        peer = PrivatePeer("127.0.0.1", port, client)
        try:
            with peer.connect() as connection:
                protocol = connection.version()
            wrong_ca = ssl.create_default_context()
            try:
                with PrivatePeer("127.0.0.1", port, wrong_ca).connect():
                    raise AssertionError("TLS accepted a certificate from an untrusted CA")
            except ssl.SSLCertVerificationError:
                pass
            credentials = {}
            for node in WORKERS:
                # The production listener only accepts overlay addresses. Enable the test
                # address for invitation provisioning in this disposable loopback fixture.
                with patch("indian_ai_lab.distributed.private_network.OVERLAY", ipaddress.ip_network("127.0.0.1/32")):
                    invitation = authority.invite(keys["admin"], node, peer.address, 120)
                credentials[node] = request(port, node, invitation, "enroll", {}, peer=peer)["credential"]
                try:
                    request(port, node, invitation, "enroll", {}, peer=peer)
                except PermissionError:
                    pass
                else:
                    raise AssertionError("An invitation was accepted twice")

            def run_worker(node: str, one_job: bool) -> None:
                try:
                    work(cluster, node, credentials[node], config.task, one_job=one_job, delay=0.,
                         replay=True, peer=peer, floor=DECODER_FLOOR)
                except Exception as exc:
                    issues.append(exc)

            one = threading.Thread(target=run_worker, args=(WORKERS[0], True), daemon=True)
            one.start()
            one.join(timeout=15)
            if one.is_alive() or issues:
                raise RuntimeError("Initial worker session failed")
            workers = [threading.Thread(target=run_worker, args=(node, False), daemon=True) for node in WORKERS]
            for thread in workers:
                thread.start()
            for thread in workers:
                thread.join(timeout=20)
            if any(thread.is_alive() for thread in workers) or issues:
                raise RuntimeError("TLS worker route did not finish")
            state = authority.status(keys["admin"], full=True)
            expected, _ = reference(config)
            if state["state"] != expected or state["round"] != config.rounds:
                raise AssertionError("TLS training differs from the lightweight reference")
            authority.revoke(keys["admin"], WORKERS[0])
            try:
                request(port, WORKERS[0], credentials[WORKERS[0]], "status", {}, peer=peer)
            except PermissionError:
                pass
            else:
                raise AssertionError("Revoked credentials remained active")
        finally:
            finished.set()
            leader.join(timeout=5)
    return {"transport": protocol, "network": "loopback", "physical_pcs": 1,
            "rounds": state["round"], "accepted_updates": sum(len(row["updates"]) for row in state["rounds"]),
            "samples": state["state"]["cursor"], "bitwise_reference_state_equal": True,
            "application_bytes": sum(state["traffic"].values()), "seconds": time.perf_counter() - start,
            "wrong_ca_rejected": True, "one_time_replay_rejected": True, "revoked_credential_rejected": True,
            "reconnected_worker": WORKERS[0]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--openssl", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = verify(args.output, args.openssl)
    atomic_write_json(args.output / "tls-loopback.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
