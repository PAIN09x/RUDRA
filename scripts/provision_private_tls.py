"""Provision one expiring coordinator certificate for two approved overlay peers."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import re
import secrets
import socket
import subprocess
import tempfile
from pathlib import Path

import psutil

from indian_ai_lab.distributed.private_network import (
    PrivateListener,
    PrivatePeer,
    overlay_address,
    port_number,
)
from indian_ai_lab.utils.validation import atomic_write_json, get_project_root


def protect(directory: Path) -> None:
    if os.name != "nt":
        directory.chmod(0o700)
        return
    system = Path(os.environ["SystemRoot"]) / "System32"
    identity = subprocess.check_output([system / "whoami.exe", "/user", "/fo", "csv", "/nh"],
                                       text=True, timeout=10)
    sid = next(csv.reader(identity.splitlines()))[1]
    if not re.fullmatch(r"S-1-[0-9-]+", sid):
        raise RuntimeError("Could not identify the current Windows account")
    subprocess.run([system / "icacls.exe", directory, "/inheritance:r", "/grant:r",
                    f"*{sid}:(OI)(CI)F", "*S-1-5-18:(OI)(CI)F"],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)


def issue(openssl: Path, directory: Path, address: str) -> tuple[Path, Path, Path]:
    certificate, server_key, ca = (directory / name for name in ("server.pem", "server.key", "ca.pem"))

    def run(*args):
        subprocess.run([openssl, *args], cwd=directory, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, check=True, timeout=30)

    with tempfile.TemporaryDirectory(dir=directory, prefix=".issuer-") as temporary:
        stage = Path(temporary)
        ca_key, request, extensions = (stage / name for name in ("issuer.key", "server.csr", "server.cnf"))
        run("req", "-x509", "-newkey", "rsa:3072", "-nodes", "-sha256", "-days", "30", "-subj",
            "/CN=RUDRA Private Pilot CA", "-addext", "basicConstraints=critical,CA:TRUE,pathlen:0",
            "-addext", "keyUsage=critical,keyCertSign,cRLSign", "-keyout", ca_key, "-out", ca)
        run("req", "-new", "-newkey", "rsa:3072", "-nodes", "-sha256", "-subj", "/CN=RUDRA Private Coordinator",
            "-keyout", server_key, "-out", request)
        extensions.write_text("basicConstraints=critical,CA:FALSE\nkeyUsage=critical,digitalSignature\n"
                              f"extendedKeyUsage=serverAuth\nsubjectAltName=IP:{address}\n", encoding="ascii")
        run("x509", "-req", "-in", request, "-CA", ca, "-CAkey", ca_key, "-set_serial", "0x" + secrets.token_hex(16),
            "-days", "14", "-sha256", "-extfile", extensions, "-out", certificate)
        run("verify", "-purpose", "sslserver", "-verify_ip", address, "-CAfile", ca, certificate)
    return certificate, server_key, ca


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--founder-overlay", required=True)
    parser.add_argument("--friend-overlay", required=True)
    parser.add_argument("--port", default=18765, type=int)
    parser.add_argument("--openssl", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    founder, friend = map(overlay_address, (args.founder_overlay, args.friend_overlay))
    port = port_number(args.port)
    addresses = {entry.address for entries in psutil.net_if_addrs().values()
                 for entry in entries if entry.family == socket.AF_INET}
    if founder not in addresses or friend in addresses:
        parser.error("Use an overlay address assigned to this laptop and a distinct remote friend address")
    root = args.output.resolve()
    if not root.is_relative_to(get_project_root() / "runs") or not args.openssl.is_file():
        parser.error("Choose a new output directory under runs and an installed OpenSSL executable")
    root.mkdir(mode=0o700, exist_ok=False)
    private, worker = root / "coordinator", root / "worker"
    private.mkdir(mode=0o700)
    protect(private)
    certificate, server_key, ca = issue(args.openssl.resolve(), private, founder)
    worker.mkdir()
    public_ca = worker / "ca.pem"
    public_ca.write_bytes(ca.read_bytes())
    coordinator_config, worker_config = private / "coordinator.json", worker / "peer.json"
    atomic_write_json(coordinator_config, {"bind": founder, "port": port, "peers": [founder, friend],
                                          "certificate": str(certificate), "private_key": str(server_key)})
    atomic_write_json(worker_config, {"address": founder, "port": port, "ca_certificate": "ca.pem"})
    PrivateListener.load(coordinator_config)
    PrivatePeer.load(worker_config)
    print(f"Coordinator config: {coordinator_config}\nWorker files: {worker}\n"
          f"Public CA file SHA-256: {hashlib.sha256(public_ca.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
