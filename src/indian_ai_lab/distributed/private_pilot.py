"""Run the authorized lightweight workload between approved private peers."""

from __future__ import annotations

import argparse
import getpass
import json
import platform
import shutil
import ssl
import struct
import subprocess
import sys
import time
from pathlib import Path

import psutil

from indian_ai_lab.data_factory.config import is_hash
from indian_ai_lab.distributed.authority import WORKERS, Authority
from indian_ai_lab.distributed.private_network import PrivateListener, PrivatePeer
from indian_ai_lab.distributed.process import MIB, request, serve, work
from indian_ai_lab.distributed.training import RunConfig
from indian_ai_lab.utils.validation import load_json_config

VERSION = "1.1"


def _serve(args: argparse.Namespace) -> None:
    root = args.root.resolve()
    listener = PrivateListener.load(args.config)
    if not root.exists():
        authority, credentials = Authority.create(root, RunConfig("private_pilot", root.name, "linear_fp64", args.rounds))
    else:
        authority, credentials = Authority(root), load_json_config(root / "local_credentials.json")
    if authority.config().task != "linear_fp64":
        raise ValueError("This launcher supports the lightweight physical pilot")
    current = authority.status(credentials["admin"])
    try:
        print(f"Private RUDRA v{VERSION} on the approved overlay. Waiting for enrolled workers.", flush=True)
        host = current["coordinator"]
        serve(root, host, credentials[host], args.rounds, "", private=listener)
    except KeyboardInterrupt:
        authority.stop(credentials["admin"])


def _preflight(args: argparse.Namespace) -> PrivatePeer:
    if not 256 <= args.free_ram_mib <= 32768:
        raise ValueError("Available RAM limit must be at least 256 MiB")
    if struct.calcsize("P") != 8 or sys.version_info < (3, 12) or not ssl.HAS_TLSv1_3:
        raise ValueError("Use a 64-bit Python 3.12 or later build with TLS 1.3 support")
    ram = psutil.virtual_memory()
    if ram.available < args.free_ram_mib * MIB:
        raise RuntimeError("Available RAM is below the requested worker floor")
    peer = PrivatePeer.load(args.config)
    started = time.perf_counter()
    with peer.connect() as connection:
        tls = connection.version()
    handshake_ms = (time.perf_counter() - started) * 1000
    gpu = "unavailable"
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            result = subprocess.run([smi, "--query-gpu=compute_cap,memory.total", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, timeout=3, check=True)
            capability, memory = result.stdout.splitlines()[0].split(",", 1)
            gpu = {"compute_capability": float(capability), "vram_mib": int(memory)}
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            pass
    print(json.dumps({"runtime": VERSION, "protocol": 1, "python": platform.python_version(),
                      "architecture": platform.machine(), "logical_cpus": psutil.cpu_count(),
                      "ram_total_mib": ram.total // MIB, "ram_available_mib": ram.available // MIB,
                      "worker_device": "cpu", "cpu_compute_threads": 1, "gpu_capability": gpu,
                      "tls": tls, "verified_handshake_ms": round(handshake_ms, 2)}), flush=True)
    return peer


def _worker(args: argparse.Namespace) -> None:
    if not args.opt_in and not args.preflight:
        raise ValueError("Pass --opt-in to participate. Press Ctrl+C to disconnect at any time.")
    peer = _preflight(args)
    if args.preflight:
        return
    credential = getpass.getpass("Existing worker key or one-time invitation: ").strip()
    if not is_hash(credential):
        raise PermissionError("Invalid enrollment credential")
    if args.enroll:
        enrolled = request(peer.port, args.node, credential, "enroll", {}, peer=peer)
        credential = enrolled["credential"]
        print("Enrollment succeeded. Store the following worker key privately for reconnecting.", flush=True)
        print(credential, flush=True)
    try:
        work(Path("."), args.node, credential, "linear_fp64", one_job=False, delay=0., replay=False,
             peer=peer, floor=args.free_ram_mib * MIB)
    except KeyboardInterrupt:
        print("Worker disconnected.", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    coordinator = commands.add_parser("serve")
    coordinator.add_argument("--root", type=Path, required=True)
    coordinator.add_argument("--config", type=Path, required=True)
    coordinator.add_argument("--rounds", type=int, default=5)
    coordinator.set_defaults(run=_serve)
    worker = commands.add_parser("worker")
    worker.add_argument("--config", type=Path, required=True)
    worker.add_argument("--node", choices=WORKERS, required=True)
    worker.add_argument("--opt-in", action="store_true")
    worker.add_argument("--enroll", action="store_true")
    worker.add_argument("--preflight", action="store_true", help="Verify TLS and resources without enrolling or computing")
    worker.add_argument("--free-ram-mib", type=int, default=256)
    worker.set_defaults(run=_worker)
    for command in ("invite", "revoke", "status", "stop"):
        admin = commands.add_parser(command)
        admin.add_argument("--root", type=Path, required=True)
        if command in ("invite", "revoke"):
            admin.add_argument("--node", choices=WORKERS, required=True)
        if command == "invite":
            admin.add_argument("--peer", required=True)
            admin.add_argument("--seconds", type=int, default=600)
    args = parser.parse_args()
    try:
        if hasattr(args, "run"):
            args.run(args)
            return
        authority = Authority(args.root)
        admin_key = load_json_config(args.root / "local_credentials.json")["admin"]
        if args.command == "invite":
            print(authority.invite(admin_key, args.node, args.peer, args.seconds))
        elif args.command == "revoke":
            authority.revoke(admin_key, args.node)
        elif args.command == "stop":
            authority.stop(admin_key)
        else:
            state = authority.status(admin_key, full=True)
            print(json.dumps(state, indent=2))
    except ssl.SSLCertVerificationError:
        parser.exit(2, "TLS rejected the coordinator certificate or address.\n")
    except (ValueError, OSError, RuntimeError, KeyError) as exc:
        parser.exit(2, f"Private pilot stopped: {type(exc).__name__}.\n")


if __name__ == "__main__":
    main()
