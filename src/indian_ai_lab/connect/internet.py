"""Own a temporary Cloudflare route for the browser-only FP64 participant gateway."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import queue
import re
import secrets
import socket
import ssl
import subprocess
import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

from indian_ai_lab.connect.gateway import INFO, PULL, RESULT, Gateway, GatewayLink
from indian_ai_lab.connect.protocol import VERSION, WORKLOAD
from indian_ai_lab.connect.service import WorkerServer
from indian_ai_lab.data_factory.config import canonical
from indian_ai_lab.utils.validation import get_project_root

CLOUDFLARED_VERSION = "2026.12.0"
CLOUDFLARED_SHA256 = "d0e5ea55d46d0d28e5b55029f5a960b08751594634eb75e43652aeeb0082bcba"
CLOUDFLARED_NAME = "cloudflared-windows-amd64.exe"
TUNNEL_URL = re.compile(rb"\|\s+(https://[a-z0-9-]{1,63}\.trycloudflare\.com)\s+\|")
STARTUP_SECONDS = 45
PUBLIC_READY_SECONDS = 90
PILOT_SECONDS = 20 * 60
EXECUTABLE_LIMIT = 100 * 1024 * 1024


def _verify_executable(path: Path) -> None:
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CLOUDFLARED_SHA256:
            raise ValueError("Cloudflare executable does not match the official release SHA-256.")


def executable(root: Path, *, install: bool = False) -> Path:
    path = root / "runs" / f"cloudflared-{CLOUDFLARED_VERSION}" / CLOUDFLARED_NAME
    if not path.is_file():
        if not install:
            raise ValueError("Cloudflare executable is missing. Run the approved application-local installer.")
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://github.com/cloudflare/cloudflared/releases/download/{CLOUDFLARED_VERSION}/{CLOUDFLARED_NAME}"
        with tempfile.TemporaryDirectory(prefix="download-", dir=path.parent) as directory:
            item = Path(directory) / CLOUDFLARED_NAME
            received = 0
            with urlopen(url, timeout=20) as response, item.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    received += len(chunk)
                    if received > EXECUTABLE_LIMIT:
                        raise ValueError("Cloudflare executable exceeded its download limit.")
                    stream.write(chunk)
            _verify_executable(item)
            item.rename(path)
    _verify_executable(path)
    return path.resolve()


def check_participant(origin: str) -> None:
    """Check both the public static page and the live coordinator response using normal TLS validation."""
    url = urlsplit(origin)
    for path in ("/", INFO):
        with_https = http.client.HTTPSConnection(url.hostname, url.port, timeout=3)
        try:
            with_https.request("GET", path)
            response = with_https.getresponse()
            body = response.read(16_385)
            if response.status != 200:
                raise ValueError(f"Public participant endpoint returned HTTP {response.status}.")
            if len(body) > 16_384:
                raise ValueError("Public participant response exceeded its readiness limit.")
            if path == "/":
                if b"RUDRA Connect" not in body:
                    raise ValueError("Public origin did not serve the RUDRA participant page.")
            else:
                info = json.loads(body)
                if not isinstance(info, dict) or info.get("protocol") != VERSION or info.get("workload") != WORKLOAD:
                    raise ValueError("Public origin did not reach the FP64 coordinator.")
        finally:
            with_https.close()


class LocalPilotLink(GatewayLink):
    """Reuse coordinator forwarding while keeping the relay off the public listener."""

    def __init__(self, gateway: Gateway) -> None:
        super().__init__(gateway.origin, gateway.key, gateway.run_id)
        self.gateway = gateway

    def _request(self, method: str, path: str, body: bytes | None = None, **headers: str) -> tuple[int, bytes]:
        if method == "GET" and path == PULL:
            return 200, canonical(self.gateway.pull())
        if method == "POST" and path == RESULT and body is not None:
            identifier = headers["X-Rudra-Exchange"]
            with self.gateway.pending_lock:
                request = self.gateway.pending[identifier]
            self.gateway.complete(identifier, request, int(headers["X-Rudra-Status"]), body)
            return 200, b"{}"
        raise ValueError("Unknown local relay operation.")


class InternetPilot:
    """Start and stop the foreground Studio session's temporary participant route."""

    def __init__(self, root: Path, worker: WorkerServer) -> None:
        self.root = root
        self.worker = worker
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread: threading.Thread | None = None
        self.origin: str | None = None
        self.state = "idle"
        self.message = "Start the temporary HTTPS route for browser participants."
        self.tunnel_rss_mib: float | None = None
        self.edge_connected = threading.Event()

    def status(self) -> dict:
        with self.lock:
            return {"state": self.state, "message": self.message, "origin": self.origin,
                    "tunnel_rss_mib": self.tunnel_rss_mib, "edge_registered": self.edge_connected.is_set()}

    def start(self) -> None:
        with self.lock:
            if self.thread and self.thread.is_alive():
                return
            path = executable(self.root)
            self.stop.clear()
            self.edge_connected.clear()
            self.state = "starting"
            self.message = "Waiting for Cloudflare and the public participant page."
            self.thread = threading.Thread(target=self._run, args=(path,), daemon=True)
            self.thread.start()

    def shutdown(self, *, wait: bool = True) -> None:
        with self.lock:
            thread = self.thread
            if thread and thread.is_alive():
                self.state = "stopping"
                self.origin = None
                self.message = "Closing the temporary route and retiring its invitations."
                self.stop.set()
        if wait and thread:
            thread.join()

    def _discover(self, process: subprocess.Popen, messages: queue.Queue[bytes]) -> str | None:
        deadline = time.monotonic() + STARTUP_SECONDS
        diagnostic = "Cloudflare did not issue a Quick Tunnel hostname within the startup deadline."
        while not self.stop.is_set() and time.monotonic() < deadline:
            try:
                line = messages.get(timeout=0.25)
            except queue.Empty:
                if process.poll() is not None:
                    raise RuntimeError(f"cloudflared exited with code {process.returncode}. {diagnostic}") from None
                continue
            issued = TUNNEL_URL.search(line)
            if issued:
                return issued.group(1).decode("ascii")
            if b"api.trycloudflare.com" in line and b"failed" in line.lower():
                diagnostic = "cloudflared could not reach the Cloudflare Quick Tunnel API."
        if not self.stop.is_set():
            raise RuntimeError(diagnostic)
        return None

    @staticmethod
    def _stop_process(process: subprocess.Popen) -> None:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    def _retire(self, gateway: Gateway, link: LocalPilotLink) -> None:
        gateway.origin = ""
        link.enabled = False
        with self.worker.pilot.lock:
            self.worker.gate = None
            self.worker.pilot.disconnect_audience("peer")
            self.worker.pilot.invites.retire_remote()

    def _run(self, path: Path) -> None:
        failure = None
        try:
            with ExitStack() as stack:
                gateway = stack.enter_context(Gateway(0, None, secrets.token_hex(32), self.worker.pilot.config.run_id,
                                                      participant_only=True))
                listener = threading.Thread(target=gateway.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True)
                listener.start()
                stack.callback(listener.join)
                stack.callback(gateway.shutdown)
                work = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="quick-", dir=path.parent)))
                config = work / "config.yml"
                config.write_text("{}\n", encoding="utf-8")
                process = subprocess.Popen(
                    [str(path), "tunnel", "--config", str(config), "--no-autoupdate", "--protocol", "http2",
                     "--metrics", "127.0.0.1:0", "--url", f"http://127.0.0.1:{gateway.server_port}"],
                    cwd=work, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                assert process.stdout is not None
                stream = process.stdout
                stack.callback(stream.close)
                # Retain only startup signals in memory. The participant fragment never reaches this process.
                messages: queue.Queue[bytes] = queue.Queue(48)
                discovered = threading.Event()

                def drain() -> None:
                    try:
                        for line in iter(lambda: stream.readline(8192), b""):
                            if b"Registered tunnel connection" in line:
                                self.edge_connected.set()
                            if not discovered.is_set():
                                try:
                                    messages.put_nowait(line)
                                except queue.Full:
                                    pass
                    except (OSError, ValueError):
                        return

                reader = threading.Thread(target=drain, daemon=True)
                reader.start()
                stack.callback(reader.join, 2)
                # Stop the child before closing a pipe that may have an active read.
                stack.callback(self._stop_process, process)
                origin = self._discover(process, messages)
                discovered.set()
                if origin is None or self.stop.is_set():
                    return
                gateway.origin = origin
                link = LocalPilotLink(gateway)
                with self.worker.pilot.lock:
                    self.worker.pilot.invites.retire_remote()
                    self.worker.gate = link
                relay = threading.Thread(target=link.run, args=(self.worker.origin,), daemon=True)
                relay.start()
                stack.callback(relay.join)
                stack.callback(link.stop.set)
                stack.callback(self._retire, gateway, link)
                self._monitor(process, origin, link)
        except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
            failure = str(exc).replace(str(path), "cloudflared")
        finally:
            with self.lock:
                self.origin = None
                self.tunnel_rss_mib = None
                self.state = "failed" if failure else "idle"
                self.message = failure or "Internet Pilot stopped. Create a fresh invitation after restarting."

    def _monitor(self, process: subprocess.Popen, origin: str, link: LocalPilotLink) -> None:
        import psutil

        startup = time.monotonic() + PUBLIC_READY_SECONDS
        expires = time.monotonic() + PILOT_SECONDS
        verified = False
        while not self.stop.is_set() and time.monotonic() < expires:
            if process.poll() is not None:
                raise RuntimeError(f"cloudflared exited with code {process.returncode}. Start a fresh route.")
            try:
                check_participant(origin)
            except (OSError, ValueError, http.client.HTTPException) as exc:
                if not verified and time.monotonic() > startup:
                    if isinstance(exc, socket.gaierror):
                        detail = f"system DNS could not resolve the issued hostname (resolver error {exc.errno})."
                    else:
                        detail = str(exc) if isinstance(exc, (ValueError, ssl.SSLError)) else type(exc).__name__
                    edge = "Connector registered." if self.edge_connected.is_set() else "Connector registration was not observed."
                    raise RuntimeError(f"Public HTTPS readiness failed: {detail} {edge}") from None
                state = "starting"
                message = "Waiting for the public HTTPS route to recover."
            else:
                verified = True
                state = "ready"
                message = "Public HTTPS is ready. Create an invitation with the HTTPS gateway selected."
            try:
                rss = psutil.Process(process.pid).memory_info().rss / 1024**2
            except psutil.Error:
                rss = None
            with self.lock:
                if not self.stop.is_set():
                    self.state, self.message = state, message
                    self.origin = origin if state == "ready" and link.ready(self.worker.origin) else None
                    self.tunnel_rss_mib = rss
            self.stop.wait(4 if verified else 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Install the pinned application-local Windows Cloudflare executable.")
    parser.add_argument("--install", action="store_true", required=True,
                        help="Download the official release after founder approval and verify its SHA-256.")
    args = parser.parse_args()
    if os.name != "nt":
        parser.error("The application-local installer targets Windows x64.")
    executable(get_project_root(), install=args.install)
    print(f"Verified cloudflared {CLOUDFLARED_VERSION} in the workspace runs directory.")


if __name__ == "__main__":
    main()
