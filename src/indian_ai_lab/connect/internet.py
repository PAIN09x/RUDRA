"""Own a temporary Cloudflare route for the browser-only FP64 participant gateway."""

from __future__ import annotations

import argparse
import hashlib
import http.client
import ipaddress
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
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from urllib.parse import urlencode, urlsplit
from urllib.request import urlopen

from indian_ai_lab.connect.gateway import INFO, PULL, RESULT, Gateway, GatewayLink, encode_pull
from indian_ai_lab.connect.protocol import VERSION, WORKLOAD
from indian_ai_lab.connect.service import WorkerServer
from indian_ai_lab.utils.validation import get_project_root

CLOUDFLARED_VERSION = "2026.12.0"
CLOUDFLARED_SHA256 = "d0e5ea55d46d0d28e5b55029f5a960b08751594634eb75e43652aeeb0082bcba"
CLOUDFLARED_NAME = "cloudflared-windows-amd64.exe"
TUNNEL_URL = re.compile(rb"\|\s+(https://[a-z0-9-]{1,63}\.trycloudflare\.com)\s+\|")
STARTUP_SECONDS = 45
PUBLIC_READY_SECONDS = 90
PILOT_SECONDS = 20 * 60
EXECUTABLE_LIMIT = 100 * 1024 * 1024
TUNNEL_ATTEMPTS = 3
DNS_BACKOFF = (1, 2, 4, 8, 8)
PUBLIC_RESOLVERS = {"Cloudflare": ("cloudflare-dns.com", "/dns-query"), "Google": ("dns.google", "/resolve")}
PROBE_ERRORS = (OSError, ValueError, http.client.HTTPException)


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


class ResolvedHTTPSConnection(http.client.HTTPSConnection):
    """Use a diagnostic address while retaining the original HTTP Host, TLS SNI and certificate identity."""

    def __init__(self, host: str, address: str, context: ssl.SSLContext) -> None:
        super().__init__(host, 443, timeout=3, context=context)
        self.address = address
        self.context = context

    def connect(self) -> None:
        stream = socket.create_connection((self.address, self.port), self.timeout)
        try:
            self.sock = self.context.wrap_socket(stream, server_hostname=self.host)
        except OSError:
            stream.close()
            raise


def check_participant(origin: str, address: str | None = None, workload: str = WORKLOAD) -> None:
    """Check both the public static page and the live coordinator response using normal TLS validation."""
    url = urlsplit(origin)
    assert url.hostname is not None
    context = ssl.create_default_context()
    for path in ("/", INFO):
        with_https = (ResolvedHTTPSConnection(url.hostname, address, context) if address else
                      http.client.HTTPSConnection(url.hostname, url.port, timeout=3, context=context))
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
                if not isinstance(info, dict) or info.get("protocol") != VERSION or info.get("workload") != workload:
                    raise ValueError("Public origin did not reach the FP64 coordinator.")
        finally:
            with_https.close()


@dataclass(frozen=True)
class DNSAnswer:
    status: str
    address: str | None = None


def public_dns(host: str, path: str, name: str) -> DNSAnswer:
    connection = http.client.HTTPSConnection(host, timeout=3)
    try:
        # The Quick Tunnel publishes IPv4 addresses. Only query the provider-issued hostname.
        connection.request("GET", f"{path}?{urlencode({'name': name, 'type': 'A'})}",
                           headers={"Accept": "application/dns-json"})
        response = connection.getresponse()
        if response.status != 200:
            return DNSAnswer("unavailable")
        answer = json.loads(response.read(8192))
        if not isinstance(answer, dict):
            return DNSAnswer("unavailable")
        if answer.get("Status") == 3:
            return DNSAnswer("NXDOMAIN")
        records = answer.get("Answer")
        if answer.get("Status") == 0 and isinstance(records, list):
            for record in records:
                if not isinstance(record, dict) or record.get("type") != 1 or not isinstance(record.get("data"), str):
                    continue
                try:
                    address = ipaddress.IPv4Address(record["data"])
                except ipaddress.AddressValueError:
                    continue
                if address.is_global and not address.is_multicast:
                    return DNSAnswer("resolved", str(address))
    finally:
        connection.close()
    return DNSAnswer("no address response")


class UnresolvedHostname(RuntimeError):
    """The issued hostname exhausted its system DNS retries."""


class LocalPilotLink(GatewayLink):
    """Reuse coordinator forwarding while keeping the relay off the public listener."""

    def __init__(self, gateway: Gateway, expires: float | None = None) -> None:
        super().__init__(gateway.origin, gateway.key, gateway.run_id)
        self.gateway = gateway
        self.expires = expires

    def _request(self, method: str, path: str, body: bytes | None = None, **headers: str) -> tuple[int, bytes]:
        if method == "GET" and path == PULL:
            return 200, encode_pull(self.gateway.pull())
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
        self.hostname: str | None = None
        self.attempt = 0
        self.dns: dict[str, str] = {}
        self.probes: dict[str, queue.Queue] = {}
        self.expires: float | None = None

    def status(self) -> dict:
        with self.lock:
            return {"state": self.state, "message": self.message, "origin": self.origin,
                    "tunnel_rss_mib": self.tunnel_rss_mib, "edge_registered": self.edge_connected.is_set(),
                    "hostname": self.hostname, "attempt": self.attempt, "dns": self.dns.copy(),
                    "remaining_seconds": max(0, self.expires - time.monotonic()) if self.expires is not None else None}

    def start(self) -> None:
        with self.lock:
            if self.thread and self.thread.is_alive():
                return
            path = executable(self.root)
            self.stop.clear()
            self.edge_connected.clear()
            self.hostname = None
            self.attempt = 0
            self.dns = {}
            self.state = "starting"
            self.expires = None
            self.message = "Waiting for Cloudflare and the public participant page."
            self.thread = threading.Thread(target=self._run, args=(path,), daemon=True)
            self.thread.start()

    def shutdown(self, *, wait: bool = True) -> None:
        with self.worker.pilot.lock, self.lock:
            thread = self.thread
            if thread and thread.is_alive():
                self.state = "stopping"
                self.origin = None
                self.message = "Closing the temporary route and retiring its invitations."
                self.stop.set()
                if isinstance(self.worker.gate, LocalPilotLink):
                    self.worker.gate.enabled = False
        if wait and thread:
            thread.join()

    def _publish(self, state: str, message: str, *, origin: str | None = None) -> None:
        with self.lock:
            if not self.stop.is_set():
                self.state, self.message, self.origin = state, message, origin

    def _discover(self, process: subprocess.Popen, messages: queue.Queue[bytes], expires: float) -> str | None:
        deadline = min(time.monotonic() + STARTUP_SECONDS, expires)
        diagnostic = "Cloudflare did not issue a Quick Tunnel hostname within the startup deadline."
        origin = None
        while not self.stop.is_set() and time.monotonic() < deadline:
            if origin and self.edge_connected.is_set():
                return origin
            try:
                line = messages.get(timeout=0.25)
            except queue.Empty:
                if process.poll() is not None:
                    raise RuntimeError(f"cloudflared exited with code {process.returncode}. {diagnostic}") from None
                continue
            issued = TUNNEL_URL.search(line)
            if issued:
                origin = issued.group(1).decode("ascii")
                with self.lock:
                    self.hostname = urlsplit(origin).hostname
                diagnostic = "Cloudflare issued a hostname, but connector registration was not observed."
                self._publish("starting", "Cloudflare issued a hostname. Waiting for connector registration.")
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
            expired = link.expires is not None and time.monotonic() >= link.expires
            self.worker.pilot.disconnect_audience("peer", "Gateway time limit reached" if expired else "Gateway disconnected")
            self.worker.pilot.invites.retire_remote()

    def _run(self, path: Path) -> None:
        failure = None
        with self.lock:
            self.expires = expires = time.monotonic() + PILOT_SECONDS
        try:
            for attempt in range(1, TUNNEL_ATTEMPTS + 1):
                if self.stop.is_set() or time.monotonic() >= expires:
                    break
                self.edge_connected.clear()
                with self.lock:
                    self.hostname = None
                    self.attempt = attempt
                    self.dns = {}
                    self.tunnel_rss_mib = None
                self._publish("starting", f"Requesting a Cloudflare tunnel (attempt {attempt} of {TUNNEL_ATTEMPTS}).")
                try:
                    self._connect(path, expires)
                    break
                except UnresolvedHostname as exc:
                    if attempt == TUNNEL_ATTEMPTS:
                        raise
                    self._publish("starting", f"{exc} The failed connector was stopped. Requesting a fresh hostname.")
                    self.stop.wait(attempt)
        except (*PROBE_ERRORS, RuntimeError) as exc:
            failure = str(exc).replace(str(path), "cloudflared")
        finally:
            with self.lock:
                self.origin = None
                self.tunnel_rss_mib = None
                self.state = "failed" if failure and not self.stop.is_set() else "idle"
                self.message = (f"{failure} Select Retry Connection to try again." if self.state == "failed" else
                                "Internet Pilot stopped. Create a fresh invitation after restarting.")

    def _connect(self, path: Path, expires: float) -> None:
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
            origin = self._discover(process, messages, expires)
            discovered.set()
            if origin is None or self.stop.is_set():
                return
            self._publish("connector_registered", "Cloudflare connector registered. Checking the issued hostname.")
            gateway.origin = origin
            link = LocalPilotLink(gateway, expires)
            with self.worker.pilot.lock:
                if self.stop.is_set():
                    return
                self.worker.pilot.invites.retire_remote()
                self.worker.gate = link
            relay = threading.Thread(target=link.run, args=(self.worker.origin,), daemon=True)
            relay.start()
            stack.callback(relay.join)
            stack.callback(link.stop.set)
            stack.callback(self._retire, gateway, link)
            self._monitor(process, origin, link, expires)

    def _probe(self, key: str, operation, fallback):
        """Bound waits even when the system resolver blocks, with one in-flight probe per service."""
        pending = self.probes.get(key)
        if pending is not None:
            if pending.empty():
                return fallback
            # The timed-out result may be stale or from an earlier hostname.
            del self.probes[key]
        pending = self.probes[key] = queue.Queue(1)

        def run() -> None:
            try:
                pending.put(operation())
            except PROBE_ERRORS as exc:
                pending.put(exc)

        threading.Thread(target=run, daemon=True).start()
        try:
            result = pending.get(timeout=4)
        except queue.Empty:
            return fallback
        del self.probes[key]
        return result

    def _resolve(self, hostname: str, process: subprocess.Popen, expires: float) -> tuple[bool, str | None]:
        detail = "Checking system DNS for the issued hostname."
        for index in range(len(DNS_BACKOFF) + 1):
            if self.stop.is_set() or time.monotonic() >= expires:
                return False, None
            self._check_process(process)
            self._publish("dns_resolving", f"{detail} Checking DNS ({index + 1} of {len(DNS_BACKOFF) + 1}).")
            result = self._probe("system", lambda: socket.getaddrinfo(hostname, 443, type=socket.SOCK_STREAM), None)
            if result and not isinstance(result, OSError):
                with self.lock:
                    self.dns["system"] = "resolved"
                return True, None
            system = f"error {result.errno}" if isinstance(result, OSError) else "timed out"
            with self.lock:
                self.dns["system"] = system
            if index in (0, len(DNS_BACKOFF)):
                public: dict[str, str] = {}
                address = None
                for provider, (host, path) in PUBLIC_RESOLVERS.items():
                    if self.stop.is_set():
                        return False, None
                    answer = self._probe(provider, partial(public_dns, host, path, hostname), None)
                    public[provider] = answer.status if isinstance(answer, DNSAnswer) else "unavailable"
                    if isinstance(answer, DNSAnswer) and answer.address and address is None:
                        address = answer.address
                with self.lock:
                    self.dns.update(public)
                if "resolved" in public.values():
                    detail = f"System DNS {system}. Public DNS resolved the hostname, suggesting a local resolver or cache issue."
                elif set(public.values()) == {"NXDOMAIN"}:
                    detail = f"System DNS {system}. Both public resolvers report the Cloudflare hostname does not exist."
                else:
                    detail = f"System DNS {system}. Public DNS could not confirm whether the hostname is published."
                if address and index == len(DNS_BACKOFF):
                    with self.lock:
                        self.dns["path"] = "public DNS fallback"
                    return True, address
            if index < len(DNS_BACKOFF):
                wait = DNS_BACKOFF[index]
                self._publish("dns_resolving", f"{detail} Retrying in {wait} seconds.")
                self.stop.wait(min(wait, max(0, expires - time.monotonic())))
        self._publish("starting", f"{detail} Closing the unresolved tunnel.")
        raise UnresolvedHostname(detail)

    @staticmethod
    def _check_process(process: subprocess.Popen) -> None:
        if process.poll() is not None:
            raise RuntimeError(f"cloudflared exited with code {process.returncode}.")

    def _monitor(self, process: subprocess.Popen, origin: str, link: LocalPilotLink, expires: float) -> None:
        import psutil

        hostname = urlsplit(origin).hostname
        assert hostname is not None
        resolved, address = self._resolve(hostname, process, expires)
        if not resolved:
            return
        deadline = min(time.monotonic() + PUBLIC_READY_SECONDS, expires)
        self._publish("https_verifying", "DNS resolved. Verifying the public certificate, participant page and coordinator.")
        verified = False
        while not self.stop.is_set() and time.monotonic() < expires:
            self._check_process(process)
            workload = self.worker.pilot.config.task
            probe = partial(check_participant, origin, address, workload) if workload != WORKLOAD else partial(
                check_participant, origin, address,
            )
            error = self._probe("https", probe, TimeoutError())
            if error is not None or not link.ready(self.worker.origin):
                if verified:
                    deadline = min(time.monotonic() + PUBLIC_READY_SECONDS, expires)
                    verified = False
                self._publish("https_verifying", "Public HTTPS or the coordinator is unavailable. Checking the route again.")
                if isinstance(error, socket.gaierror):
                    resolved, address = self._resolve(hostname, process, expires)
                    if not resolved:
                        return
                elif isinstance(error, ssl.SSLCertVerificationError):
                    raise RuntimeError("Public HTTPS certificate identity or trust validation failed.") from error
                if time.monotonic() >= deadline:
                    detail = str(error) if isinstance(error, ValueError) else type(error).__name__ if error else "coordinator unavailable"
                    raise RuntimeError(f"Public HTTPS readiness failed ({detail}). Connector registered.")
            else:
                verified = True
                message = "Public HTTPS and certificate verified. You can create a remote invitation."
                if address:
                    message += " Verified via public DNS. This computer's system resolver could not find the hostname."
                self._publish("ready", message, origin=origin)
            try:
                rss = psutil.Process(process.pid).memory_info().rss / 1024**2
            except psutil.Error:
                rss = None
            with self.lock:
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
