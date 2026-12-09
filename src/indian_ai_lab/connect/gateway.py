"""Bounded HTTPS rendezvous. The gateway owns neither a ledger nor a model."""

from __future__ import annotations

import argparse
import hmac
import http.client
import json
import os
import queue
import secrets
import ssl
import threading
import time
from dataclasses import dataclass, field
from importlib.resources import files
from urllib.parse import urlsplit

from indian_ai_lab.connect.protocol import OPERATIONS, check_token
from indian_ai_lab.connect.service import (
    ASSETS,
    HTTP_PREFIX,
    PACKAGE_LIMIT,
    WorkerHandler,
    WorkerServer,
)
from indian_ai_lab.connect.tensors import DOWNLOAD as TENSOR_GET
from indian_ai_lab.connect.tensors import MIME, PREFIX, TENSOR_OPERATIONS, UPLOAD, read_bounded
from indian_ai_lab.data_factory.config import canonical, identifier
from indian_ai_lab.distributed.artifacts import MAX_MESSAGE, decode

PULL = "/relay/v1/pull"
RESULT = "/relay/v1/result"
INFO = HTTP_PREFIX + "info"
DOWNLOAD = HTTP_PREFIX + "native"
WRITE_ROUTES = {HTTP_PREFIX + route for route in ("redeem", "activate", "device", "pair", "native")}
WRITE_ROUTES.update(HTTP_PREFIX + "worker/" + operation for operation in OPERATIONS | TENSOR_OPERATIONS | {"start", "stop"})
TENSOR_UPLOAD = HTTP_PREFIX + "worker/" + UPLOAD
TENSOR_DOWNLOAD = HTTP_PREFIX + "worker/" + TENSOR_GET
RELAY_LIMIT = 2 * MAX_MESSAGE + 512
PACKAGE_TIMEOUT = 25


def https_origin(origin: str) -> str:
    url = urlsplit(origin)
    port = url.port
    if (url.scheme != "https" or not url.hostname or url.username is not None or url.path
            or origin != f"https://{url.netloc}" or not origin.isascii() or port == 0
            or any(char.isspace() for char in origin) or "\\" in origin):
        raise ValueError("Configure a canonical HTTPS origin, without a path, query, or credentials.")
    return origin


@dataclass
class Exchange:
    path: str
    body: str | bytes
    token: str
    ready: threading.Event = field(default_factory=threading.Event)
    result: tuple[int, bytes] | None = None


class Gateway(WorkerServer):
    """One dedicated origin and one authenticated outbound coordinator channel."""

    def __init__(self, port: int, origin: str | None, key: str, run: str, *,
                 tls: ssl.SSLContext | None = None, participant_only: bool = False) -> None:
        public_origin = https_origin(origin) if origin is not None else ""
        self.key = check_token(key)
        self.run_id = identifier(run)
        super().__init__(port, handler=GatewayHandler)
        self.origin = public_origin
        self.participant_only = participant_only
        self.waiting: queue.Queue[str] = queue.Queue(8)
        self.pending: dict[str, Exchange] = {}
        self.pending_lock = threading.Lock()
        self.clients = threading.BoundedSemaphore(8)
        self.download = threading.BoundedSemaphore(1)
        self.last_poll = float("-inf")
        if tls is not None:
            self.socket = tls.wrap_socket(self.socket, server_side=True, do_handshake_on_connect=False)

    def service_actions(self) -> None:
        pass

    def exchange(self, request: Exchange) -> tuple[int, bytes] | None:
        if time.monotonic() - self.last_poll > 4 or not self.clients.acquire(blocking=False):
            return None
        identifier = secrets.token_hex(32)
        try:
            with self.pending_lock:
                self.pending[identifier] = request
            self.waiting.put_nowait(identifier)
            request.ready.wait(PACKAGE_TIMEOUT if request.path == DOWNLOAD else 3)
            return request.result
        except queue.Full:
            return None
        finally:
            with self.pending_lock:
                self.pending.pop(identifier, None)
            self.clients.release()

    def pull(self) -> dict:
        self.last_poll = time.monotonic()
        while True:
            try:
                identifier = self.waiting.get(timeout=0.75)
            except queue.Empty:
                return {}
            with self.pending_lock:
                request = self.pending.get(identifier)
                if request is not None:
                    return {"id": identifier, "path": request.path, "body": request.body, "token": request.token}

    def complete(self, identifier: str, request: Exchange, code: int, payload: bytes) -> None:
        with self.pending_lock:
            if self.pending.get(identifier) is not request or request.ready.is_set():
                raise KeyError
            request.result = code, payload
            request.ready.set()


class GatewayHandler(WorkerHandler):
    server: Gateway

    def handle(self) -> None:
        try:
            super().handle()
        except (ConnectionError, TimeoutError, ssl.SSLError):
            return

    def _send(self, status: int, payload: bytes, mime: str = "application/json") -> None:
        try:
            super()._send(status, payload, mime)
        except (ConnectionError, TimeoutError, ssl.SSLEOFError):
            return

    def _relay(self, token: str, writing: bool) -> None:
        gateway = self.server
        if not hmac.compare_digest(token, gateway.key) or self.headers.get_all("X-Rudra-Run", []) != [gateway.run_id]:
            raise PermissionError
        if self.path == PULL and not writing:
            self._send(200, encode_pull(gateway.pull()))
            return
        if self.path != RESULT or not writing:
            raise KeyError
        identifier = check_token(self.headers.get("X-Rudra-Exchange"))
        code = int(self.headers.get("X-Rudra-Status", "0"))
        if code not in {200, 400, 403, 404, 409, 429, 503}:
            raise ValueError
        with gateway.pending_lock:
            request = gateway.pending.get(identifier)
        if request is None or request.ready.is_set():
            raise KeyError
        payload = read_bounded(self.headers, self.rfile, PACKAGE_LIMIT if request.path == DOWNLOAD and code == 200 else MAX_MESSAGE)
        gateway.complete(identifier, request, code, payload)
        self._send(200, b"{}")

    def _run(self, writing: bool) -> None:
        try:
            gateway = self.server
            origin = gateway.origin
            if not origin or self.headers.get_all("Host", []) != [urlsplit(origin).netloc]:
                raise PermissionError
            if gateway.participant_only and self.path in {PULL, RESULT, DOWNLOAD, HTTP_PREFIX + "pair", HTTP_PREFIX + "activate"}:
                raise KeyError
            auth = self.headers.get_all("Authorization", [])
            token = auth[0][7:] if len(auth) == 1 and auth[0].startswith("Bearer ") else ""
            if token:
                check_token(token)
            if self.path in {PULL, RESULT}:
                return self._relay(token, writing)
            if not writing and self.path in ASSETS:
                filename, mime = ASSETS[self.path]
                return self._send(200, files("indian_ai_lab.connect").joinpath("assets", filename).read_bytes(), mime)
            if (writing and self.path not in WRITE_ROUTES) or (not writing and self.path != INFO):
                raise KeyError
            sensitive = self.path in {DOWNLOAD, HTTP_PREFIX + "redeem", HTTP_PREFIX + "activate", HTTP_PREFIX + "pair"}
            if not gateway.rate("participants", sensitive):
                return self._send(429, b'{"error":"Gateway rate limit reached."}')
            body = ""
            if writing:
                if self.headers.get_all("Origin", []) != [origin]:
                    raise PermissionError
                if self.path == TENSOR_UPLOAD:
                    body = read_bounded(self.headers, self.rfile, MAX_MESSAGE, MIME)
                else:
                    raw = read_bounded(self.headers, self.rfile, MAX_MESSAGE, "application/json")
                    decode(raw)
                    body = raw.decode("utf-8")
            if self.path == DOWNLOAD:
                if not gateway.download.acquire(blocking=False):
                    return self._send(429, b'{"error":"A launcher download is already in progress."}')
                try:
                    result = gateway.exchange(Exchange(self.path, body, token))
                finally:
                    gateway.download.release()
            else:
                result = gateway.exchange(Exchange(self.path, body, token))
            if result is None:
                return self._send(503, b'{"error":"Coordinator unavailable. Retry after it reconnects."}')
            code, payload = result
            mime = {DOWNLOAD: "application/octet-stream", TENSOR_DOWNLOAD: MIME}.get(
                self.path, "application/json",
            ) if code == 200 else "application/json"
            self._send(code, payload, mime)
        except (ConnectionError, TimeoutError, ssl.SSLEOFError):
            pass
        except KeyError:
            self._send(404, b'{"error":"Gateway endpoint unavailable."}')
        except PermissionError:
            self._send(403, b'{"error":"Gateway authentication or origin check failed."}')
        except (ValueError, TypeError, RecursionError):
            self._send(400, b'{"error":"Invalid gateway message."}')


def encode_pull(request: dict) -> bytes:
    """Encode a binary relay upload with a bounded routing header."""
    if request.get("path") != TENSOR_UPLOAD:
        return canonical(request)
    header = canonical({key: request[key] for key in ("id", "path", "token")})
    return PREFIX.pack(len(header)) + header + request["body"]


def decode_pull(raw: bytes) -> dict:
    if raw.startswith(b"{"):
        return decode(raw) if len(raw) <= MAX_MESSAGE else json.loads(raw)
    length, = PREFIX.unpack_from(raw) if len(raw) >= PREFIX.size else (0,)
    boundary = PREFIX.size + length
    if not 0 < length <= 512 or not 0 < len(raw) - boundary <= MAX_MESSAGE:
        raise ValueError("Invalid binary relay routing header.")
    header = decode(raw[PREFIX.size:boundary])
    if set(header) != {"id", "path", "token"} or header["path"] != TENSOR_UPLOAD:
        raise ValueError("Invalid binary relay route.")
    return {**header, "body": raw[boundary:]}


class GatewayLink:
    """Initiates every connection from the coordinator and forwards allowlisted requests locally."""

    require_enrollment_consent = True

    def __init__(self, origin: str, key: str, run: str, *, context: ssl.SSLContext | None = None) -> None:
        self.origin = https_origin(origin)
        self.key = check_token(key)
        self.run_id = identifier(run)
        self.local_key = secrets.token_hex(32)
        self.context = context or ssl.create_default_context()
        if not self.context.check_hostname or self.context.verify_mode != ssl.CERT_REQUIRED:
            raise ValueError("Gateway TLS must verify certificates and hostnames.")
        self.connected_at = float("-inf")
        self.stop = threading.Event()
        self.enabled = True

    def accepts(self, headers) -> bool:
        value = headers.get("X-Rudra-Local", "")
        return self.enabled and value.isascii() and hmac.compare_digest(value, self.local_key) and headers.get_all("Host", []) == [
            urlsplit(self.origin).netloc,
        ]

    def ready(self, _backend: str) -> bool:
        return self.enabled and time.monotonic() - self.connected_at < 4

    def _request(self, method: str, path: str, body: bytes | None = None, **headers: str) -> tuple[int, bytes]:
        url = urlsplit(self.origin)
        timeout = PACKAGE_TIMEOUT - 3 if path == RESULT and body and len(body) > MAX_MESSAGE else 2
        conn = http.client.HTTPSConnection(url.hostname, url.port, timeout=timeout, context=self.context)
        try:
            conn.request(method, path, body,
                         {"Authorization": f"Bearer {self.key}", "X-Rudra-Run": self.run_id, **headers})
            response = conn.getresponse()
            data = response.read(RELAY_LIMIT + 1)
            if len(data) > RELAY_LIMIT:
                raise ValueError("Gateway response exceeds the relay limit.")
            return response.status, data
        finally:
            conn.close()

    def _forward(self, backend: str, request: dict) -> None:
        identifier = check_token(request["id"])
        path = request["path"]
        if path not in WRITE_ROUTES and path != INFO:
            raise ValueError("Invalid relay path.")
        data = request["body"] if path == TENSOR_UPLOAD else request["body"].encode("utf-8")
        if not isinstance(data, bytes):
            raise ValueError("Expected binary relay body.")
        if len(data) > MAX_MESSAGE or (path == INFO) == bool(data):
            raise ValueError("Invalid relay body.")
        headers = {"Host": urlsplit(self.origin).netloc, "X-Forwarded-Proto": "https",
                   "X-Rudra-Local": self.local_key, "Origin": self.origin,
                   "Content-Type": MIME if path == TENSOR_UPLOAD else "application/json"}
        if request["token"]:
            headers["Authorization"] = "Bearer " + check_token(request["token"])
        local = http.client.HTTPConnection("127.0.0.1", urlsplit(backend).port, timeout=2)
        try:
            local.request("GET" if path == INFO else "POST", path, data or None, headers)
            response = local.getresponse()
            maximum = PACKAGE_LIMIT if path == DOWNLOAD and response.status == 200 else MAX_MESSAGE
            content = response.read(maximum + 1)
            if len(content) > maximum:
                raise ValueError("Coordinator response exceeds the relay limit.")
        finally:
            local.close()
        self._request("POST", RESULT, content, **{"X-Rudra-Exchange": identifier, "X-Rudra-Status": str(response.status)})

    def _download(self, backend: str, request: dict) -> None:
        try:
            self._forward(backend, request)
        except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
            pass

    def run(self, backend: str) -> None:
        download: threading.Thread | None = None
        while not self.stop.is_set():
            if self.enabled:
                try:
                    status, body = self._request("GET", PULL)
                    if status == 200:
                        request = decode_pull(body)
                        if request and self.enabled:
                            if request["path"] == DOWNLOAD:
                                if download is None or not download.is_alive():
                                    download = threading.Thread(target=self._download, args=(backend, request), daemon=True)
                                    download.start()
                            else:
                                self._forward(backend, request)
                        self.connected_at = time.monotonic()
                        continue
                except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError, http.client.HTTPException):
                    pass
            self.connected_at = float("-inf")
            self.stop.wait(0.5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", required=True)
    parser.add_argument("--run", required=True, help="Connect run accepted at this gateway")
    parser.add_argument("--port", type=int, default=18767)
    args = parser.parse_args()
    key = os.environ.get("RUDRA_GATEWAY_KEY", "")
    with Gateway(args.port, args.origin, key, args.run) as server:
        print(f"RUDRA Gateway loopback backend ready for {server.origin}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
