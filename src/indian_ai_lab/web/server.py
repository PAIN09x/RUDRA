"""Foreground HTTP service for ARJUN Chat and RUDRA Studio."""

from __future__ import annotations

import argparse
import hmac
import json
import os
import secrets
import socket
import sys
import threading
import time
import webbrowser
from collections import defaultdict, deque
from contextlib import ExitStack
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from indian_ai_lab.connect.protocol import MAX_BROWSER_SESSION_SECONDS, MAX_SESSION_SECONDS
from indian_ai_lab.hardware.memory_budget import ResourceBudgetExceeded
from indian_ai_lab.utils.validation import atomic_write_json, get_project_root, load_json_config
from indian_ai_lab.web.state import Workspace, bounded, ensure_resources, key, label, prompt_context

WEB_FILES = {"/": ("index.html", "text/html; charset=utf-8"),
             "/app.css": ("app.css", "text/css; charset=utf-8"),
             "/app.js": ("app.js", "text/javascript; charset=utf-8")}
COOKIE = "arjun_session"
BOOTSTRAP_COOKIE = "arjun_bootstrap"
BOOTSTRAP_SECONDS = 90
MAX_BODY = 24_576


class RateLimit(Exception):
    pass


class Server(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 12

    def __init__(self, workspace: Workspace, port: int, *, bootstrap: bool = False) -> None:
        self.workspace = workspace
        self.login_secret = secrets.token_urlsafe(24)
        self.control_secret = secrets.token_urlsafe(24)
        self.sessions: dict[str, tuple[str, float]] = {}
        self.rate = defaultdict(deque)
        self.session_lock = threading.RLock()
        self.bootstrap_enabled = bootstrap
        self.bootstrap: dict[str, tuple[str, float, bool]] = {}
        self.console_input = ""
        self.connect = None
        self.internet = None
        self.local_connect: ExitStack | None = None
        self.slots = threading.BoundedSemaphore(12)
        super().__init__(("127.0.0.1", port), Handler)
        self.host = f"127.0.0.1:{self.server_port}"
        self.url = f"http://{self.host}"

    def open_local_connect(self, data: dict) -> dict:
        from indian_ai_lab.connect.service import Pilot, WorkerServer
        from indian_ai_lab.data_factory.config import identifier, safe_path
        from indian_ai_lab.distributed.training import DECODER_TASK, integer
        from indian_ai_lab.phase04_cli import run_writer

        if set(data) != {"run", "rounds", "workload", "dynamic", "resume"} or (
            type(data["resume"]) is not bool or type(data["dynamic"]) is not bool
            or data["workload"] not in ("linear_fp64", DECODER_TASK)
        ):
            raise ValueError("Choose a verified workload, a scheduling mode and create or resume.")
        name = identifier(data["run"])
        rounds = integer(data["rounds"], 1, 120)
        state = self.workspace
        root = safe_path(state.root, f"runs/{name}")
        with state.lock, ExitStack() as stack:
            if self.connect is not None:
                raise RuntimeError("Close the active shared run before opening another.")
            if state.generating or (state.job and state.job.process.poll() is None):
                raise RuntimeError("Finish local ARJUN work before opening a shared coordinator.")
            ensure_resources(state.root)
            stack.enter_context(run_writer(root.with_suffix(".connect.lock")))
            if data["resume"]:
                if not (root / "authority.sqlite3").is_file():
                    raise ValueError("No existing shared ledger has that run name.")
            elif root.exists():
                raise ValueError("The run name already exists. Use Resume with its original settings.")
            decoder = None
            if data["workload"] == DECODER_TASK:
                from indian_ai_lab.connect.decoder import DecoderPilot, debug_config

                inputs = safe_path(state.root, f"runs/{name}_debug_input")
                if data["resume"] and not (inputs / "config.json").is_file():
                    raise ValueError("The pinned debug input configuration is missing.")
                if not data["resume"] and inputs.exists():
                    raise ValueError("A prior input directory uses this name. Choose a fresh run name.")
                decoder = DecoderPilot(debug_config(state.root, inputs, name, rounds))
            worker = stack.enter_context(WorkerServer(0))
            worker.pilot = Pilot(root, worker.server_port, rounds, dynamic=data["dynamic"], decoder=decoder)
            stack.callback(worker.pilot.close)
            thread = threading.Thread(target=worker.serve_forever, kwargs={"poll_interval": 0.25}, daemon=True)
            thread.start()
            stack.callback(thread.join)
            stack.callback(worker.shutdown)
            self.local_connect = stack.pop_all()
            self.connect = worker
            return {"run": name, "local_origin": worker.origin}

    def close_local_connect(self) -> None:
        with self.workspace.lock:
            if self.local_connect is None:
                return
            pilot = self.connect.pilot
            try:
                with pilot.lock:
                    pilot.authority.pause(pilot.keys["admin"], True)
            finally:
                stack, self.local_connect = self.local_connect, None
                self.connect = None
                stack.close()

    def server_close(self) -> None:
        try:
            self.close_local_connect()
        finally:
            super().server_close()

    def process_request(self, request: socket.socket, address: tuple) -> None:
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request: socket.socket, address: tuple) -> None:
        try:
            super().process_request_thread(request, address)
        finally:
            self.slots.release()

    def limit(self, bucket: str, count: int, seconds: int) -> None:
        now = time.monotonic()
        with self.session_lock:
            items = self.rate[bucket]
            while items and now - items[0] >= seconds:
                items.popleft()
            if len(items) >= count:
                raise RateLimit
            items.append(now)

    def session(self, cookie: str) -> str | None:
        now = time.monotonic()
        with self.session_lock:
            item = self.sessions.get(cookie)
            return item[0] if item and item[1] > now else None

    def login(self) -> tuple[str, str]:
        now = time.monotonic()
        with self.session_lock:
            self.sessions = {session: item for session, item in self.sessions.items() if now < item[1]}
            if len(self.sessions) >= 16:
                raise RateLimit
            session, csrf = secrets.token_urlsafe(32), secrets.token_urlsafe(32)
            self.sessions[session] = (csrf, now + 8 * 3600)
        return session, csrf

    def begin_bootstrap(self) -> tuple[str, str]:
        if not self.bootstrap_enabled:
            raise KeyError
        with self.session_lock:
            now = time.monotonic()
            self.bootstrap = {key: entry for key, entry in self.bootstrap.items() if entry[1] > now}
            if len(self.bootstrap) >= 4:
                raise RateLimit
            active_codes = {entry[0] for entry in self.bootstrap.values()}
            while (code := f"{secrets.randbelow(1_000_000):06d}") in active_codes:
                pass
            token = secrets.token_urlsafe(32)
            self.bootstrap[token] = (code, now + BOOTSTRAP_SECONDS, False)
            return token, code

    def approve_bootstrap(self, code: str) -> bool:
        with self.session_lock:
            for token, (expected, expires, approved) in self.bootstrap.items():
                if not approved and expires > time.monotonic() and _matches(code, expected):
                    self.bootstrap[token] = (expected, expires, True)
                    return True
        return False

    def redeem_bootstrap(self, token: str) -> tuple[str, str] | None:
        with self.session_lock:
            entry = self.bootstrap.get(token)
            if entry is None or entry[1] <= time.monotonic():
                self.bootstrap.pop(token, None)
                raise PermissionError
            if not entry[2]:
                return None
            session = self.login()
            del self.bootstrap[token]
            return session

    def service_actions(self) -> None:
        self.workspace.expire_model()
        if not self.bootstrap_enabled:
            return
        import msvcrt

        while msvcrt.kbhit():
            char = msvcrt.getwch()
            if char in ("\x00", "\xe0"):
                msvcrt.getwch()
            elif char == "\r":
                if self.console_input:
                    approved = self.approve_bootstrap(self.console_input)
                    print("Browser sign-in approved." if approved else "No matching pending browser sign-in.", flush=True)
                self.console_input = ""
            elif char == "\b":
                self.console_input = self.console_input[:-1]
            elif char in "0123456789" and len(self.console_input) <= 6:
                self.console_input += char


class Handler(BaseHTTPRequestHandler):
    server: Server

    def setup(self) -> None:
        super().setup()
        self.connection.settimeout(6)

    def log_message(self, *_args) -> None:
        pass

    def _headers(self, status: int, mime: str, size: int | None = None, cookie: str | None = None,
                 bootstrap: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; style-src 'self'; "
                         "connect-src 'self'; img-src 'self'; frame-ancestors 'none'; form-action 'none'; base-uri 'none'")
        if size is not None:
            self.send_header("Content-Length", str(size))
        if cookie is not None:
            self._set_cookie(COOKIE, cookie, "/", 28800)
        if bootstrap is not None:
            self._set_cookie(BOOTSTRAP_COOKIE, bootstrap, "/api/bootstrap", BOOTSTRAP_SECONDS)
        self.end_headers()

    def _set_cookie(self, name: str, value: str, path: str, age: int) -> None:
        self.send_header("Set-Cookie", f"{name}={value}; Path={path}; HttpOnly; SameSite=Strict; Max-Age={age if value else 0}")

    def _json(self, value, status: int = 200, cookie: str | None = None, bootstrap: str | None = None) -> None:
        data = json.dumps(value, allow_nan=False).encode("utf-8")
        self._headers(status, "application/json", len(data), cookie, bootstrap)
        self.wfile.write(data)

    def _body(self) -> dict:
        if self.headers.get("Content-Type") != "application/json" or self.headers.get("Transfer-Encoding"):
            raise ValueError("Expected a bounded JSON request")
        sizes = self.headers.get_all("Content-Length", [])
        if len(sizes) != 1 or not sizes[0].isdigit() or not 0 <= int(sizes[0]) <= MAX_BODY:
            raise ValueError("Invalid request length")
        request = json.loads(self.rfile.read(int(sizes[0])))
        if not isinstance(request, dict):
            raise ValueError("Expected a JSON object")
        return request

    def _cookie(self, name: str) -> str:
        cookies = SimpleCookie(self.headers.get("Cookie", ""))
        token = cookies.get(name)
        return token.value if token else ""

    def do_GET(self) -> None:
        self._run(False)

    def do_POST(self) -> None:
        self._run(True)

    def _run(self, writing: bool) -> None:
        try:
            if self.headers.get_all("Host", []) != [self.server.host]:
                raise PermissionError
            path = urlsplit(self.path)
            if path.scheme or path.netloc or len(self.path) > 1200:
                raise ValueError("Invalid local request")
            if not writing and path.path in WEB_FILES:
                filename, mime = WEB_FILES[path.path]
                data = files("indian_ai_lab.web").joinpath("assets", filename).read_bytes()
                self._headers(HTTPStatus.OK, mime, len(data))
                self.wfile.write(data)
                return
            if not writing and path.path in {"/theme.css", "/dropdown.js"}:
                filename = path.path[1:]
                body = files("indian_ai_lab.connect").joinpath("assets", filename).read_bytes()
                mime = "text/css" if filename == "theme.css" else "text/javascript"
                self._headers(200, f"{mime}; charset=utf-8", len(body))
                self.wfile.write(body)
                return
            if not writing and path.path == "/appearance.css":
                colors = self.server.workspace.colors
                body = (f":root[data-theme=dark]{{--accent:{colors['dark_accent']}}}"
                        f":root[data-theme=light]{{--accent:{colors['light_accent']}}}").encode("ascii")
                self._headers(200, "text/css", len(body))
                self.wfile.write(body)
                return
            if writing and path.path == "/control/shutdown":
                expected = f"Bearer {self.server.control_secret}"
                if not _matches(self.headers.get("Authorization"), expected):
                    raise PermissionError
                self._json({"stopping": True})
                threading.Thread(target=self.server.shutdown, daemon=True).start()
                return
            related_site = self.headers.get("Sec-Fetch-Site")
            if related_site in ("cross-site", "same-site") or (
                writing and self.headers.get_all("Origin", []) != [self.server.url]
            ):
                raise PermissionError
            self.server.limit("api", 240, 60)
            if not writing and path.path == "/api/bootstrap":
                self._json({"available": self.server.bootstrap_enabled})
                return
            if writing and path.path.startswith("/api/bootstrap/"):
                self._body()
                if path.path == "/api/bootstrap/start":
                    self.server.limit("bootstrap", 8, 90)
                    token, code = self.server.begin_bootstrap()
                    self._json({"code": code, "expires_in": BOOTSTRAP_SECONDS}, bootstrap=token)
                elif path.path == "/api/bootstrap/redeem":
                    session = self.server.redeem_bootstrap(self._cookie(BOOTSTRAP_COOKIE))
                    if session:
                        self._json({"csrf": session[1]}, cookie=session[0], bootstrap="")
                    else:
                        self._json({"pending": True}, HTTPStatus.ACCEPTED)
                else:
                    raise KeyError
                return
            if writing and path.path == "/api/login":
                self.server.limit("login", 10, 60)
                if not _matches(self._body().get("secret"), self.server.login_secret):
                    raise PermissionError
                session, csrf = self.server.login()
                self._json({"csrf": csrf}, cookie=session)
                return
            session_token = self._cookie(COOKIE)
            csrf = self.server.session(session_token)
            if csrf is None or (writing and not _matches(self.headers.get("X-CSRF-Token"), csrf)):
                raise PermissionError
            if writing and path.path == "/api/logout":
                self._body()
                with self.server.session_lock:
                    self.server.sessions.pop(session_token, None)
                self._json({}, cookie="", bootstrap="")
            elif writing:
                self._post(path.path, self._body())
            elif path.path == "/api/session":
                self._json({"csrf": csrf})
            else:
                self._get(path.path, parse_qs(path.query, max_num_fields=8))
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        except PermissionError:
            self._json({"error": "Access denied"}, 403)
        except RateLimit:
            self._json({"error": "Too many local requests. Try again shortly."}, 429)
        except KeyError:
            self._json({"error": "Requested local item is unavailable"}, 404)
        except ResourceBudgetExceeded as exc:
            self._json({"error": str(exc)}, 409)
        except (ValueError, TypeError, RecursionError) as exc:
            self._json({"error": str(exc)}, 400)
        except RuntimeError as exc:
            self._json({"error": str(exc)}, 409)
        except OSError:
            self._json({"error": "A local file or runtime resource is unavailable"}, 503)

    def _get(self, path: str, query: dict) -> None:
        state = self.server.workspace
        if path == "/api/chats":
            value = state.chat.list(query.get("q", [""])[0][:100])
        elif path.startswith("/api/chat/"):
            value = state.chat.detail(path.removeprefix("/api/chat/"))
        elif path == "/api/models":
            value = state.models()
        elif path == "/api/studio":
            value = state.telemetry()
        elif path == "/api/connect":
            worker = self.server.connect
            gate = worker.gate if worker else None
            internet = self.server.internet.status() if self.server.internet else None
            value = {"enabled": False} if worker is None else {
                "enabled": True, **worker.pilot.snapshot(history_device=query.get("device", [None])[0]),
                "studio_managed": self.server.local_connect is not None,
                "local_origin": worker.origin,
                "remote_origin": internet["origin"] if internet else gate.origin if gate else None,
                "remote_ready": bool(internet["origin"]) if internet else bool(gate and gate.ready(worker.origin)),
                "session_limits": {"browser": MAX_BROWSER_SESSION_SECONDS, "native": MAX_SESSION_SECONDS},
                "peer_online": getattr(gate, "peer_online", None),
                "gateway_enabled": getattr(gate, "enabled", None) if not internet else None,
                "internet_pilot": internet,
            }
        elif path == "/api/connect/report":
            worker = self.server.connect
            if worker is None:
                raise KeyError
            value = worker.pilot.report(query.get("device", [None])[0])
        elif path == "/api/cluster":
            value = {"cluster": None}
            cluster = self._cluster()
            if cluster:
                authority, admin, config = cluster
                snapshot = authority.status(admin, topology=True)
                fields = ("cluster_id", "coordinator", "epoch", "round", "model_version", "checkpoint_status",
                          "workers", "current_work", "last_round", "paused", "stopped", "pending_target",
                          "members", "worker_work", "membership_version")
                value = {"cluster": {field: snapshot[field] for field in fields},
                         "bytes": sum(snapshot["traffic"].values()), "mode": config["mode"]}
        elif path == "/api/artifacts":
            value = self._artifacts()
        else:
            raise KeyError
        self._json(value)

    def _post(self, path: str, data: dict) -> None:
        state = self.server.workspace
        if path == "/api/generate":
            self.server.limit("generation", 20, 60)
            self._generate(data)
            return
        if path == "/api/chat":
            result = {"id": state.chat.create()}
        elif path in ("/api/chat/rename", "/api/chat/delete"):
            chat = key(data["id"])
            with state.lock:
                if state.generating == chat:
                    raise RuntimeError("Wait for generation to stop")
                if path.endswith("/rename"):
                    state.chat.rename(chat, data["title"])
                else:
                    state.chat.delete(chat)
            result = {}
        elif path == "/api/generate/stop":
            with state.lock:
                if state.generating == key(data["id"]):
                    state.cancel.set()
            result = {}
        elif path == "/api/context":
            from indian_ai_lab.tokenizer import ByteBPE

            config, _ = state.configured(key(data["model"]))
            raw = load_json_config(config)
            tokenizer = ByteBPE.load(bounded(state.root, Path(raw["tokenizer_path"])), raw["tokenizer_fingerprint"])
            chat = data.get("id")
            messages = state.chat.detail(key(chat))["messages"] if chat else []
            _, result = prompt_context(tokenizer, raw["model"]["max_sequence_length"], data["prompt"],
                                       data["max_new_tokens"], messages, data.get("mode", "base"))
        elif path == "/api/tokenize":
            from indian_ai_lab.tokenizer import ByteBPE

            config, _ = state.configured(key(data["model"]))
            raw = load_json_config(config)
            tokenizer = ByteBPE.load(bounded(state.root, Path(raw["tokenizer_path"])), raw["tokenizer_fingerprint"])
            if "ids" in data:
                ids = data["ids"]
                if (not isinstance(ids, list) or len(ids) > 4096
                        or any(type(item) is not int or not 0 <= item < tokenizer.identity.vocab_size for item in ids)):
                    raise ValueError("Token IDs exceed the tokenizer vocabulary or request limit")
                result = {"ids": ids, "decoded": tokenizer.decode(ids, skip_special=True)}
            else:
                text = data["text"]
                if not isinstance(text, str) or len(text.encode("utf-8")) > 4096:
                    raise ValueError("Tokenizer input exceeds 4 KiB")
                tokens = tokenizer.encode(text)
                decoded = tokenizer.decode(tokens)
                result = {"ids": tokens, "decoded": decoded, "exact_match": decoded == text}
        elif path == "/api/training/start":
            with state.lock:
                internet = self.server.internet
                if internet and internet.status()["state"] not in {"idle", "failed"}:
                    raise RuntimeError("Stop Internet Pilot before starting local ARJUN training.")
                result = {"id": state.begin_training(data["model"], data["device"], data["steps"],
                                                   data.get("resume"), data.get("source"))}
        elif path == "/api/training/stop":
            state.stop_training()
            result = {}
        elif path.startswith("/api/cluster/"):
            result = self._cluster_control(path.removeprefix("/api/cluster/"), data)
        elif path.startswith("/api/connect/"):
            result = self._connect_control(path.removeprefix("/api/connect/"), data)
        else:
            raise KeyError
        self._json(result)

    def _connect_control(self, operation: str, data: dict) -> dict:
        if operation == "open_local_run":
            self.server.limit("open-local-run", 6, 60)
            return self.server.open_local_connect(data)
        if operation == "close_local_run":
            if set(data) != {"confirm"} or data["confirm"] is not True or self.server.local_connect is None:
                raise ValueError("Confirm closure of an active Studio-managed local coordinator.")
            self.server.close_local_connect()
            return {"closed": True}
        worker = self.server.connect
        if worker is None:
            raise KeyError
        internet = self.server.internet
        pilot = worker.pilot
        if operation == "internet" and set(data) == {"enabled"} and type(data["enabled"]) is bool:
            if internet is None:
                raise ValueError("Launch Studio with the Internet Pilot option first.")
            state = self.server.workspace
            with state.lock:
                if data["enabled"]:
                    if state.generating or (state.job and state.job.process.poll() is None):
                        raise RuntimeError("Finish the local ARJUN job before starting Internet Pilot.")
                    ensure_resources(state.root)
                    internet.start()
                else:
                    internet.shutdown(wait=False)
            return internet.status()
        if operation == "stop_sessions":
            if set(data) != {"confirm"} or data["confirm"] is not True:
                raise ValueError("Confirm before stopping all Connect sessions.")
            with self.server.workspace.lock, pilot.lock:
                if internet:
                    internet.shutdown(wait=False)
                disconnected = pilot.stop_sessions()
            return {"disconnected": disconnected, "internet_pilot": internet.status() if internet else None}
        if operation == "release_slot":
            if set(data) != {"id", "confirm"} or data["confirm"] is not True:
                raise ValueError("Confirm before releasing this worker slot.")
            return pilot.release_slot(data["id"])
        if operation == "cancel" and set(data) == {"id"}:
            with pilot.lock:
                return pilot.invites.cancel(data["id"])
        if operation == "create" or (operation in ("reinvite", "reconnect") and set(data) == {"id"}):
            if data.get("mode") == "native" and pilot.package is None and not (
                pilot.decoder and data.get("audience") == "local"
            ):
                raise ValueError("Start Connect with a verified Windows worker package.")
            with pilot.lock:
                identifier = data.get("id")
                audience = data.get("audience") if operation == "create" else pilot.invites.audience(identifier)
                origin = worker.origin
                if audience == "peer":
                    gate = worker.gate
                    origin = internet.status()["origin"] if internet else gate.origin if gate else None
                    if origin is None or gate is None or origin != gate.origin or not gate.ready(worker.origin):
                        raise ValueError("Start the approved HTTPS route before managing this remote device.")
                if operation == "reconnect":
                    return {**pilot.renew_device(identifier, reconnect=True), "link": origin + "/"}
                if operation == "reinvite":
                    secret = pilot.reinvite_device(identifier)
                else:
                    identifier, secret = pilot.invites.create(data)
            return {"id": identifier, "link": f"{origin}/#invite={secret}"}
        if operation in ("approve", "revoke") and set(data) == {"id"}:
            return worker.pilot.change(data["id"], operation == "approve")
        if operation == "rename" and set(data) == {"id", "name"}:
            return worker.pilot.invites.rename(data["id"], data["name"])
        if operation == "renew" and set(data) == {"id"}:
            return worker.pilot.renew_device(data["id"])
        if operation == "policy" and set(data) == {"id", "duty", "seconds"}:
            return worker.pilot.update_policy(data["id"], data["duty"], data["seconds"])
        if operation == "disconnect" and set(data) == {"id"}:
            return worker.pilot.disconnect_device(data["id"])
        if operation == "pause_device" and set(data) == {"id", "paused"} and type(data["paused"]) is bool:
            return worker.pilot.pause_device(data["id"], data["paused"])
        if operation == "pause_run" and set(data) == {"paused"} and type(data["paused"]) is bool:
            worker.pilot.authority.pause(worker.pilot.keys["admin"], data["paused"])
            return {"paused": data["paused"]}
        if operation == "gateway" and set(data) == {"enabled"} and type(data["enabled"]) is bool:
            from indian_ai_lab.connect.gateway import GatewayLink

            if internet or not isinstance(worker.gate, GatewayLink):
                raise ValueError("Configure a RUDRA Gateway before starting its connection.")
            worker.gate.enabled = data["enabled"]
            if not worker.gate.enabled:
                worker.gate.connected_at = float("-inf")
                worker.pilot.disconnect_audience("peer")
            return {"enabled": worker.gate.enabled}
        raise KeyError

    def _cluster(self) -> tuple | None:
        from indian_ai_lab.distributed.authority import Authority
        from indian_ai_lab.distributed.runner import credentials

        state = self.server.workspace
        selection = state.directory / "cluster.json"
        if not selection.is_file():
            return None
        config = load_json_config(selection)
        if config.get("mode") not in ("local", "private") or not isinstance(config.get("run"), str):
            raise ValueError("The cluster selection requires a supported mode and run directory")
        root = bounded(state.root / "runs", state.root / "runs" / config["run"])
        return Authority(root), credentials(root)["admin"], config

    def _cluster_control(self, operation: str, data: dict) -> dict:
        cluster = self._cluster()
        if cluster is None:
            raise KeyError
        authority, admin, config = cluster
        if operation in ("pause", "resume"):
            authority.pause(admin, operation == "pause")
        elif operation == "stop" and data.get("confirm") is True:
            authority.stop(admin)
        elif operation == "invite" and config["mode"] == "private":
            return {"invitation": authority.invite(admin, data["node"], data["peer"], 600)}
        elif operation == "revoke" and config["mode"] == "private" and data.get("confirm") is True:
            authority.revoke(admin, data["node"])
        elif operation == "transfer" and config["mode"] == "local" and data.get("confirm") is True:
            from indian_ai_lab.distributed.training import integer

            epoch = integer(data["epoch"], 1, 2**63 - 1)
            step = integer(data["round"], 1, 1000)
            if not authority.status(admin)["paused"]:
                raise ValueError("Pause scheduling before confirming the transfer")
            return authority.prepare(admin, data["target"], expected_epoch=epoch, expected_round=step)
        else:
            raise ValueError("Unsupported cluster action or confirmation missing")
        return {}

    def _artifacts(self) -> dict:
        from collections import Counter

        from indian_ai_lab.data_factory.universal import UniversalDataset

        state = self.server.workspace
        approved = []
        for item in state.models():
            if not item["available"]:
                continue
            config, _ = state.configured(item["id"])
            raw = load_json_config(config)
            dataset = bounded(state.root, Path(raw["dataset_path"]))
            manifest = UniversalDataset(dataset, raw["dataset_fingerprint"]).manifest
            counts = Counter()
            for shard in manifest["shards"]:
                counts[f"{shard['purpose']}/{shard['split']}"] += shard["records"]
            approved.append({"id": item["id"], "name": manifest["dataset_id"], "version": manifest["version"],
                             "dataset": raw["dataset_fingerprint"], "tokenizer": raw["tokenizer_fingerprint"],
                             "manifest": "Verified manifest fingerprint", "statistics": counts,
                             "sources": [{key: source[key] for key in ("source_id", "license_id", "purpose", "split")}
                                         for source in manifest["sources"]]})
        reports = {}
        for phase, filename in (("Phase 04", "reports/phase04/phase04_summary.json"),
                                ("Phase 05", "reports/phase05/phase05_summary.json")):
            path = state.root / filename
            if path.is_file() and path.stat().st_size < 64 * 1024:
                data = load_json_config(path)
                reports[phase] = {key: data[key] for key in ("gates", "resources", "test_summary", "model")
                                  if key in data}
        return {"datasets": approved, "reports": reports}

    def _generate(self, data: dict) -> None:
        state = self.server.workspace
        chat = key(data["id"])
        model_id = key(data["model"])
        detail = state.chat.detail(chat)
        prompt = data.get("prompt", "")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt.encode("utf-8")) > 4096:
            raise ValueError("Prompt must contain text and fit within 4 KiB")
        regenerate = data.get("regenerate", False)
        if type(regenerate) is not bool:
            raise ValueError("Invalid regeneration setting")
        if regenerate:
            last_prompt = next((message["text"] for message in reversed(detail["messages"]) if message["role"] == "user"), None)
            if last_prompt != prompt:
                raise ValueError("Regeneration must use the conversation's last prompt")
        options = {"max_new_tokens": data["max_new_tokens"], "temperature": data["temperature"],
                   "top_k": data["top_k"], "seed": data["seed"]}
        if type(options["max_new_tokens"]) is not int or not 1 <= options["max_new_tokens"] <= 128:
            raise ValueError("Maximum new tokens must be between 1 and 128")
        if len(detail["messages"]) >= 200:
            raise ValueError("Conversation message limit reached")

        def emit(kind: str, **values) -> None:
            self.wfile.write(json.dumps({"type": kind, **values}, allow_nan=False).encode("utf-8") + b"\n")
            self.wfile.flush()

        with state.generation(chat, model_id) as (model, tokenizer):
            from indian_ai_lab.training.generation import generate

            prefix, context = prompt_context(tokenizer, model.config.max_sequence_length, prompt,
                                             options["max_new_tokens"], detail["messages"], data.get("mode", "base"),
                                             regenerate)
            if options["max_new_tokens"] > context["output_budget"]:
                raise ValueError("Prompt plus generation would exceed model context length")
            self._headers(200, "application/x-ndjson")
            emit("started", context=context)
            try:
                result = generate(model, tokenizer, prompt, **options, prefix_ids=tuple(prefix), cancelled=state.cancel.is_set,
                                  on_token=lambda token, text: emit("token", token=token, text=text))
                state.chat.append(chat, prompt, model_id, result, regenerate)
                emit("complete", completion=result["completion"], stopped=result["cancelled"],
                     tokens=len(result["token_ids"]))
            except (ValueError, RuntimeError) as exc:
                emit("error", error=str(exc) if isinstance(exc, ValueError) else "Local inference failed")
            except OSError:
                state.cancel.set()


def _matches(actual: object, expected: str) -> bool:
    return isinstance(actual, str) and actual.isascii() and hmac.compare_digest(actual, expected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=get_project_root())
    parser.add_argument("--state-root", type=Path)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--open-browser", action="store_true")
    parser.add_argument("--studio", action="store_true")
    parser.add_argument("--connect-run", help="Dedicated run directory name under runs/")
    parser.add_argument("--connect-port", type=int, default=18766)
    parser.add_argument("--connect-rounds", type=int, default=5, help="Committed round limit for the dedicated FP64 run")
    parser.add_argument("--connect-peer", help="Verified peer host name for approved Tailscale Serve")
    parser.add_argument("--connect-gateway", help="Approved HTTPS origin for the outbound RUDRA Gateway link")
    parser.add_argument("--connect-internet-pilot", action="store_true", help="Enable the temporary browser pilot in Studio")
    parser.add_argument("--connect-dynamic", action="store_true", help="Allow solo and mixed FP64 rounds")
    parser.add_argument("--connect-debug-transformer", action="store_true",
                        help="Use the bounded scratch Transformer with the built-in pilot corpus")
    parser.add_argument("--connect-package", type=Path, help="Verified Windows Connect launcher and sibling manifest")
    parser.add_argument("--connect-inviter", default="TEAM HIND")
    args = parser.parse_args()
    if not 1 <= args.connect_rounds <= 120:
        parser.error("Connect rounds must be between 1 and 120.")
    if args.connect_internet_pilot and (
        not args.connect_run or args.connect_peer or args.connect_gateway or args.connect_package
    ):
        parser.error("Internet Pilot requires a dedicated browser-only Connect run and exclusive gateway route.")
    if args.connect_debug_transformer and (not args.connect_run or args.connect_package or args.connect_peer):
        parser.error("The debug Transformer requires a dedicated Connect run and supports loopback or RUDRA Gateway.")
    state = Workspace(args.project_root, args.state_root)
    control = state.directory / "control.secret"
    from indian_ai_lab.phase04_cli import run_writer

    bootstrap = args.open_browser and os.name == "nt" and sys.stdin.isatty()
    with ExitStack() as stack:
        stack.enter_context(run_writer(state.directory / "service.lock"))
        server = stack.enter_context(Server(state, args.port, bootstrap=bootstrap))
        if args.connect_run:
            from indian_ai_lab.connect.gateway import GatewayLink
            from indian_ai_lab.connect.network import TailscaleIngress
            from indian_ai_lab.connect.service import NativePackage, Pilot, WorkerServer
            from indian_ai_lab.data_factory.config import identifier

            run_name = identifier(args.connect_run)
            root = bounded(state.root / "runs", state.root / "runs" / run_name)
            stack.enter_context(run_writer(root.with_suffix(".connect.lock")))
            if args.connect_peer and args.connect_gateway:
                parser.error("Choose one remote Connect route.")
            gate = TailscaleIngress.discover(args.connect_peer) if args.connect_peer else None
            if args.connect_gateway:
                gate = GatewayLink(args.connect_gateway, os.environ.get("RUDRA_GATEWAY_KEY", ""), run_name)
            package = NativePackage.load(args.connect_package) if args.connect_package else None
            decoder = None
            if args.connect_debug_transformer:
                from indian_ai_lab.connect.decoder import DecoderPilot, debug_config

                if root.exists() and not (root / "authority.sqlite3").is_file():
                    parser.error("Choose a fresh run name or resume an existing debug Transformer ledger.")
                decoder = DecoderPilot(debug_config(
                    state.root, root.with_name(root.name + "_debug_input"), run_name, args.connect_rounds,
                ))
            connect = stack.enter_context(WorkerServer(args.connect_port, gate))
            connect.pilot = Pilot(root, connect.server_port, args.connect_rounds, package=package,
                                  inviter=label(args.connect_inviter, 48), dynamic=args.connect_dynamic, decoder=decoder)
            server.connect = connect
            stack.callback(connect.pilot.close)
            thread = threading.Thread(target=connect.serve_forever, kwargs={"poll_interval": 0.25}, daemon=True)
            thread.start()
            stack.callback(thread.join)
            stack.callback(connect.shutdown)
            if args.connect_internet_pilot:
                from indian_ai_lab.connect.internet import InternetPilot

                server.internet = InternetPilot(state.root, connect)
                stack.callback(server.internet.shutdown)
            if isinstance(gate, GatewayLink):
                relay = threading.Thread(target=gate.run, args=(connect.origin,), daemon=True)
                relay.start()
                stack.callback(relay.join)
                stack.callback(gate.stop.set)
            print(f"RUDRA Connect worker listener at {connect.origin}", flush=True)
            if isinstance(gate, GatewayLink):
                print(f"RUDRA Gateway origin {gate.origin}. Check readiness in Studio.", flush=True)
            elif gate:
                print(f"Approved private invitation origin {gate.origin}. Verify the Serve route before sharing.", flush=True)
        atomic_write_json(control, {"url": server.url, "token": server.control_secret, "pid": os.getpid()})
        print(f"ARJUN Chat and RUDRA Studio at {server.url}", flush=True)
        print(f"Local sign-in key: {server.login_secret}", flush=True)
        if bootstrap:
            print("Use local approval in the browser, then type its six digits here and press Enter.", flush=True)
        if args.open_browser:
            webbrowser.open(server.url + ("/#studio" if args.studio else "/"))
        try:
            server.serve_forever(poll_interval=0.25)
        except KeyboardInterrupt:
            pass
        finally:
            state.cancel.set()
            state.stop_training()
            if state.job is not None and state.job.process.poll() is None:
                print("Waiting for the current training step to commit.", flush=True)
                state.job.process.wait()
            control.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
