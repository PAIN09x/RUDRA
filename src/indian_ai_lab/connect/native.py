"""Foreground Windows launcher runtime for the lightweight HTTPS worker."""

from __future__ import annotations

import csv
import ctypes
import getpass
import http.client
import os
import platform
import secrets
import ssl
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from indian_ai_lab.connect.protocol import JOB_FIELDS, VERSION, Policy, check_token, check_workload
from indian_ai_lab.data_factory.config import canonical, is_hash
from indian_ai_lab.distributed.artifacts import MAX_MESSAGE, decode, verify_generation
from indian_ai_lab.distributed.training import RunConfig, compute


class Rejected(RuntimeError):
    """A bounded response from the authenticated coordinator."""

    def __init__(self, message: str, status: int = 0) -> None:
        super().__init__(message)
        self.status = status


class HTTPSWorker:
    def __init__(self, origin: str, token: str = "") -> None:
        url = urlsplit(origin)
        host = f"[{url.hostname}]" if url.hostname and ":" in url.hostname else url.hostname
        if (not host or url.netloc != host + (f":{url.port}" if url.port else "")
                or url.path or url.query or url.fragment
                or (url.scheme != "https" and (url.scheme, url.hostname) != ("http", "127.0.0.1"))):
            raise ValueError("Use an approved HTTPS coordinator address.")
        self.origin = origin
        self.url = url
        self.token = token
        self.tls = ssl.create_default_context()
        self.tls.minimum_version = ssl.TLSVersion.TLSv1_2

    def call(self, operation: str, payload: dict) -> dict:
        return decode(self.request(operation, canonical(payload), "application/json"))

    def request(self, operation: str, payload: bytes, mime: str) -> bytes:
        headers = {"Content-Type": mime, "Origin": self.origin}
        if self.token:
            headers["Authorization"] = "Bearer " + self.token
        if self.url.scheme == "https":
            connection = http.client.HTTPSConnection(self.url.hostname, self.url.port, timeout=4, context=self.tls)
        else:
            connection = http.client.HTTPConnection(self.url.hostname, self.url.port, timeout=4)
        try:
            connection.request("POST", f"/api/v{VERSION}/{operation}", body=payload, headers=headers)
            reply = connection.getresponse()
            body = reply.read(MAX_MESSAGE + 1)
            if len(body) > MAX_MESSAGE:
                raise ValueError("Connect response exceeds the request bound.")
            if reply.status != 200:
                raise Rejected(str(decode(body).get("error", "Coordinator request rejected."))[:200], reply.status)
            return body
        finally:
            connection.close()


def _parse_pair(value: str) -> tuple[str, str]:
    url = urlsplit(value.strip())
    fragment = parse_qs(url.fragment, max_num_fields=1)
    if set(fragment) != {"pair"} or url.path != "/" or url.query:
        raise ValueError("Paste the pairing code from the approved invitation.")
    return f"{url.scheme}://{url.netloc}", check_token(fragment["pair"][0])


def _check_memory() -> dict:
    if sys.platform != "win32":
        return {}

    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [
            (field, ctypes.c_uint64)
            for field in ("total", "available", "page_total", "page_available", "virtual_total",
                          "virtual_available", "extended_available")
        ]

    memory = MemoryStatus()
    memory.length = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)) or memory.available < 256 * 1024**2:
        raise Rejected("The worker needs at least 256 MiB of available system memory.")
    return {"ram_total_mib": memory.total // 1024**2, "ram_available_mib": memory.available // 1024**2}


def _cpu_times() -> tuple[int, int] | None:
    if sys.platform != "win32":
        return None
    idle, kernel, user = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()
    if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
        return None
    return idle.value, kernel.value + user.value


def _gpu_sample() -> dict:
    if sys.platform != "win32":
        return {}
    system = Path(os.environ.get("SystemRoot", ""))
    nvidia = system / "System32" / "nvidia-smi.exe"
    if not system.is_absolute() or not nvidia.is_file():
        return {}
    fields = ("gpu_percent", "vram_total_mib", "vram_used_mib", "vram_available_mib", "gpu_temperature_c")
    try:
        result = subprocess.run([nvidia, "-i", "0", "--format=csv,noheader,nounits",
            "--query-gpu=name,utilization.gpu,memory.total,memory.used,memory.free,temperature.gpu"],
            check=True, timeout=1.5, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            encoding="utf-8", errors="replace", creationflags=subprocess.CREATE_NO_WINDOW)
        name, *values = next(csv.reader(result.stdout.splitlines(), skipinitialspace=True))
        return {"gpu_model": name[:96], **{field: int(value) for field, value in zip(fields, values, strict=True)
                                          if value.strip().isdigit()}}
    except (OSError, subprocess.SubprocessError, StopIteration, ValueError):
        return {}


def run_session(transport, policy: Policy, controls, report=print, *, share_hardware: bool = False,
                share_hostname: bool = False, policy_version: int | None = None,
                policy_consent: bool = False) -> str:
    """Run one explicitly authorized session with a bounded workload and timeout."""
    nonce = secrets.token_hex(32)

    def call(operation: str, payload: dict) -> dict:
        return transport.call("worker/" + operation, {"nonce": nonce, "payload": payload})

    deadline = time.monotonic() + policy.seconds
    memory = _check_memory()
    details = {}
    last_cpu = None
    if share_hardware:
        details = {**memory, "logical_cpus": os.cpu_count() or 1,
                   "cpu_model": (os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor())[:96]}
        if share_hostname:
            details["hostname"] = platform.node()[:96]
        details = {field: value for field, value in details.items() if value}
        last_cpu = _cpu_times()
    gpu = _gpu_sample() if share_hardware else {}
    last_gpu = time.monotonic()
    try:
        sent = time.monotonic()
        request = {"mode": "native", "consent": True, **asdict(policy)}
        if details:
            request["telemetry"] = {**details, **gpu}
        if policy_version is not None:
            request.update(policy_version=policy_version, policy_consent=policy_consent)
        registration = call("start", request)
        config = check_workload(registration["config"])
        rtt = round((time.monotonic() - sent) * 1000)
        last_status = 0.0
        pending_round = 0
        while time.monotonic() < deadline:
            if command := controls(0):
                return command
            memory = _check_memory()
            if share_hardware and time.monotonic() - last_status > 2:
                cpu = _cpu_times()
                system = {}
                if last_cpu and cpu and cpu[1] > last_cpu[1]:
                    busy = 100 * (1 - (cpu[0] - last_cpu[0]) / (cpu[1] - last_cpu[1]))
                    system["cpu_percent"] = round(max(0, min(100, busy)))
                last_cpu = cpu
                if time.monotonic() - last_gpu > 5:
                    gpu = _gpu_sample()
                    last_gpu = time.monotonic()
                sent = time.monotonic()
                state = call("status", {**details, **memory, **system, **gpu, "rtt_ms": rtt})
                last_status = time.monotonic()
                rtt = round((last_status - sent) * 1000)
                if pending_round and state["round"] >= pending_round:
                    report(f"Round {pending_round} committed by the coordinator.")
                    pending_round = 0
            assignment = call("claim", {})
            if assignment.get("finished"):
                return "finished"
            if (job := assignment["job"]) is None:
                if command := controls(0.35):
                    return command
                continue
            if (job["epoch"] != registration["epoch"] or job["version"] != job["round"] - 1
                    or (job["start"], job["count"]) != config.ranges(job["round"])[job["slot"]]):
                raise ValueError("Coordinator assignment is incompatible.")
            reference = {field: job[field] for field in JOB_FIELDS}
            raw = call("model", reference)["checkpoint"].encode("utf-8")
            checkpoint = verify_generation(raw, config, job["version"], job["checkpoint_sha256"],
                                           job["checkpoint_bytes"])
            if command := controls(0):
                return command
            started = time.perf_counter_ns()
            gradients, loss = compute(config, checkpoint["state"]["parameters"], job["start"], job["count"])
            ended = time.perf_counter_ns()
            if command := controls(0):
                return command
            result = {**reference, "gradient_sum": gradients, "loss_sum": loss, "names": list(config.names),
                      "count": job["count"], "start_ns": started, "end_ns": ended}
            try:
                receipt = call("submit", result)
            except (OSError, http.client.HTTPException, Rejected) as exc:
                if isinstance(exc, Rejected) and exc.status not in {429, 503}:
                    raise
                if time.monotonic() >= deadline:
                    return "timeout"
                if command := controls(0):
                    return command
                receipt = call("submit", result)
            if not is_hash(receipt.get("update_id")) or type(receipt.get("duplicate")) is not bool:
                raise ValueError("Coordinator acknowledgement is invalid.")
            pending_round = job["round"]
            report(f"Round {job['round']}: {job['count']} samples acknowledged. CPU {(ended - started) / 1e6:.2f} ms.")
            rest = max(0.2, (ended - started) / 1e9 * (100 / policy.duty - 1))
            if command := controls(min(rest, max(0, deadline - time.monotonic()))):
                return command
        return "timeout"
    finally:
        try:
            call("stop", {})
        except (OSError, Rejected, ValueError, http.client.HTTPException):
            pass


def _windows_controls(seconds: float) -> str:
    import msvcrt

    until = time.monotonic() + seconds
    while True:
        while msvcrt.kbhit():
            key = msvcrt.getwch().lower()
            if key in ("p", "q"):
                return "paused" if key == "p" else "quit"
            if key in ("\x00", "\xe0"):
                msvcrt.getwch()
        if time.monotonic() >= until:
            return ""
        time.sleep(min(0.03, max(0, until - time.monotonic())))


def main() -> int:
    if sys.argv[1:] == ["--self-test"]:
        config = RunConfig("rudra_connect", "self_test", "linear_fp64", 1)
        gradient, loss = compute(config, [0.1, -0.08], 0, 8192)
        print(canonical({"python": sys.version.split()[0], "gradient_sum": gradient, "loss_sum": loss}).decode())
        return 0
    if sys.platform != "win32" or not sys.stdin.isatty():
        return 2
    print("TEAM HIND | RUDRA Connect for Windows x64\n", flush=True)
    try:
        origin, code = _parse_pair(getpass.getpass("Paste the pairing code from RUDRA Connect and press Enter: "))
        transport = HTTPSWorker(origin)
        if input(f"Pair with {origin}? [y/N] ").lower() != "y":
            return 0
        credential = secrets.token_hex(32)
        enrolled = transport.call("activate", {"code": code, "worker": credential})
        del code
        transport.token = credential
        print(f"Paired as {enrolled['label']}. CPU workers use one compute thread.", flush=True)
        share_hardware = input("Share device-wide CPU, RAM and GPU readings with the coordinator? [y/N] ").lower() == "y"
        share_hostname = share_hardware and input("Also share your Windows hostname? [y/N] ").lower() == "y"
        while True:
            try:
                authorized = transport.call("worker/policy", {"nonce": secrets.token_hex(32), "payload": {}})
            except Rejected as error:
                if error.status not in {400, 404}:
                    raise
                authorized = enrolled
            offer = authorized.get("offered_policy")
            accepted = bool(offer and input(f"Approve an increase to {offer['seconds']} seconds and a "
                                           f"{offer['duty']}% scheduling target? [y/N] ").lower() == "y")
            limits = offer if accepted else authorized
            maximum = Policy(limits["duty"], limits["seconds"])
            print("Scheduling target controls rest intervals. Actual CPU use varies.", flush=True)
            duty = int(input(f"Scheduling target (10–{maximum.duty}, Enter for maximum): ") or maximum.duty)
            seconds = int(input(f"Session duration in seconds (30–{maximum.seconds}, Enter for maximum): ")
                          or maximum.seconds)
            try:
                policy = Policy(duty, seconds)
                if policy.duty > maximum.duty or policy.seconds > maximum.seconds:
                    raise ValueError
            except ValueError:
                print("Choose values within the approved limits.", flush=True)
                continue
            if input("Contribute to lightweight training now? [y/N] ").lower() != "y":
                return 0
            print("Connected when the coordinator accepts your session. Press P to pause or Q to disconnect.", flush=True)
            try:
                relative = run_session(transport, policy, _windows_controls,
                                       lambda message: print(message, flush=True), share_hardware=share_hardware,
                                       share_hostname=share_hostname, policy_version=authorized.get("policy_version"),
                                       policy_consent=accepted)
            except ssl.SSLCertVerificationError:
                raise
            except (OSError, Rejected, http.client.HTTPException) as error:
                print(str(error) if isinstance(error, Rejected) else "The coordinator is unreachable.", flush=True)
                relative = "reconnect"
            if relative in ("finished", "quit"):
                print("Pilot complete." if relative == "finished" else "Disconnected.", flush=True)
                input("Press Enter to close.")
                return 0
            print("Session ended: " + relative + ".", flush=True)
    except ssl.SSLCertVerificationError:
        print("HTTPS rejected the coordinator certificate or name.", flush=True)
    except (ValueError, OSError, Rejected, PermissionError, http.client.HTTPException) as error:
        print(str(error) if isinstance(error, Rejected) else "Pairing or training stopped. Check the approved invitation.",
              flush=True)
    except (KeyboardInterrupt, EOFError):
        return 0
    input("Press Enter to close.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
