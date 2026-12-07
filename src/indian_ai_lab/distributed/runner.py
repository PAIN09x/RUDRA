"""Foreground process supervision, founder console and controlled experiments."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psutil

from indian_ai_lab.distributed.artifacts import decode, read
from indian_ai_lab.distributed.authority import HOSTS, WORKERS, Authority, Conflict
from indian_ai_lab.distributed.process import (
    MIB,
    MIN_AVAILABLE,
    TORCH_PREFLIGHT,
    ResourcePause,
    check_memory,
    request,
)
from indian_ai_lab.distributed.training import RunConfig, compute, optimizer_step, reference
from indian_ai_lab.utils.validation import atomic_write_json

MAX_TREE_RSS = 1400 * MIB


def credentials(root: Path) -> dict[str, str]:
    return decode(read(root / "local_credentials.json"))


def resource_snapshot() -> dict[str, Any]:
    parent = psutil.Process()
    rss = 0
    for process in (parent, *parent.children(recursive=True)):
        try:
            rss += process.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    gpu = None
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
            gpu = {"free_mib": round(memory.free / MIB, 2), "used_mib": round(memory.used / MIB, 2)}
        finally:
            pynvml.nvmlShutdown()
    except (ImportError, OSError, RuntimeError):
        pass
    except pynvml.NVMLError:
        pass
    return {"tree_rss_mib": round(rss / MIB, 2), "available_ram_mib": round(psutil.virtual_memory().available / MIB, 2),
            "gpu": gpu}


def console_line(state: dict[str, Any], resource: dict[str, Any]) -> str:
    active = ",".join(f"{w['node']}#{w['pid']}[{w['device']},{'up' if w['connected'] else 'down'}]" for w in state["workers"])
    work = state["current_work"]
    loss = state["last_round"]["loss"] if state["last_round"] else None
    traffic = sum(state["traffic"].values())
    event = state["last_event"]["kind"] if state["last_event"] else "none"
    return (
        f"RUDRA {state['cluster_id']} {state['coordinator']} epoch={state['epoch']} "
        f"round={state['round']} version={state['model_version']} workers={active or 'connecting'} "
        f"work={work['completed']}/{work['assigned']} loss={loss} checkpoint={state['checkpoint_status']} "
        f"traffic={traffic}B tree={resource['tree_rss_mib']:.1f}MiB "
        f"free={resource['available_ram_mib']:.1f}MiB gpu={resource['gpu']} event={event}"
    )


class ProcessGroup:
    def __init__(self, root: Path, config: RunConfig, *, visible: bool = True) -> None:
        check_memory(MIN_AVAILABLE, MAX_TREE_RSS)
        self.authority, self.keys = Authority.create(root, config)
        self.root = self.authority.root
        self.config = config
        self.children: list[subprocess.Popen] = []
        self.processes: list[dict[str, Any]] = []
        self.samples: list[dict[str, Any]] = []
        self.lines: list[str] = []
        self.visible = visible
        self._last_status: tuple[Any, ...] = ()
        self._restarts: dict[str, int] = {}

    def __enter__(self) -> ProcessGroup:
        return self

    def __exit__(self, *_: Any) -> None:
        try:
            self.authority.stop(self.keys["admin"])
        except sqlite3.Error:
            pass
        deadline = time.monotonic() + 4
        for child in self.children:
            try:
                child.wait(timeout=max(0.01, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                self.terminate(child)
        for record, child in zip(self.processes, self.children, strict=True):
            record["exit_code"] = child.returncode
        if self.lines:
            (self.root / "terminal_capture.txt").write_text("\n".join(self.lines) + "\n", encoding="utf-8")

    def launch(self, role: str, node: str, *options: str) -> subprocess.Popen:
        if role == "worker" and self.config.task == "torch_mlp_fp32":
            check_memory(TORCH_PREFLIGHT, MAX_TREE_RSS)
        directory = self.root / ("hosts" if role == "host" else "workers") / node
        directory.mkdir(parents=True, exist_ok=True)
        environment = {**os.environ, "RUDRA_SHARED_NODE_TOKEN": self.keys[node], "OMP_NUM_THREADS": "1",
                       "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
        child = subprocess.Popen([sys.executable, "-m", "indian_ai_lab.distributed.process", role,
                                  str(self.root), node, "--task", self.config.task, *options],
                                 cwd=directory, env=environment, stdin=subprocess.DEVNULL)
        self.children.append(child)
        self.processes.append({"role": role, "node": node, "launcher_pid": child.pid,
                               "work_directory": directory.relative_to(self.root).as_posix()})
        return child

    @staticmethod
    def terminate(child: subprocess.Popen) -> list[int]:
        """Terminate the interpreter as well as the Windows virtualenv launcher."""
        if child.poll() is not None:
            return []
        try:
            descendants = psutil.Process(child.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            descendants = []
        for process in reversed(descendants):
            try:
                process.terminate()
            except psutil.NoSuchProcess:
                pass
        try:
            child.terminate()
        except ProcessLookupError:
            pass
        _, remaining = psutil.wait_procs(descendants, timeout=3)
        if remaining:
            raise RuntimeError("A managed interpreter did not terminate")
        child.wait(timeout=5)
        return [child.pid, *(process.pid for process in descendants)]

    def status(self, *, full: bool = False) -> dict[str, Any]:
        return self.authority.status(self.keys["admin"], full=full)

    def restart(self, role: str, node: str, child: subprocess.Popen, *options: str) -> subprocess.Popen:
        exit_code = child.poll()
        if exit_code is None:
            return child
        if exit_code == 3:
            raise ResourcePause("A managed process paused for RAM or unavailable authority")
        count = self._restarts.get(node, 0)
        if count >= 2:
            raise RuntimeError("Local process restart budget exhausted")
        self._restarts[node] = count + 1
        self.authority.record_restart(self.keys["admin"], node, exit_code)
        return self.launch(role, node, *options)

    def observe(self, state: dict[str, Any]) -> None:
        resource = resource_snapshot()
        self.samples.append(resource)
        if resource["tree_rss_mib"] > MAX_TREE_RSS / MIB or resource["available_ram_mib"] < MIN_AVAILABLE / MIB:
            raise ResourcePause(f"Local RAM budget reached ({resource['tree_rss_mib']:.1f} MiB process tree, "
                                f"{resource['available_ram_mib']:.1f} MiB available)")
        marker = (state["epoch"], state["round"], (state["last_event"] or {}).get("sequence"),
                  *(w["pid"] for w in state["workers"]))
        if marker != self._last_status:
            self._last_status = marker
            line = console_line(state, resource)
            self.lines.append(line)
            if self.visible:
                print(line, flush=True)

    def wait(self, condition: Callable[[dict[str, Any]], bool], timeout: float = 20) -> dict[str, Any]:
        until = time.monotonic() + timeout
        while time.monotonic() < until:
            state = self.status()
            self.observe(state)
            if condition(state):
                return state
            time.sleep(0.035)
        raise TimeoutError("Shared training failed to reach the requested boundary")

    def measurements(self) -> dict[str, Any]:
        return {"peak_tree_rss_mib": max((item["tree_rss_mib"] for item in self.samples), default=0),
                "minimum_available_ram_mib": min((item["available_ram_mib"] for item in self.samples), default=0),
                "gpu_observations": [self.samples[0]["gpu"], self.samples[-1]["gpu"]] if self.samples else []}


def _transfer(group: ProcessGroup, target: str, halt_at: int, trigger: str,
              *, stop_source: subprocess.Popen | None = None) -> dict[str, Any]:
    start = time.perf_counter()
    prior_port = decode(read(group.root / "endpoint.json"))["port"]
    manifest = group.authority.prepare(group.keys["admin"], target, trigger=trigger)
    if stop_source is not None:
        group.terminate(stop_source)
    new_host = group.launch("host", target, "--halt-at", str(halt_at))
    group.wait(lambda state: state["epoch"] == manifest["epoch"] + 1 and state["coordinator"] == target)
    group.wait(lambda _: _endpoint_epoch(group.root) == manifest["epoch"] + 1)
    transfer_seconds = time.perf_counter() - start
    # The old endpoint must reject a valid worker credential after promotion.
    try:
        request(prior_port, WORKERS[0], group.keys[WORKERS[0]], "status", {})
    except (Conflict, OSError):
        pass
    else:
        raise RuntimeError("Previous coordinator served a worker after promotion")
    stale = group.launch("host", manifest["source"])
    if stale.wait(timeout=40) != 1 or new_host.poll() is not None:
        raise RuntimeError("Stale coordinator restart was not fenced")
    checkpoint_bytes = group.status(full=True).get("generation_bytes", manifest["checkpoint_bytes"]) if stop_source else manifest["checkpoint_bytes"]
    return {"source": manifest["source"], "target": target, "round": manifest["committed_round"],
            "new_epoch": manifest["epoch"] + 1, "seconds": transfer_seconds,
            "checkpoint_bytes": checkpoint_bytes, "trigger": trigger, "stale_restart_rejected": True}


def _endpoint_epoch(root: Path) -> int:
    try:
        return decode(read(root / "endpoint.json"))["epoch"]
    except FileNotFoundError:
        return 0


def run_shared(root: Path, config: RunConfig, *, migrate: bool = False, visible: bool = True) -> dict[str, Any]:
    if migrate and config.rounds != 30:
        raise ValueError("The controlled transfer experiment uses exactly 30 committed rounds")
    transfers = []
    start = time.perf_counter()
    with ProcessGroup(root, config, visible=visible) as group:
        host = group.launch("host", HOSTS[0], "--halt-at", str(10 if migrate else config.rounds))
        group.wait(lambda _: _endpoint_epoch(group.root) == 1)
        if config.task == "torch_mlp_fp32":
            for step in range(1, config.rounds + 1):
                for node in WORKERS:
                    child = group.launch("worker", node, "--one-job")
                    group.wait(lambda _, child=child: child.poll() is not None, timeout=25)
                    if child.returncode == 3:
                        raise ResourcePause("PyTorch worker reached its local RAM budget")
                    if child.returncode != 0:
                        raise RuntimeError("PyTorch worker failed")
                group.wait(lambda state, step=step: state["round"] == step)
        else:
            workers = [group.launch("worker", node, *(("--replay",) if migrate and index == 0 else ()))
                       for index, node in enumerate(WORKERS)]
            if migrate:
                group.wait(lambda state: state["round"] == 10)
                transfers.append(_transfer(group, HOSTS[1], 20, "planned"))
                group.wait(lambda state: state["round"] == 20)
                transfers.append(_transfer(group, HOSTS[0], 30, "simulated_thermal_warning"))
                group.wait(lambda state: state["round"] == config.rounds)
            else:
                until = time.monotonic() + 120
                active_target = None
                while time.monotonic() < until:
                    state = group.status()
                    group.observe(state)
                    if state["round"] == config.rounds or state["stopped"]:
                        break
                    if (target := state["pending_target"]) is not None and state["paused"] and (
                        active_target != (target, state["epoch"])
                    ):
                        active_target = (target, state["epoch"])
                        host = group.launch("host", target, "--halt-at", str(config.rounds))
                    if state["paused"]:
                        if host.poll() is not None:
                            raise RuntimeError("Run paused before a verified continuation was available")
                    else:
                        host = group.restart("host", state["coordinator"], host, "--halt-at", str(config.rounds))
                        workers = [group.restart("worker", node, worker) for node, worker in zip(WORKERS, workers, strict=True)]
                    time.sleep(0.035)
                else:
                    raise TimeoutError("Shared run exceeded the foreground deadline")
        final = group.status(full=True)
    if final["round"] != config.rounds and not final["stopped"]:
        raise RuntimeError("Run ended without all expected committed rounds")
    actual_overlaps = sum(max(update["result"]["start_ns"] for update in row["updates"])
                          < min(update["result"]["end_ns"] for update in row["updates"])
                          for row in final["rounds"])
    return {
        **final, "duration_seconds": time.perf_counter() - start, "transfers": transfers,
        "processes": group.processes, "resources": group.measurements(),
        "overlapping_compute_rounds": actual_overlaps, "worker_mode": "sequential_cpu" if config.task == "torch_mlp_fp32"
        else "independent_concurrent_processes",
    }


def _difference(first: list[float], second: list[float]) -> float:
    return max((abs(a - b) for a, b in zip(first, second, strict=True)), default=0)


def _next(config: RunConfig, state: dict[str, Any]) -> dict[str, Any]:
    runs = config.ranges(state["step"] + 1)
    count = sum(length for _, length in runs)
    gradient, _ = compute(config, state["parameters"], runs[0][0], count)
    return optimizer_step(state, [value / count for value in gradient], count)


def compare(config: RunConfig, shared: dict[str, Any]) -> dict[str, Any]:
    if config.task == "torch_mlp_fp32":
        check_memory(TORCH_PREFLIGHT, MAX_TREE_RSS)
        import torch

        torch.set_num_threads(1)
    expected, gradients = reference(config)
    state = shared["state"]
    actual = [row["gradient"] for row in shared["rounds"]]
    tolerance = 2e-7 if config.task == "torch_mlp_fp32" else 1e-12
    validation = compute(config, state["parameters"], 1_000_000, 64)[1] / 64
    reference_loss = compute(config, expected["parameters"], 1_000_000, 64)[1] / 64
    prepared = _next(config, state)
    expected_next = _next(config, expected)
    result = {
        "tolerance": tolerance, "bitwise_equal": state == expected,
        "gradient_max_difference": max(_difference(a, b) for a, b in zip(actual, gradients, strict=True)),
        "parameter_max_difference": _difference(state["parameters"], expected["parameters"]),
        "optimizer_max_difference": _difference(state["momentum"], expected["momentum"]),
        "scheduler_equal": state["next_learning_rate"] == expected["next_learning_rate"] and state["step"] == expected["step"],
        "dataset_coverage_equal": all(row["count"] == sum(count for _, count in config.ranges(row["round"]))
                                      for row in shared["rounds"]) and state["cursor"] == expected["cursor"],
        "validation_loss": validation, "reference_validation_loss": reference_loss,
        "next_parameter_max_difference": _difference(prepared["parameters"], expected_next["parameters"]),
    }
    result["numerically_equivalent"] = (
        all(value <= tolerance for key, value in result.items() if key.endswith("_difference"))
        and abs(validation - reference_loss) <= tolerance and result["scheduler_equal"] and result["dataset_coverage_equal"]
    )
    return result


def recovery_demo(root: Path, *, visible: bool = False) -> dict[str, Any]:
    with ProcessGroup(root, RunConfig("rudra_local", "recovery_fixture", "linear_fp64", 2), visible=visible) as group:
        first = group.launch("host", "host_a", "--crash", "before_commit")
        group.wait(lambda _: _endpoint_epoch(group.root) == 1)
        killed = group.launch("worker", "worker_a", "--delay", "4")
        group.wait(lambda state: state["current_work"]["assigned"] == 1)
        worker_pid = next(row["pid"] for row in group.status()["workers"] if row["node"] == "worker_a")
        terminated = group.terminate(killed)
        if worker_pid not in terminated or psutil.pid_exists(worker_pid):
            raise RuntimeError("The assigned worker interpreter survived termination")
        group.restart("worker", "worker_a", killed, "--replay")
        # Observe the replay while only one slot has contributed. Starting the
        # second worker first can trigger the injected crash before the retry.
        group.wait(lambda state: (state["last_event"] or {}).get("kind") == "duplicate_acknowledged")
        group.launch("worker", "worker_b")
        group.wait(lambda _: first.poll() is not None)
        if first.returncode != 71 or group.status()["round"] != 0:
            raise RuntimeError("Precommit crash advanced the ledger")
        second = group.restart("host", "host_a", first, "--crash", "after_commit")
        group.wait(lambda _: second.poll() is not None)
        if second.returncode != 72 or group.status()["round"] != 1:
            raise RuntimeError("Postcommit crash failed to preserve the ledger")
        group.restart("host", "host_a", second)
        group.wait(lambda state: state["round"] == 2)
        state = group.status(full=True)
    events = [event["kind"] for event in state["events"]]
    return {
        "committed_rounds": [item["round"] for item in state["rounds"]],
        "committed_updates": sum(len(item["updates"]) for item in state["rounds"]),
        "worker_terminated": killed.returncode is not None, "lease_reissued": "lease_reissued" in events,
        "terminated_worker_pid": worker_pid,
        "duplicate_acknowledged": "duplicate_acknowledged" in events, "crash_exit_codes": [first.returncode, second.returncode],
        "processes": group.processes, "events": state["events"], "resources": group.measurements(),
    }


def demo(output: Path, *, visible: bool = True) -> dict[str, Any]:
    output.mkdir(parents=True, exist_ok=False)
    continuous = run_shared(output / "continuous", RunConfig("rudra_local", "continuous", "linear_fp64", 30), visible=visible)
    migrated = run_shared(output / "migrated", RunConfig("rudra_local", "migrated", "linear_fp64", 30),
                          migrate=True, visible=visible)
    control = compare(RunConfig("rudra_local", "continuous", "linear_fp64", 30), continuous)
    migrated_control = compare(RunConfig("rudra_local", "migrated", "linear_fp64", 30), migrated)
    recovery = recovery_demo(output / "recovery", visible=visible)
    result = {
        "continuous": continuous, "migrated": migrated, "reference": control, "migrated_reference": migrated_control,
        "recovery": recovery, "migration_bitwise_equal": continuous["state"] == migrated["state"],
        "migration_gradient_equal": [row["gradient"] for row in continuous["rounds"]]
        == [row["gradient"] for row in migrated["rounds"]],
    }
    try:
        torch_run = run_shared(output / "torch_cpu", RunConfig("rudra_local", "torch_cpu", "torch_mlp_fp32", 3), visible=visible)
        torch_reference = compare(RunConfig("rudra_local", "torch_cpu", "torch_mlp_fp32", 3), torch_run)
        result["pytorch"] = {"status": "PASS" if torch_reference["numerically_equivalent"] else "FAIL",
                             "run": torch_run, "comparison": torch_reference}
    except ResourcePause as exc:
        result["pytorch"] = {"status": "BLOCKED", "reason": str(exc)}
    atomic_write_json(output / "demo.json", result)
    return result
