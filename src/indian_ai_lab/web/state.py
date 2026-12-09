"""Local chat persistence and allowlisted access to RUDRA artifacts."""

from __future__ import annotations

import json
import os
import platform
import re
import secrets
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil

from indian_ai_lab.hardware.memory_budget import ResourceBudget, check_resource_budget
from indian_ai_lab.utils.validation import atomic_write_json, load_json_config

KEY = re.compile(r"[a-zA-Z0-9_-]{1,80}\Z")
DEFAULT_MODELS = {
    "phase04_cpu": {"run": "phase04_cpu_full", "generation": "step_000024"},
    "phase04_cuda": {"run": "phase04_cuda_full", "generation": "step_000024"},
}
MODEL_IDLE_SECONDS = 60


def prompt_context(tokenizer, limit: int, prompt: str, output: int, messages: list[dict], mode: str,
                   regenerate: bool = False) -> tuple[list[int], dict]:
    if mode not in ("base", "history") or type(output) is not int or not 1 <= output <= 128:
        raise ValueError("Choose a supported context mode and between 1 and 128 output tokens")
    if not isinstance(prompt, str) or len(prompt.encode("utf-8")) > 4096:
        raise ValueError("Prompt must fit within 4 KiB")
    prompt_tokens = len(tokenizer.encode(prompt, bos=True))
    prefix: list[int] = []
    turns: list[list[str]] = []
    if mode == "history":
        for message in messages:
            if message["role"] == "user":
                turns.append([message["text"], ""])
            elif turns:
                turns[-1][1] = message["text"]
        if regenerate and turns:
            turns.pop()
    included = 0
    for user, model in reversed(turns):
        tokens = tokenizer.encode(f"User\n{user}\nModel\n{model}\n\n")
        if prompt_tokens + len(prefix) + len(tokens) + output > limit:
            break
        prefix = tokens + prefix
        included += 1
    return prefix, {"mode": mode, "limit": limit, "prompt_tokens": prompt_tokens,
                    "history_tokens": len(prefix), "truncated_turns": len(turns) - included,
                    "output_budget": max(0, limit - prompt_tokens - len(prefix))}


def label(value: Any, maximum: int) -> str:
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= maximum or "\0" in value:
        raise ValueError("Text field is empty or exceeds its limit")
    return value.strip()


def key(value: Any) -> str:
    if not isinstance(value, str) or not KEY.fullmatch(value):
        raise ValueError("Invalid identifier")
    return value


def bounded(root: Path, path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError("Artifact is outside the approved directory")
    return resolved


def ensure_resources(root: Path, *, extra_ram_mib: int = 0) -> None:
    snapshot = {"system_ram_available_mb": psutil.virtual_memory().available / 1024**2 - extra_ram_mib,
                "disk_free_mb": psutil.disk_usage(str(root)).free / 1024**2}
    check_resource_budget(snapshot, ResourceBudget(), "cpu")


class ChatStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        with self.connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS chats (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, updated INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS messages (
                    seq INTEGER PRIMARY KEY, chat TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('user','model')), text TEXT NOT NULL, meta TEXT
                );
                CREATE INDEX IF NOT EXISTS messages_chat ON messages(chat, seq);
            """)

    @contextmanager
    def connection(self):
        conn = sqlite3.connect(self.path, timeout=3)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys=ON")
            with conn:
                yield conn
        finally:
            conn.close()

    def list(self, search: str = "") -> list[dict]:
        search = search.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pattern = f"%{search}%"
        with self.connection() as conn:
            return [dict(row) for row in conn.execute(r"""
                SELECT * FROM chats WHERE title LIKE ? ESCAPE '\' OR EXISTS (
                    SELECT 1 FROM messages WHERE chat=chats.id AND text LIKE ? ESCAPE '\'
                ) ORDER BY updated DESC LIMIT 100
            """, (pattern, pattern))]

    def create(self) -> str:
        chat = secrets.token_hex(12)
        with self.connection() as conn:
            if conn.execute("SELECT count(*) FROM chats").fetchone()[0] >= 1000:
                raise ValueError("Conversation limit reached")
            conn.execute("INSERT INTO chats VALUES (?, 'New conversation', ?)", (chat, time.time_ns()))
        return chat

    @staticmethod
    def _exists(conn, chat: str) -> None:
        if conn.execute("SELECT 1 FROM chats WHERE id=?", (key(chat),)).fetchone() is None:
            raise KeyError("Conversation unavailable")

    def detail(self, chat: str) -> dict:
        with self.connection() as conn:
            self._exists(conn, chat)
            info = dict(conn.execute("SELECT * FROM chats WHERE id=?", (chat,)).fetchone())
            rows = conn.execute("SELECT role, text, meta FROM messages WHERE chat=? ORDER BY seq", (chat,))
            return {**info, "messages": [{**dict(row), "meta": json.loads(row["meta"]) if row["meta"] else None}
                                         for row in rows]}

    def rename(self, chat: str, title: str) -> None:
        with self.connection() as conn:
            self._exists(conn, chat)
            conn.execute("UPDATE chats SET title=? WHERE id=?", (label(title, 100), chat))

    def delete(self, chat: str) -> None:
        with self.connection() as conn:
            self._exists(conn, chat)
            conn.execute("DELETE FROM chats WHERE id=?", (chat,))

    def append(self, chat: str, prompt: str, model: str, response: dict, regenerate: bool) -> None:
        with self.connection() as conn:
            self._exists(conn, chat)
            size = conn.execute("SELECT count(*) FROM messages WHERE chat=?", (chat,)).fetchone()[0]
            if size >= 200:
                raise ValueError("Conversation message limit reached")
            if not regenerate:
                conn.execute("INSERT INTO messages(chat, role, text) VALUES (?, 'user', ?)", (chat, prompt))
            completion = response["completion"]
            meta = {name: response[name] for name in ("token_ids", "cancelled", "stopped_at_eos")}
            conn.execute("INSERT INTO messages(chat, role, text, meta) VALUES (?, 'model', ?, ?)",
                         (chat, completion, json.dumps({**meta, "model": model}, allow_nan=False)))
            conn.execute("""UPDATE chats SET updated=?, title=CASE WHEN title='New conversation'
                            THEN ? ELSE title END WHERE id=?""", (time.time_ns(), prompt[:60], chat))


@dataclass
class Job:
    identifier: str
    process: subprocess.Popen
    stop_path: Path
    log_path: Path


class Workspace:
    def __init__(self, root: Path, state_root: Path | None = None) -> None:
        self.root = root.resolve()
        self.directory = bounded(self.root / "runs", state_root or self.root / "runs" / "arjun_web")
        self.directory.mkdir(parents=True, exist_ok=True)
        self.chat = ChatStore(self.directory / "conversations.sqlite3")
        config = self.directory / "registry.json"
        self.registry = load_json_config(config) if config.is_file() else DEFAULT_MODELS
        appearance = self.directory / "appearance.json"
        options = load_json_config(appearance) if appearance.is_file() else {}
        self.display_name = label(options.get("model_display_name", "ARJUN"), 40)
        colors = {"dark_accent": "#6ee7b7", "light_accent": "#047857"}
        self.colors = {mode: options.get(mode, value) for mode, value in colors.items()}
        if any(not isinstance(value, str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value) for value in self.colors.values()):
            raise ValueError("Appearance accent colors must use #RRGGBB")
        self.model = None
        self.model_last_used = 0.0
        self.job: Job | None = None
        self.lock = threading.RLock()
        self.generating: str | None = None
        self.cancel = threading.Event()

    def configured(self, model_id: str) -> tuple[Path, Path]:
        item = self.registry[key(model_id)]
        run_id = key(item["run"])
        generation = key(item["generation"])
        config = bounded(self.root / "runs", self.root / "runs" / run_id / "config.json")
        checkpoint = bounded(self.root / "checkpoints", self.root / "checkpoints" / "phase01" / run_id / generation)
        if not re.fullmatch(r"step_[0-9]{6}(?:_recovery_[a-f0-9]{12})?", generation):
            raise ValueError("Invalid approved checkpoint generation")
        return config, checkpoint

    def _lm(self, model_id: str):
        from indian_ai_lab.training.language_model import LMRunConfig

        config, checkpoint = self.configured(model_id)
        lm = LMRunConfig.from_dict(load_json_config(config))
        bounded(self.root, lm.tokenizer_path)
        bounded(self.root, lm.dataset_path)
        return lm, checkpoint

    def models(self) -> list[dict]:
        models = []
        for identifier in self.registry:
            config, checkpoint = self.configured(identifier)
            item = {"id": identifier, "available": config.is_file() and checkpoint.is_dir(),
                    "checkpoint": checkpoint.name, "display_name": self.display_name}
            if item["available"]:
                raw = load_json_config(config)
                item.update(architecture=raw["model"].get("model_type", "scratch_decoder"),
                            tokenizer=raw["tokenizer_fingerprint"], context=raw["model"]["max_sequence_length"],
                            device="cpu", status="Experimental base completion")
                summary = config.parent / "summary.json"
                if summary.is_file():
                    item["parameters"] = load_json_config(summary).get("parameter_count")
                with self.lock:
                    cached = self.model
                if cached and cached[0] == identifier:
                    item.update(parameters=sum(p.numel() for p in cached[1].parameters()),
                                verified_step=cached[3]["step"])
            models.append(item)
        return models

    @contextmanager
    def generation(self, chat: str, model_id: str):
        with self.lock:
            if self.generating or (self.job and self.job.process.poll() is None):
                raise RuntimeError("A compute job is already running")
            self.generating = chat
            self.cancel.clear()
        try:
            ensure_resources(self.root, extra_ram_mib=384 if self.model is None else 0)
            if self.model is None or self.model[0] != model_id:
                self.model = None
                import torch

                from indian_ai_lab.tokenizer import ByteBPE
                from indian_ai_lab.training.generation import load_decoder
                from indian_ai_lab.training.language_model import CausalLMTask

                torch.set_num_threads(min(4, ResourceBudget().max_cpu_threads))
                lm, checkpoint = self._lm(model_id)
                tokenizer = ByteBPE.load(lm.tokenizer_path, lm.tokenizer_fingerprint)
                model, metadata, _ = load_decoder(checkpoint, tokenizer, "cpu", self.directory)
                identity = CausalLMTask(tokenizer, lm.context_length).checkpoint_identity(lm.model)
                if (metadata["state"]["model_config"] != identity
                        or metadata["state"]["dataset_fingerprint"] != lm.dataset_fingerprint
                        or metadata["step"] != int(checkpoint.name[5:11])):
                    raise ValueError("Checkpoint does not match its approved run configuration")
                self.model = (model_id, model, tokenizer, metadata)
            yield self.model[1:3]
        finally:
            with self.lock:
                self.model_last_used = time.monotonic()
                self.generating = None

    def expire_model(self) -> None:
        with self.lock:
            if self.model is not None and self.generating is None and (
                time.monotonic() - self.model_last_used >= MODEL_IDLE_SECONDS
            ):
                self.model = None

    def begin_training(self, model_id: str, device: str, steps: int, resume_id: str | None = None,
                       source: str | None = None) -> str:
        with self.lock:
            if self.generating or (self.job and self.job.process.poll() is None):
                raise RuntimeError("A compute job is already running")
            self.model = None
            ensure_resources(self.root, extra_ram_mib=512)
            if device not in ("cpu", "cuda") or type(steps) is not int or not 1 <= steps <= 24:
                raise ValueError("Choose CPU or CUDA and a stop cap between 1 and 24")
            run_id = key(resume_id) if resume_id else f"studio_{secrets.token_hex(6)}"
            if resume_id and not run_id.startswith("studio_"):
                raise ValueError("Studio can resume runs created through Studio")
            path = self.directory / run_id
            if resume_id and (source is not None or not path.is_dir()):
                raise ValueError("Studio run unavailable")
            stop = path / f"stop_{secrets.token_hex(6)}.signal"
            log = path / "output.log"
            command = [sys.executable, "-m", "indian_ai_lab.cli", "model"]
            if resume_id:
                latest = self.root / "checkpoints" / "phase01" / run_id / "latest.json"
                config = load_json_config(self.root / "runs" / run_id / "config.json")
                try:
                    step = load_json_config(latest).get("step")
                except (OSError, ValueError):
                    step = None  # The resume engine can recover without a valid latest pointer.
                if steps > config["training"]["max_steps"] or (type(step) is int and steps <= step):
                    raise ValueError("Choose an optimizer step after the current checkpoint and within this run's schedule.")
                command.append("resume")
            else:
                config, approved = self.configured(model_id)
                raw = load_json_config(config)
                bounded(self.root, Path(raw["dataset_path"]))
                bounded(self.root, Path(raw["tokenizer_path"]))
                if source is not None:
                    self._fork_checkpoint(approved, source, device, steps, raw, run_id)
                    path.mkdir(exist_ok=False)
                    command.append("resume")
                else:
                    path.mkdir(exist_ok=False)
                    raw["training"].update(device=device, max_steps=24,
                                           warmup_steps=min(raw["training"]["warmup_steps"], 24))
                    config = path / "config.json"
                    atomic_write_json(config, raw)
                    command += ["train", "--config", str(config)]
            command += ["--run-id", run_id, "--stop-after-steps", str(steps), "--stop-file", str(stop),
                        "--json-only", "--project-root", str(self.root)]
            with log.open("ab") as stream:
                process = subprocess.Popen(command, cwd=self.root, stdin=subprocess.DEVNULL, stdout=stream, stderr=stream)
            self.job = Job(run_id, process, stop, log)
            return run_id

    def _fork_checkpoint(self, approved: Path, source: str, device: str, steps: int, raw: dict, run_id: str) -> None:
        from indian_ai_lab.storage.run_registry import get_checkpoints_root, initialize_run_dir

        if not isinstance(source, str) or not re.fullmatch(r"step_[0-9]{6}", source):
            raise ValueError("Choose an existing step_XXXXXX generation of the approved model run.")
        step = int(source[5:])
        if not step < steps <= raw["training"]["max_steps"] or raw["training"]["device"] != device:
            raise ValueError("Use the source training device and choose a later step within its scheduler.")
        origin = bounded(approved.parent, approved.parent / source)
        fields = ("manifest.json", "state.json", "model.safetensors", "optimizer.safetensors")
        for name in fields:
            item = origin / name
            if item.is_symlink() or not item.is_file() or item.stat().st_size > 52_428_800:
                raise ValueError("The requested checkpoint generation is unavailable or exceeds bounds.")
        destination = get_checkpoints_root(self.root) / run_id / source
        destination.mkdir(parents=True, exist_ok=False)
        for name in fields:
            shutil.copyfile(origin / name, destination / name)
        initialize_run_dir(run_id, raw, self.root)

    def stop_training(self) -> None:
        with self.lock:
            if self.job and self.job.process.poll() is None:
                self.job.stop_path.touch()

    def telemetry(self) -> dict:
        cpu = psutil.cpu_percent(interval=0.05)
        proc = psutil.Process()
        rss = proc.memory_info().rss
        tree = rss
        for child in proc.children(recursive=True):
            try:
                tree += child.memory_info().rss
            except psutil.Error:
                continue
        with self.lock:
            job = self.job
            activity = {"generation": bool(self.generating), "training": job.identifier if job else None,
                        "exit_code": job.process.poll() if job else None}
        ram = psutil.virtual_memory()
        resource = {"cpu_percent": cpu, "logical_cpus": psutil.cpu_count(),
                    "cpu_model": os.environ.get("PROCESSOR_IDENTIFIER") or platform.processor() or None,
                    "ram_available_mib": ram.available / 1024**2, "ram_total_mib": ram.total / 1024**2,
                    "server_rss_mib": rss / 1024**2, "tree_rss_mib": tree / 1024**2,
                    "gpu": self._gpu()}
        return {"activity": activity, "resources": resource, "runs": self.training_runs()}

    @staticmethod
    def _gpu() -> dict | None:
        try:
            import pynvml
        except ImportError:
            return None
        from indian_ai_lab.hardware.nvml import query_nvml

        return query_nvml(pynvml)

    def training_runs(self) -> list[dict]:
        results = []
        for path in sorted(self.directory.glob("studio_*"), key=lambda item: item.stat().st_mtime, reverse=True)[:20]:
            root = self.root / "runs" / path.name
            metrics = root / "metrics.jsonl"
            recent = {}
            history = []
            if metrics.is_file():
                with metrics.open("rb") as stream:
                    skip = max(0, metrics.stat().st_size - 16_384)
                    stream.seek(skip)
                    if skip:
                        stream.readline()
                    records = stream.read(16_384).splitlines()
                for raw in records:
                    try:
                        entry = json.loads(raw)
                    except ValueError:
                        continue
                    if "train_loss" in entry:
                        recent = {field: entry.get(field) for field in (
                            "step", "train_loss", "val_loss", "tokens_per_sec", "valid_tokens_processed", "resources",
                        )}
                        history.append(recent)
            latest = self.root / "checkpoints" / "phase01" / path.name / "latest.json"
            checkpoint = load_json_config(latest) if latest.is_file() else {}
            config = root / "config.json"
            max_steps = load_json_config(config)["training"]["max_steps"] if config.is_file() else None
            summary_path = root / "summary.json"
            summary = load_json_config(summary_path) if summary_path.is_file() else {}
            validation = self._validation_history(root / "events.jsonl")
            if summary.get("steps_completed") == recent.get("step") and summary.get("final_val"):
                validation = [row for row in validation if row["step"] != recent["step"]]
                validation.append({"step": recent["step"], "loss": summary["final_val"]["loss"]})
            output = path / "output.log"
            log = ""
            if output.is_file():
                with output.open("rb") as stream:
                    stream.seek(max(0, output.stat().st_size - 4096))
                    log = stream.read(4096).decode("utf-8", "replace")
            results.append({"id": path.name, "metrics": recent, "history": history[-48:],
                            "parameters": summary.get("parameter_count"),
                            "validation": validation[-48:], "checkpoint": checkpoint.get("latest_generation"),
                            "checkpoint_step": checkpoint.get("step"), "max_steps": max_steps, "log": log})
        return results

    @staticmethod
    def _validation_history(path: Path) -> list[dict]:
        if not path.is_file():
            return []
        with path.open("rb") as stream:
            skip = max(0, path.stat().st_size - 16_384)
            stream.seek(skip)
            if skip:
                stream.readline()
            records = stream.read(16_384).splitlines()
        result = {}
        for raw in records:
            try:
                item = json.loads(raw)
            except ValueError:
                continue
            if item.get("event") == "eval_end":
                result[item["step"]] = item["val_loss"]
        return [{"step": step, "loss": loss} for step, loss in sorted(result.items())]
