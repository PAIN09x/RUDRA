"""Founder-facing commands for the scratch decoder experiment."""

from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from indian_ai_lab.utils.validation import atomic_write_json, get_project_root, load_json_config


def command(args: argparse.Namespace) -> int:
    from indian_ai_lab.phase04_corpus import prepare
    from indian_ai_lab.tokenizer import ByteBPE
    from indian_ai_lab.training.config import TrainingSpec
    from indian_ai_lab.training.decoder import DecoderConfig
    from indian_ai_lab.training.generation import generate, load_decoder
    from indian_ai_lab.training.language_model import (
        PRESETS,
        CausalLMTask,
        LMRunConfig,
        load_artifacts,
        tensors_for_split,
    )

    root = args.project_root.resolve()
    operation = args.model_command
    if operation == "init":
        output = args.output.resolve()
        if args.artifacts:
            artifacts = args.artifacts.resolve()
            from indian_ai_lab.data_factory.universal import UniversalDataset

            dataset = UniversalDataset(artifacts / "corpus")
            tokenizer = ByteBPE.load(artifacts / "tokenizer.json")
            output.mkdir(parents=True, exist_ok=False)
        else:
            artifacts = output
            dataset, tokenizer = prepare(get_project_root(), artifacts, external=args.with_external)
        spec = DecoderConfig(
            vocab_size=tokenizer.identity.vocab_size, max_sequence_length=args.max_context,
            dropout=args.dropout, **PRESETS[args.preset],
        )
        training = TrainingSpec(
            device=args.device, seed=args.seed, max_steps=args.steps, max_epochs=args.steps,
            micro_batch_size=args.micro_batch, gradient_accumulation_steps=args.accumulation,
            learning_rate=args.learning_rate, eval_every_steps=max(1, args.steps // 5),
            checkpoint_every_steps=max(1, args.steps // 4), warmup_steps=min(4, args.steps // 4),
        )
        config = LMRunConfig(
            spec, training, artifacts / "corpus", artifacts / "tokenizer.json",
            dataset.fingerprint, tokenizer.identity.fingerprint, args.context,
        )
        load_artifacts(config)
        atomic_write_json(output / "config.json", config.to_dict())
        result = describe(config)
    elif operation == "generate":
        tokenizer_path = args.tokenizer
        if tokenizer_path is None:
            run_id = args.checkpoint.resolve().parent.name
            local_config = root / "runs" / run_id / "config.json"
            if not local_config.is_file():
                raise ValueError("Supply --tokenizer for a checkpoint outside the local run registry")
            tokenizer_path = LMRunConfig.from_dict(load_json_config(local_config)).tokenizer_path
        tokenizer = ByteBPE.load(tokenizer_path)
        model, metadata, _ = load_decoder(args.checkpoint, tokenizer, args.device, root)
        result = generate(
            model, tokenizer, args.prompt, max_new_tokens=args.max_new_tokens,
            temperature=args.temperature, top_k=args.top_k, seed=args.seed,
        )
        result["checkpoint_step"] = metadata["step"]
        result["model_fingerprint"] = metadata["state"]["model_config"]["model_fingerprint"]
        if args.text:
            import unicodedata

            completion = result["completion"]
            print("".join(
                char if char in "\n\t" or unicodedata.category(char) != "Cc" else "\ufffd"
                for char in completion
            ) or "(EOS)")
            return 0
    elif operation == "evaluate":
        config = LMRunConfig.from_dict(load_json_config(args.config))
        dataset, tokenizer = load_artifacts(config)
        model, metadata, device = load_decoder(args.checkpoint, tokenizer, args.device, root)
        task = CausalLMTask(tokenizer, config.context_length)
        state = metadata["state"]
        if state["dataset_fingerprint"] != dataset.fingerprint or state["model_config"] != task.checkpoint_identity(
            config.model
        ):
            raise ValueError("Checkpoint is incompatible with this evaluation configuration")
        data = tensors_for_split(dataset, tokenizer, config.context_length, args.split)
        result = {
            "split": args.split, "step": metadata["step"], "dataset_fingerprint": dataset.fingerprint,
            **task.evaluate_tensors(model, data, device, config.training.micro_batch_size),
        }
    elif operation == "inspect":
        result = describe(LMRunConfig.from_dict(load_json_config(args.config)))
    else:
        result = train(args, root)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


def describe(config: Any) -> dict[str, Any]:
    return {**config.to_dict(), "parameter_count": config.model.parameter_count, "memory_estimate": config.estimate()}


@contextmanager
def run_writer(lock_path: Path) -> Iterator[None]:
    """Keep one live writer per run across independent CLI processes."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as stream:
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("The run already has a writer or its lock is unavailable") from exc
        yield


def train(args: argparse.Namespace, root: Path) -> dict[str, Any]:
    from indian_ai_lab.monitoring.metrics_writer import MetricsWriterCallback
    from indian_ai_lab.monitoring.terminal import TerminalMonitorCallback
    from indian_ai_lab.storage.run_registry import (
        create_run_id,
        get_checkpoints_root,
        get_runs_root,
    )
    from indian_ai_lab.training.engine import RudraTrainingEngine
    from indian_ai_lab.training.language_model import CausalLMTask, LMRunConfig, load_artifacts

    resuming = args.model_command == "resume"
    run_id = args.run_id or create_run_id("foundation")
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", run_id):
        raise ValueError("Invalid run ID")
    run_config = get_runs_root(root) / run_id / "config.json" if resuming else args.config
    config = LMRunConfig.from_dict(load_json_config(run_config))
    if args.stop_after_steps is not None and not 1 <= args.stop_after_steps <= config.training.max_steps:
        raise ValueError("Stop step must be within the configured run")
    _, tokenizer = load_artifacts(config)
    task = CausalLMTask(tokenizer, config.context_length)
    stop_file = getattr(args, "stop_file", None)

    def stop_at_boundary(_step: int) -> None:
        if stop_file is not None and stop_file.is_file():
            raise KeyboardInterrupt

    engine = RudraTrainingEngine(
        config, project_root=root, task=task, memory_estimate=config.estimate(),
        callbacks=[MetricsWriterCallback(), TerminalMonitorCallback(5, quiet=args.json_only)], step_hook=stop_at_boundary,
    )
    lock = get_runs_root(root) / ".locks" / f"{run_id}.lock"
    with run_writer(lock):
        if not resuming and (get_checkpoints_root(root) / run_id).exists():
            raise FileExistsError("A checkpoint directory already exists for this run ID")
        result = engine.run(
            run_id=run_id, resume_from_run_id=run_id if resuming else None,
            stop_after_steps=args.stop_after_steps, include_model_snapshot=False,
        )
    result.pop("model_state_snapshot")
    checkpoint = get_checkpoints_root(root) / run_id / result["last_checkpoint_generation"]
    result["checkpoint"] = str(checkpoint)
    result["checkpoint_size_bytes"] = sum(file.stat().st_size for file in checkpoint.iterdir())
    return result


def add_model_parser(commands: Any) -> None:
    model = commands.add_parser("model", help="Run bounded scratch decoder experiments")
    actions = model.add_subparsers(dest="model_command", required=True)

    def action(name: str, help_text: str) -> argparse.ArgumentParser:
        parser = actions.add_parser(name, help=help_text)
        parser.add_argument("--project-root", type=Path, default=get_project_root())
        parser.set_defaults(func=command)
        return parser

    init = action("init", "Prepare an experiment and fit a scratch tokenizer")
    init.add_argument("--output", type=Path, required=True)
    inputs = init.add_mutually_exclusive_group()
    inputs.add_argument("--artifacts", type=Path, help="Reuse a prepared Phase 04 corpus and tokenizer")
    inputs.add_argument("--with-external", action="store_true", help="Include the pinned BSD Python sources")
    init.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    init.add_argument("--preset", choices=("debug", "initial", "research"), default="initial")
    init.add_argument("--context", type=int, default=32)
    init.add_argument("--max-context", type=int, default=128)
    init.add_argument("--steps", type=int, default=30)
    init.add_argument("--micro-batch", type=int, default=2)
    init.add_argument("--accumulation", type=int, default=2)
    init.add_argument("--learning-rate", type=float, default=0.002)
    init.add_argument("--dropout", type=float, default=0)
    init.add_argument("--seed", type=int, default=101)
    action("inspect", "Show configuration and estimated resources").add_argument("--config", type=Path, required=True)

    start = action("train", "Train from random initialization")
    start.add_argument("--config", type=Path, required=True)
    resume = action("resume", "Continue from the latest verified generation")
    for parser in (start, resume):
        parser.add_argument("--run-id", required=parser is resume)
        parser.add_argument("--stop-after-steps", type=int, help="Stop at a committed optimizer step")
        parser.add_argument("--stop-file", type=Path, help="Gracefully stop at the next committed step when this file exists")
        parser.add_argument("--json-only", action="store_true")

    evaluate = action("evaluate", "Measure loss and perplexity on an explicit split")
    evaluate.add_argument("--config", type=Path, required=True)
    evaluate.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    generation = action("generate", "Decode tokens autoregressively from a verified checkpoint")
    generation.add_argument("--tokenizer", type=Path, help="Required for checkpoints outside the local run registry")
    generation.add_argument("--text", action="store_true", help="Print the decoded completion as text")
    generation.add_argument("--prompt", required=True)
    generation.add_argument("--max-new-tokens", type=int, default=32)
    generation.add_argument("--temperature", type=float, default=0)
    generation.add_argument("--top-k", type=int, default=0)
    generation.add_argument("--seed", type=int, default=0)
    for parser in (evaluate, generation):
        parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
        parser.add_argument("--checkpoint", type=Path, required=True)
