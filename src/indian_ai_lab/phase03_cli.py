"""Register the Phase 02.1 and Phase 03 commands alongside legacy launchers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _emit(result: dict[str, Any], output: Path | None = None) -> None:
    if output is not None:
        from indian_ai_lab.utils.validation import atomic_write_json

        atomic_write_json(output, result)
    print(json.dumps(result, indent=2, ensure_ascii=True))


def _corpus(args: argparse.Namespace) -> int:
    from indian_ai_lab.data_factory.artifacts import load_json
    from indian_ai_lab.data_factory.universal import LocalSource, UniversalDataset, build_corpus

    if args.action == "demo":
        from indian_ai_lab.phase03_demo import demo_corpus

        result = demo_corpus(args.dataset)
    elif args.action == "build":
        config = load_json(args.config)
        version = config.pop("schema_version", None)
        if type(version) is not int or version != 1:
            raise ValueError("Corpus build requires a versioned configuration")
        # Corpus configuration shares the version of the published schema.
        raw_sources = config.pop("sources")
        if not isinstance(raw_sources, list):
            raise ValueError("Corpus sources must be a list")
        result = build_corpus(args.source_root, args.dataset, sources=[LocalSource(**row) for row in raw_sources], **config)
    else:
        corpus = UniversalDataset(args.dataset, args.fingerprint)
        result = corpus.verify()
    _emit(result)
    return 0


def _tokenizer(args: argparse.Namespace) -> int:
    from indian_ai_lab.data_factory.universal import UniversalDataset
    from indian_ai_lab.tokenizer import BPEConfig, ByteBPE

    action = args.action
    if action == "benchmark":
        from indian_ai_lab.phase03_demo import tokenizer_benchmark

        _emit(tokenizer_benchmark(UniversalDataset(args.dataset, args.fingerprint), args.sizes), args.output)
        return 0
    if action == "train":
        dataset = UniversalDataset(args.dataset, args.fingerprint)
        config = BPEConfig(args.vocab_size, args.min_pair_frequency, args.max_training_bytes, args.min_ram_bytes)
        tokenizer = ByteBPE.fit(dataset, config, args.purpose)
        tokenizer.save(args.artifact)
    else:
        tokenizer = ByteBPE.load(args.artifact, args.fingerprint)
    if action == "verify":
        result = {"status": "PASS", "fingerprint": tokenizer.identity.fingerprint}
    elif action == "encode":
        result = {"ids": tokenizer.encode(args.text, bos=args.bos, eos=args.eos)}
    elif action == "decode":
        result = {"text": tokenizer.decode(args.ids, skip_special=args.skip_special)}
    elif action == "demo":
        from indian_ai_lab.phase03_demo import tokenizer_demo

        result = tokenizer_demo(tokenizer)
    elif action == "batch-demo":
        from dataclasses import asdict
        from itertools import islice

        from indian_ai_lab.data.token_batches import next_token_batches

        dataset = UniversalDataset(args.dataset, args.dataset_fingerprint)
        batches = next_token_batches(dataset, tokenizer, sequence_length=args.sequence_length, batch_size=args.batch_size)
        result = {"batches": [asdict(batch) for batch in islice(batches, 2)]}
        if not result["batches"]:
            raise ValueError("The selected corpus has no pretraining batches")
    else:
        result = {**tokenizer.manifest(), "learned_vocabulary": tokenizer.identity.vocab_size}
    _emit(result, getattr(args, "output", None))
    return 0


def _cluster(args: argparse.Namespace) -> int:
    if args.action == "plan":
        from indian_ai_lab.phase03_demo import cluster_demo

        _emit(cluster_demo(args.output))
    else:
        from indian_ai_lab.migration import verify_migration

        verified = verify_migration(args.manifest, args.generation, args.fingerprint)
        _emit({
            "status": "PASS", "fingerprint": verified.fingerprint,
            "cluster_id": verified.state.cluster_id, "run_id": verified.state.run_id,
            "epoch": verified.state.epoch, "committed_round": verified.state.committed_round,
        })
    return 0


def _research(args: argparse.Namespace) -> int:
    from indian_ai_lab.data_factory.artifacts import load_json
    from indian_ai_lab.research import ResearchExperiment
    from indian_ai_lab.training.config import Phase01Config

    experiment = ResearchExperiment(**load_json(args.experiment))
    config = Phase01Config.from_dict(load_json(args.config))
    _emit(experiment.run(config, args.output))
    return 0


def add_phase03_parsers(commands: Any) -> None:
    corpus = commands.add_parser("corpus", help="Build and verify universal local corpora.")
    sub = corpus.add_subparsers(dest="action", required=True)
    for name in ("demo", "build", "verify"):
        cmd = sub.add_parser(name)
        cmd.add_argument("dataset", type=Path)
        cmd.set_defaults(func=_corpus)
        if name == "build":
            cmd.add_argument("--config", required=True, type=Path)
            cmd.add_argument("--source-root", required=True, type=Path)
        if name == "verify":
            cmd.add_argument("--fingerprint")

    tokenizer = commands.add_parser("tokenizer", help="Train, inspect and benchmark scratch byte BPE.")
    sub = tokenizer.add_subparsers(dest="action", required=True)
    for name in ("train", "encode", "decode", "inspect", "verify", "benchmark", "demo", "batch-demo"):
        cmd = sub.add_parser(name)
        cmd.set_defaults(func=_tokenizer)
        cmd.add_argument("--fingerprint", help="Pin the tokenizer, or pin the dataset for train and benchmark.")
        if name in {"train", "benchmark", "batch-demo"}:
            cmd.add_argument("--dataset", type=Path, required=True)
        if name != "benchmark":
            cmd.add_argument("--artifact", type=Path, required=True)
        if name == "train":
            cmd.add_argument("--purpose", choices=("pretraining", "instruction"), default="pretraining")
            cmd.add_argument("--vocab-size", type=int, default=512)
            cmd.add_argument("--min-pair-frequency", type=int, default=2)
            cmd.add_argument("--max-training-bytes", type=int, default=256 * 1024)
            cmd.add_argument("--min-ram-bytes", type=int, default=256 * 1024**2)
        elif name == "encode":
            cmd.add_argument("--text", required=True)
            cmd.add_argument("--bos", action="store_true")
            cmd.add_argument("--eos", action="store_true")
        elif name == "decode":
            cmd.add_argument("ids", type=int, nargs="*")
            cmd.add_argument("--skip-special", action="store_true")
        elif name == "benchmark":
            cmd.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048, 4096])
        elif name == "batch-demo":
            cmd.add_argument("--dataset-fingerprint")
            cmd.add_argument("--sequence-length", type=int, default=12)
            cmd.add_argument("--batch-size", type=int, default=2)
        if name in {"benchmark", "demo", "batch-demo"}:
            cmd.add_argument("--output", type=Path)

    cluster = commands.add_parser("cluster", help="Run local shared training and verify migration state.")
    sub = cluster.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("--output", type=Path, required=True)
    plan.set_defaults(func=_cluster)
    verify = sub.add_parser("verify-migration-state")
    verify.add_argument("--manifest", type=Path, required=True)
    verify.add_argument("--generation", type=Path, required=True)
    verify.add_argument("--fingerprint")
    verify.set_defaults(func=_cluster)
    from indian_ai_lab.distributed.cli import add_shared_commands

    add_shared_commands(sub)

    research = commands.add_parser("research", help="Run a controlled, opt-in research comparison.")
    research.add_argument("--experiment", type=Path, required=True)
    research.add_argument("--config", type=Path, default=Path("configs/training_phase01.json"))
    research.add_argument("--output", type=Path, required=True)
    research.set_defaults(func=_research)
