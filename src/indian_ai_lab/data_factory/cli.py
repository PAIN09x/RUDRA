"""Dataset commands registered under the existing RUDRA command line."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from itertools import islice
from pathlib import Path
from typing import Any

from indian_ai_lab.data_factory.artifacts import DatasetReader, load_json, read_manifest, verify
from indian_ai_lab.data_factory.config import SPLITS, FactoryConfig, identifier, safe_path
from indian_ai_lab.data_factory.pipeline import build
from indian_ai_lab.utils.validation import get_project_root

DEFAULT_CONFIG = "configs/dataset_phase02.json"
DEFAULT_OUTPUT = "datasets/processed"


class DatasetMonitor:
    def __init__(self) -> None:
        self.last_print = 0.0
        self.last_source = ""
        self.last_stage = ""
        print("TEAM HIND — RUDRA | Dataset Factory", file=sys.stderr)

    def __call__(self, event: dict[str, Any]) -> None:
        now = time.monotonic()
        if (event["source"], event["stage"]) == (self.last_source, self.last_stage) and now - self.last_print < 0.25:
            return
        self.last_print, self.last_source, self.last_stage = now, event["source"], event["stage"]
        retained = event["indexed"] - event["exact"] - event["near"]
        print(
            f"v{event['dataset_version']} | {event['stage']} | source {event['source'] or '—'} | "
            f"discovered {event['discovered']} | processed {event['processed']} | accepted {retained} | "
            f"rejected {event['rejected']} | exact {event['exact']} | near {event['near']} | "
            f"quarantine {event['quarantined']} | {event['raw_bytes']:,} input bytes | "
            f"{event['available_ram_mib']:,} MiB RAM free",
            file=sys.stderr,
        )


def _run(args: argparse.Namespace) -> int:
    root = get_project_root()
    if args.dataset_command in {"sources", "build"}:
        config_path = root / args.config
        config = FactoryConfig.read(config_path)
        if args.dataset_command == "sources":
            result = [source.provenance() | {"approved_files": len(source.files)} for source in config.sources]
        else:
            if args.private_reference_dir is not None:
                config = replace(config, private_reference_dir=args.private_reference_dir)
            result = build(config, root, root / args.store, None if args.quiet else DatasetMonitor())
        print(json.dumps(result, indent=2, ensure_ascii=True))
        return 0

    path = safe_path(root / args.store, identifier(args.dataset_id))
    if args.dataset_command == "verify":
        result = verify(path, args.fingerprint)
    elif args.dataset_command == "inspect":
        result = read_manifest(path)
    elif args.dataset_command == "stats":
        verify(path)
        result = load_json(safe_path(path, "statistics.json"))
        result["measurements"] = load_json(safe_path(path, "measurements.json"))
    elif args.dataset_command == "sample":
        if not 1 <= args.limit <= 100:
            raise ValueError("Sample limit must be between 1 and 100")
        reader = DatasetReader(path, args.split)
        for record in islice(reader, args.limit):
            print(json.dumps(record, ensure_ascii=True))
        return 0
    else:
        from indian_ai_lab.data_factory.report import generate_report

        result = generate_report(path, root / args.output)
    print(json.dumps(result, indent=2, ensure_ascii=True))
    return 0


def add_dataset_parser(commands: Any) -> None:
    parser = commands.add_parser("dataset", help="Build and verify the RUDRA Python dataset.")
    sub = parser.add_subparsers(dest="dataset_command", required=True)
    for command, help_text in (
        ("sources", "List configured source and license evidence."),
        ("build", "Build and atomically publish a verified dataset."),
        ("inspect", "Show the dataset manifest."),
        ("stats", "Show dataset statistics and build measurements."),
        ("verify", "Verify hashes, records, provenance, and split isolation."),
        ("sample", "Stream a bounded sample of public dataset records."),
        ("report", "Generate a local offline HTML and PNG report."),
    ):
        subcommand = sub.add_parser(command, help=help_text)
        subcommand.set_defaults(func=_run)
        if command in {"sources", "build"}:
            subcommand.add_argument("--config", type=Path, default=Path(DEFAULT_CONFIG))
        else:
            subcommand.add_argument("--dataset-id", required=True)
        if command != "sources":
            subcommand.add_argument("--store", type=Path, default=Path(DEFAULT_OUTPUT))
        if command == "build":
            subcommand.add_argument("--quiet", action="store_true")
            subcommand.add_argument("--private-reference-dir")
        elif command == "verify":
            subcommand.add_argument("--fingerprint")
        elif command == "sample":
            subcommand.add_argument("--split", choices=SPLITS, default="train")
            subcommand.add_argument("--limit", type=int, default=5)
        elif command == "report":
            subcommand.add_argument("--output", type=Path, default=Path("reports/phase02/RUDRA_DATASET_REPORT.html"))
