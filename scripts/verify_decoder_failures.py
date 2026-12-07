"""Verify committed decoder recovery and failed transfers on a disposable cluster."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from indian_ai_lab.distributed.authority import HOSTS, WORKERS
from indian_ai_lab.distributed.decoder_run import DecoderRun
from indian_ai_lab.distributed.runner import ProcessGroup, _endpoint_epoch
from indian_ai_lab.training.language_model import LMRunConfig
from indian_ai_lab.utils.validation import atomic_write_json, load_json_config


def _updates(group: ProcessGroup) -> None:
    for name in WORKERS:
        process = group.launch("worker", name, "--one-job")
        group.wait(lambda _, process=process: process.poll() is not None, timeout=45)
        if process.returncode != 0:
            raise RuntimeError("Decoder worker did not submit its update")


def verify(output: Path, config: DecoderRun) -> dict:
    with ProcessGroup(output, config, visible=False) as group:
        source = group.launch("host", HOSTS[0], "--halt-at", "1", "--crash", "before_commit")
        group.wait(lambda _: _endpoint_epoch(output) == 1, timeout=40)
        _updates(group)
        if source.wait(timeout=20) != 71 or group.status()["round"] != 0:
            raise AssertionError("A crash before the transaction must leave the prior round committed")
        source = group.restart("host", HOSTS[0], source, "--halt-at", "1")
        group.wait(lambda state: state["round"] == 1, timeout=40)
        old = group.status(full=True)
        group.authority.prepare(group.keys["admin"], HOSTS[1])
        group.terminate(source)
        target_key = group.keys[HOSTS[1]]
        with patch("indian_ai_lab.distributed.decoder_run._copy", side_effect=InterruptedError):
            try:
                group.authority.activate(HOSTS[1], target_key, 12345)
            except InterruptedError:
                pass
            else:
                raise AssertionError("Incomplete checkpoint replication was promoted")
        if group.status()["epoch"] != 1:
            raise AssertionError("Interrupted replication advanced the epoch")

        # The checkpoint belongs to this disposable run. Restore its bytes before retrying.
        model = Path(old["generation_dir"]) / "model.safetensors"
        original = model.read_bytes()
        model.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        try:
            try:
                group.authority.activate(HOSTS[1], target_key, 12345)
            except ValueError:
                pass
            else:
                raise AssertionError("A corrupt checkpoint was promoted")
            if group.status()["epoch"] != 1:
                raise AssertionError("Corrupt checkpoint changed leadership")
        finally:
            model.write_bytes(original)

        target = group.launch("host", HOSTS[1], "--halt-at", "2", "--crash", "after_commit")
        group.wait(lambda _: _endpoint_epoch(output) == 2, timeout=40)
        _updates(group)
        if target.wait(timeout=20) != 72 or group.status()["round"] != 2:
            raise AssertionError("A committed round was lost after a coordinator crash")
        group.restart("host", HOSTS[1], target, "--halt-at", "2")
        group.wait(lambda state: (state["last_event"] or {}).get("kind") == "coordinator_online", timeout=40)
        final = group.status(full=True)
        applied = {item["update_id"] for row in final["rounds"] for item in row["updates"]}
        if len(applied) != 4 or final["state"]["scheduler"]["state_dict"]["last_epoch"] != 2:
            raise AssertionError("Recovered optimizer or ledger applied more than one update per round")
    return {"crash_before_commit_exit": 71, "crash_after_commit_exit": 72,
            "interrupted_transfer_kept_epoch": 1, "corrupt_checkpoint_kept_epoch": 1,
            "verified_retry_epoch": final["epoch"], "recovered_round": final["round"], "applied_updates": len(applied),
            "scheduler_step": final["state"]["scheduler"]["state_dict"]["last_epoch"]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    lm = LMRunConfig.from_dict(load_json_config(args.config))
    outcome = verify(args.output.resolve(), DecoderRun.build("faults", "decoder_faults", lm))
    atomic_write_json(args.output / "decoder-faults.json", outcome)
    print(json.dumps(outcome, indent=2))


if __name__ == "__main__":
    main()
