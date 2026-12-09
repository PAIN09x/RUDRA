"""Exercise canonical scheduling and recovery against the real durable authority."""

from __future__ import annotations

import math
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file, save_file

from indian_ai_lab.connect.decoder import DecoderPilot, debug_config
from indian_ai_lab.distributed.authority import CANONICAL_WORKERS, HOSTS, Authority, Conflict
from indian_ai_lab.distributed.binary_transport import Artifact
from indian_ai_lab.distributed.decoder_run import (
    CANONICAL_EXECUTION,
    DecoderRun,
    gradient_path,
    gradient_sums,
)
from indian_ai_lab.distributed.process import JOB_KEYS
from indian_ai_lab.distributed.training import SCHEMA
from indian_ai_lab.storage.manifest import compute_sha256
from indian_ai_lab.storage.state_serialization import extract_optimizer_state

ROOT = Path(__file__).resolve().parents[2]


def test_canonical_schedule_replay_and_membership(tmp_path):
    legacy = debug_config(ROOT, tmp_path / "inputs", "debug", 6)
    same_coverage = replace(legacy, execution=CANONICAL_EXECUTION)
    for step in range(1, 7):
        assert same_coverage.ranges(step) == [(start + index, 1) for start, rows in legacy.ranges(step)
                                              for index in range(rows)]
    config = replace(same_coverage, windows_per_round=5)
    assert DecoderRun.parse(config.settings) == config
    assert DecoderRun.parse(legacy.settings) == legacy
    assert config.identity["assignment_fingerprint"] != same_coverage.identity["assignment_fingerprint"]
    with pytest.raises(ValueError, match="only admits"):
        DecoderPilot(config)

    authority, keys = Authority.create(tmp_path / "canonical", config)
    fence = authority.activate(HOSTS[0], keys[HOSTS[0]], 12345)
    reference = config.runtime(tmp_path)
    data = reference.data("train")
    tokens = 0

    def call(node, action, payload=None, **options):
        return authority.contact(fence, node, keys[node], action, payload or {}, **options)

    def submit(node, job):
        inputs, labels = config.batch(data, job["round"], job["slot"])
        gradients, loss, count = gradient_sums(reference.model, inputs, labels, reference.task.tokenizer.pad_id)
        tensors = tmp_path / "contribution.safetensors"
        save_file(gradients, tensors)
        receipt = Artifact(tensors.stat().st_size, compute_sha256(tensors))
        payload = {key: job[key] for key in (*JOB_KEYS, "checkpoint_sha256")}
        payload.update(identity=config.identity, artifact=asdict(receipt), count=count, loss_sum=loss, start_ns=1, end_ns=2)
        with pytest.raises(ValueError, match="outside its contract"):
            call(node, "tensor_submit", {**payload, "count": count + 1}, staged=tensors)
        accepted = call(node, "tensor_submit", payload, staged=tensors)
        assert call(node, "tensor_submit", payload) == {**accepted, "duplicate": True}
        return gradients, loss, count

    registration = {"pid": 1, "device": "cpu", "task": config.task, "schema_version": SCHEMA}
    for round_number in range(1, 7):
        if round_number <= len(CANONICAL_WORKERS):
            call(CANONICAL_WORKERS[round_number - 1], "register", registration)
        participants = CANONICAL_WORKERS[:round_number]
        jobs = [(node, call(node, "claim")["job"]) for node in participants]
        if round_number == 1:
            call(CANONICAL_WORKERS[1], "register", registration)
            assert call(CANONICAL_WORKERS[1], "claim")["job"] is None
            assert call(participants[0], "claim")["job"] is None
        if round_number == 5:
            dropped, expired = jobs.pop()
            call(dropped, "disconnect")
            worker, _ = jobs[0]
            submit(worker, jobs.pop(0)[1])
            reassigned = call(worker, "claim")["job"]
            assert (reassigned["slot"], reassigned["start"], reassigned["attempt"]) == (
                expired["slot"], expired["start"], expired["attempt"] + 1,
            )
            call(dropped, "register", registration)
            with pytest.raises(Conflict, match="stale job attempt"):
                call(dropped, "tensor_model", {**{name: expired[name] for name in (*JOB_KEYS, "checkpoint_sha256")},
                                              "identity": config.identity})
            jobs.append((worker, reassigned))
        for worker, job in reversed(jobs):
            submit(worker, job)
        while (job := call(participants[0], "claim")["job"]) is not None:
            submit(participants[0], job)
        assert authority.status(keys["admin"])["round"] == round_number - 1
        if round_number == 2:
            stale = fence
            authority = Authority(authority.root)
            fence = authority.activate(HOSTS[0], keys[HOSTS[0]], 12346)
            with pytest.raises(Conflict):
                authority.advance(stale, halt_at=6)
        contributions = []
        for slot in range(5):
            inputs, labels = config.batch(data, round_number, slot)
            contributions.append(gradient_sums(reference.model, inputs, labels, reference.task.tokenizer.pad_id))
        count = sum(item[2] for item in contributions)
        tokens += count
        expected_gradient = {name: (sum(item[0][name].double() for item in contributions) / count).float()
                             for name in reference.parameters}
        assert authority.advance(fence, halt_at=6)
        assert not authority.advance(fence, halt_at=6)
        state = authority.status(keys["admin"], full=True)
        row = state["rounds"][-1]
        assert [item["result"]["window"] for item in row["updates"]] == [start for start, _ in config.ranges(round_number)]
        assert row["count"] == count and row["loss"] == math.fsum(item[1] for item in contributions) / count
        expected_workers = 4 if round_number == 5 else len(participants)
        assert len({item["node"] for item in row["updates"]}) == expected_workers
        actual = load_file(gradient_path(authority.root, row["gradient"]["artifact"]["sha256"]))
        assert all(torch.equal(actual[name], value) for name, value in expected_gradient.items())
        reference.apply(expected_gradient)
        if round_number in (3, 4):
            target = HOSTS[1] if round_number == 3 else HOSTS[0]
            grant = authority.prepare(keys["admin"], target, expected_epoch=fence.epoch, expected_round=round_number)
            assert grant["applied_count"] == round_number * 5 and grant["aggregation"] == CANONICAL_EXECUTION
            assert grant["membership_version"] == 2
            assert not authority.advance(fence, halt_at=6)
            stale = fence
            fence = authority.activate(target, keys[target], 12346)
            with pytest.raises(Conflict):
                authority.advance(stale, halt_at=6)
            for node in participants:
                call(node, "register", registration)

    generation = Path(state["generation_dir"])
    assert all(torch.equal(tensor, reference.model.state_dict()[name])
               for name, tensor in load_file(generation / "model.safetensors").items())
    expected_optimizer, metadata = extract_optimizer_state(reference.model, reference.optimizer)
    assert state["state"]["optimizer"] == metadata
    assert state["state"]["samples_processed"] == tokens
    assert state["state"]["batch_cursor"] == {"next_window": 30}
    assert all(torch.equal(tensor, expected_optimizer[name])
               for name, tensor in load_file(generation / "optimizer.safetensors").items())
