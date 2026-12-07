"""Exercise the opt-in objective and the host-transfer contracts using local state."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import nn

from indian_ai_lab.cluster import (
    ClusterState,
    Coordinator,
    HostRequirements,
    HostStatus,
    Job,
    Node,
    TransferAuthorization,
)
from indian_ai_lab.data.token_batches import model_tokenizer_config
from indian_ai_lab.data_factory.config import canonical, digest
from indian_ai_lab.data_factory.universal import UniversalDataset
from indian_ai_lab.migration import checkpoint_reference, save_migration, verify_migration
from indian_ai_lab.phase03_demo import cluster_demo, demo_corpus
from indian_ai_lab.research import BASELINE, LABEL_SMOOTHING, ResearchExperiment
from indian_ai_lab.storage.training_checkpoint import (
    restore_training_generation,
    save_training_generation,
)
from indian_ai_lab.tokenizer import BPEConfig, ByteBPE
from indian_ai_lab.training.config import Phase01Config

VOTERS = {"primary", "secondary"}


@pytest.fixture
def portable_checkpoint(tmp_path: Path) -> tuple[Path, nn.Module, ByteBPE, str, dict]:
    corpus = tmp_path / "corpus"
    manifest = demo_corpus(corpus)
    tokenizer = ByteBPE.fit(UniversalDataset(corpus), BPEConfig())
    model_config = model_tokenizer_config({"model_type": "linear_test_fixture", "width": 2}, tokenizer)
    model = nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    model(torch.ones(1, 2)).sum().backward()
    optimizer.step()
    saved = save_training_generation(
        tmp_path / "checkpoints", model, optimizer, None, torch.device("cpu"), 1, 0, 1, 1,
        {"position": 1}, manifest["fingerprint"], model_config, {"device": "cpu"}, "float32",
    )
    return Path(saved["generation_dir"]), model, tokenizer, manifest["fingerprint"], model_config


def _coordinator() -> Coordinator:
    return Coordinator(ClusterState(
        1, "lab_cluster", "founder", "portable_run", "scratch_python_model", 1, "primary", 1, 1,
        (Node("primary", ("coordinator", "worker", "standby"), True),
         Node("secondary", ("coordinator", "standby"), True),
         Node("worker", ("worker",), False)),
        HostRequirements(), 2, 0,
    ))


def _submit(coordinator: Coordinator, node: str, job: Job, update: str) -> None:
    coordinator.accept(
        node, job=job, update_id=update, worker_id=job.worker_id, cluster_id="lab_cluster",
        run_id="portable_run", reachable=VOTERS,
    )


def test_research_extension_uses_controlled_baseline(tmp_path: Path) -> None:
    config = Phase01Config()
    output = tmp_path / "result.json"
    experiment = ResearchExperiment(1, "test_experiment", "The variant may alter validation loss.", BASELINE, LABEL_SMOOTHING, 101, 0.1, 4)
    result = experiment.run(config, output)
    base = result["runs"][BASELINE]
    variant = result["runs"][LABEL_SMOOTHING]
    assert base["baseline_val"] == variant["baseline_val"]
    assert base["dataset"] == variant["dataset"]
    assert base["model_identity"] != variant["model_identity"]
    assert base["steps_completed"] == variant["steps_completed"] == 4
    assert result["validation_loss_delta_variant_minus_baseline"] == variant["final_val"]["loss"] - base["final_val"]["loss"]
    assert json.loads(output.read_bytes()) == result
    assert Phase01Config() == config
    with pytest.raises(ValueError, match="registered"):
        replace(experiment, variant="external_module")


def test_coordinator_transfer_fences_stale_and_duplicate_updates(
    tmp_path: Path, portable_checkpoint: tuple[Path, nn.Module, ByteBPE, str, dict],
) -> None:
    generation, _, _, _, _ = portable_checkpoint
    checkpoint = checkpoint_reference(generation)
    coordinator = _coordinator()
    job = Job("job_a", "worker", 1, 1)
    with pytest.raises(PermissionError, match="Quorum"):
        coordinator.issue("primary", job, reachable={"primary"})
    coordinator.issue("primary", job, reachable=VOTERS)
    _submit(coordinator, "primary", job, "update_a")
    with pytest.raises(ValueError, match="Duplicate"):
        _submit(coordinator, "primary", job, "update_a")
    with pytest.raises(PermissionError, match="durability"):
        coordinator.commit("primary", 1, checkpoint, durable={"primary": checkpoint.sha256}, reachable=VOTERS)
    coordinator.commit("primary", 1, checkpoint, durable=dict.fromkeys(VOTERS, checkpoint.sha256), reachable=VOTERS)
    unfinished = Job("pending", "worker", 2, 1)
    coordinator.issue("primary", unfinished, reachable=VOTERS)
    coordinator.quiesce("primary", 1)
    with pytest.raises(ValueError, match="commit or abort"):
        coordinator.snapshot()
    coordinator.quiesce("primary", 1, abort_uncommitted=True)
    state = coordinator.snapshot()
    assert state.aborted_jobs == (unfinished,)
    manifest = tmp_path / "migration.json"
    fingerprint = save_migration(manifest, generation, state)
    new_root = tmp_path / "different_host"
    copied = shutil.copytree(generation, new_root / generation.name)
    verified = verify_migration(manifest, copied, fingerprint)
    auth = TransferAuthorization("founder", "lab_cluster", "portable_run", "primary", "secondary", 1, 1, checkpoint.sha256, fingerprint)
    capable = HostStatus(512 * 1024**2, 512 * 1024**2, ("1.0.0",), True, None, None)
    with pytest.raises(PermissionError, match="Quorum"):
        coordinator.transfer(auth, verified, capable, reachable={"secondary"})
    with pytest.raises(PermissionError, match="authorization"):
        coordinator.transfer(replace(auth, administrator_id="worker"), verified, capable, reachable=VOTERS)
    with pytest.raises(PermissionError, match="capability"):
        coordinator.transfer(auth, verified, replace(capable, temperature_c=90), reachable=VOTERS)
    new_state = coordinator.transfer(auth, verified, capable, reachable=VOTERS)
    assert (new_state.run_id, new_state.model_id, new_state.model_version) == (state.run_id, state.model_id, state.model_version)
    assert (new_state.coordinator_id, new_state.epoch, new_state.checkpoint) == ("secondary", 2, checkpoint)
    with pytest.raises(PermissionError, match="Stale"):
        _submit(coordinator, "primary", job, "different_update")
    with pytest.raises(PermissionError, match="Stale"):
        _submit(coordinator, "secondary", job, "different_update")
    successor = Job("job_b", "worker", 2, 2)
    coordinator.issue("secondary", successor, reachable=VOTERS)
    with pytest.raises(ValueError, match="Duplicate"):
        _submit(coordinator, "secondary", successor, "update_a")
    coordinator.quiesce("secondary", 2, abort_uncommitted=True)
    back_manifest = tmp_path / "return.json"
    back_fingerprint = save_migration(back_manifest, copied, coordinator.snapshot())
    back_auth = replace(auth, source_id="secondary", target_id="primary", epoch=2, migration_fingerprint=back_fingerprint)
    back = coordinator.transfer(back_auth, verify_migration(back_manifest, generation), capable, reachable=VOTERS)
    assert (back.coordinator_id, back.epoch, back.applied_update_ids) == ("primary", 3, ("update_a",))


def test_migration_and_checkpoint_validation_rejects_corruption_and_incompatibility(
    tmp_path: Path, portable_checkpoint: tuple[Path, nn.Module, ByteBPE, str, dict],
) -> None:
    generation, original, tokenizer, dataset_fingerprint, model_config = portable_checkpoint
    coordinator = _coordinator()
    state = replace(coordinator.state, committed_round=1, checkpoint=checkpoint_reference(generation))
    manifest = tmp_path / "migration.json"
    fingerprint = save_migration(manifest, generation, state)
    payload = json.loads(manifest.read_bytes())
    assert payload["checkpoint"]["tokenizer"]["fingerprint"] == tokenizer.identity.fingerprint
    assert set(payload["checkpoint"]["files"]) == {"state.json", "manifest.json", "model.safetensors", "optimizer.safetensors"}
    assert payload["checkpoint"]["dataset_cursor"] == {"position": 1}
    assert verify_migration(manifest, generation).state == state
    target = nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(target.parameters())
    device = torch.device("cpu")
    incompatible = {**model_config, "tokenizer": {**model_config["tokenizer"], "fingerprint": "0" * 64}}
    with pytest.raises(ValueError, match="Incompatible model_config"):
        restore_training_generation(generation, target, optimizer, None, device, incompatible, dataset_fingerprint)
    restore_training_generation(generation, target, optimizer, None, device, model_config, dataset_fingerprint)
    for expected, loaded in zip(original.parameters(), target.parameters(), strict=True):
        torch.testing.assert_close(expected, loaded, rtol=0, atol=0)
    metadata = dict(payload)
    metadata.pop("fingerprint")
    metadata["aggregation"]["state"]["round"] = 100
    manifest.write_bytes(canonical({**metadata, "fingerprint": digest(metadata)}))
    with pytest.raises(ValueError, match="fingerprint"):
        verify_migration(manifest, generation, fingerprint)
    with pytest.raises(ValueError, match="committed state"):
        verify_migration(manifest, generation)
    save_migration(manifest, generation, state)
    model_path = generation / "model.safetensors"
    data = model_path.read_bytes()
    model_path.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="SHA-256"):
        verify_migration(manifest, generation)
    model_path.unlink()
    with pytest.raises(FileNotFoundError):
        verify_migration(manifest, generation)


def test_local_simulation_resumes_legacy_checkpoint_after_transfer(tmp_path: Path) -> None:
    output = tmp_path / "demo"
    result = cluster_demo(output)
    state = json.loads((output / "migration.json").read_bytes())
    assert state["checkpoint"]["tokenizer"] is None
    assert result["checkpoint_step"] == 1
    assert result["resumed_training_step"] == 2
    assert result["old_coordinator"] != result["new_coordinator"]
    assert result["stale_epoch_rejected"] is True
