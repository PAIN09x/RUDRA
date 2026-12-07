"""Versioned, single-process coordinator and fencing contracts."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from indian_ai_lab.data_factory.config import identifier, is_hash

if TYPE_CHECKING:
    from indian_ai_lab.migration import VerifiedMigration

CLUSTER_SCHEMA = 1
MAX_JOBS = 4096
ROLES = {"coordinator", "worker", "standby"}
CHECKPOINT_SCHEMA = "1.0.0"


def counter(value: Any, *, minimum: int = 0) -> int:
    if type(value) is not int or not minimum <= value <= 2**63 - 1:
        raise ValueError("Invalid cluster counter")
    return value


@dataclass(frozen=True)
class Node:
    node_id: str
    roles: tuple[str, ...]
    voter: bool

    def __post_init__(self) -> None:
        identifier(self.node_id)
        if type(self.roles) is not tuple or any(role not in ROLES for role in self.roles) or len(set(self.roles)) != len(self.roles):
            raise ValueError("Invalid node roles")
        if type(self.voter) is not bool:
            raise ValueError("Voting membership must be explicit")


@dataclass(frozen=True)
class HostStatus:
    available_ram_bytes: int
    free_disk_bytes: int
    checkpoint_schemas: tuple[str, ...]
    network_ready: bool
    external_power: bool | None
    temperature_c: float | None

    def __post_init__(self) -> None:
        counter(self.available_ram_bytes)
        counter(self.free_disk_bytes)
        if type(self.checkpoint_schemas) is not tuple or any(type(item) is not str for item in self.checkpoint_schemas):
            raise ValueError("Invalid checkpoint capability")
        if type(self.network_ready) is not bool or type(self.external_power) not in {bool, type(None)}:
            raise ValueError("Invalid network or power status")
        if self.temperature_c is not None and (
            type(self.temperature_c) not in {float, int} or not -40 <= self.temperature_c <= 150
        ):
            raise ValueError("Invalid thermal measurement")


@dataclass(frozen=True)
class HostRequirements:
    min_ram_bytes: int = 256 * 1024**2
    min_disk_bytes: int = 128 * 1024**2
    max_temperature_c: int = 82
    require_external_power: bool = False
    require_temperature: bool = False

    def __post_init__(self) -> None:
        counter(self.min_ram_bytes, minimum=1)
        counter(self.min_disk_bytes, minimum=1)
        if type(self.max_temperature_c) is not int or not 1 <= self.max_temperature_c <= 100:
            raise ValueError("Invalid thermal threshold")
        if type(self.require_external_power) is not bool or type(self.require_temperature) is not bool:
            raise ValueError("Invalid power or thermal requirement")

    def check(self, status: HostStatus, checkpoint_schema: str, checkpoint_bytes: int) -> None:
        thermal_ok = not self.require_temperature if status.temperature_c is None else status.temperature_c <= self.max_temperature_c
        if (
            status.available_ram_bytes < self.min_ram_bytes
            or status.free_disk_bytes < max(self.min_disk_bytes, checkpoint_bytes)
            or checkpoint_schema not in status.checkpoint_schemas
            or not status.network_ready
            or (self.require_external_power and status.external_power is not True)
            or not thermal_ok
        ):
            raise PermissionError("Target fails coordinator capability requirements")


@dataclass(frozen=True)
class CheckpointRef:
    schema_version: str
    sha256: str
    step: int
    size_bytes: int

    def __post_init__(self) -> None:
        if self.schema_version != CHECKPOINT_SCHEMA or not is_hash(self.sha256):
            raise ValueError("Unsupported checkpoint schema or hash")
        counter(self.step)
        counter(self.size_bytes, minimum=1)


@dataclass(frozen=True)
class Job:
    job_id: str
    worker_id: str
    round_id: int
    epoch: int

    def __post_init__(self) -> None:
        identifier(self.job_id)
        identifier(self.worker_id)
        counter(self.round_id, minimum=1)
        counter(self.epoch, minimum=1)


@dataclass(frozen=True)
class ClusterState:
    schema_version: int
    cluster_id: str
    administrator_id: str
    run_id: str
    model_id: str
    model_version: int
    coordinator_id: str
    epoch: int
    membership_version: int
    members: tuple[Node, ...]
    requirements: HostRequirements
    minimum_replicas: int
    committed_round: int
    checkpoint: CheckpointRef | None = None
    applied_update_ids: tuple[str, ...] = ()
    aborted_jobs: tuple[Job, ...] = ()

    def __post_init__(self) -> None:
        if type(self.schema_version) is not int or self.schema_version != CLUSTER_SCHEMA:
            raise ValueError("Unsupported cluster schema")
        for key in (self.cluster_id, self.administrator_id, self.run_id, self.model_id, self.coordinator_id):
            identifier(key)
        for value in (self.model_version, self.epoch, self.membership_version, self.minimum_replicas):
            counter(value, minimum=1)
        counter(self.committed_round)
        ids = {node.node_id for node in self.members}
        replicas = {node.node_id for node in self.members if {"coordinator", "standby"} & set(node.roles)}
        if (
            len(ids) != len(self.members) or not 1 <= len(ids) <= 64 or self.administrator_id in ids
            or not any(node.voter for node in self.members) or not 1 <= self.minimum_replicas <= len(replicas)
        ):
            raise ValueError("Invalid membership, administrator, or replica policy")
        self.member(self.coordinator_id, "coordinator")
        if self.committed_round > 0 and self.checkpoint is None:
            raise ValueError("Committed progress requires a checkpoint")
        if len(self.applied_update_ids) > MAX_JOBS or len(set(self.applied_update_ids)) != len(self.applied_update_ids):
            raise ValueError("Invalid applied update ledger")
        for update in self.applied_update_ids:
            identifier(update)
        if len(self.aborted_jobs) > MAX_JOBS or len({(job.epoch, job.job_id) for job in self.aborted_jobs}) != len(self.aborted_jobs):
            raise ValueError("Invalid aborted job metadata")
        for job in self.aborted_jobs:
            self.member(job.worker_id, "worker")
            if job.epoch > self.epoch or job.round_id > self.committed_round + 1:
                raise ValueError("Aborted job refers to a future epoch or round")

    def member(self, node_id: str, role: str) -> Node:
        for node in self.members:
            if node.node_id == node_id and role in node.roles:
                return node
        raise PermissionError(f"Node lacks {role} eligibility")


@dataclass(frozen=True)
class TransferAuthorization:
    administrator_id: str
    cluster_id: str
    run_id: str
    source_id: str
    target_id: str
    epoch: int
    membership_version: int
    checkpoint_sha256: str
    migration_fingerprint: str


class Coordinator:
    """Serialize decisions in a local simulation against a single authority instance."""

    def __init__(self, state: ClusterState) -> None:
        self.state = state
        self._accepting_jobs = True
        self._jobs: dict[str, Job] = {}
        self._updates: dict[str, str] = {}

    def _fence(self, node: str, epoch: int) -> None:
        if node != self.state.coordinator_id or type(epoch) is not int or epoch != self.state.epoch:
            raise PermissionError("Stale leadership epoch or coordinator")

    def _require_quorum(self, reachable: set[str]) -> None:
        voters = {node.node_id for node in self.state.members if node.voter}
        if len(voters & reachable) < len(voters) // 2 + 1:
            raise PermissionError("Quorum unavailable; pause and preserve committed progress")

    def issue(self, node: str, job: Job, *, reachable: set[str]) -> None:
        self._fence(node, job.epoch)
        self._require_quorum(reachable)
        self.state.member(job.worker_id, "worker")
        if not self._accepting_jobs or job.round_id != self.state.committed_round + 1:
            raise ValueError("Job issuance is paused or the round is invalid")
        if job.job_id in self._jobs or len(self._jobs) >= MAX_JOBS:
            raise ValueError("Duplicate job or round job limit reached")
        self._jobs[job.job_id] = job

    def accept(
        self, node: str, *, job: Job, update_id: str, worker_id: str, cluster_id: str, run_id: str,
        reachable: set[str],
    ) -> None:
        self._fence(node, job.epoch)
        self._require_quorum(reachable)
        identifier(update_id)
        if (cluster_id, run_id) != (self.state.cluster_id, self.state.run_id):
            raise ValueError("Update belongs to another cluster or run")
        if update_id in self._updates.values() or update_id in self.state.applied_update_ids:
            raise ValueError("Duplicate update ID")
        if self._jobs.get(job.job_id) != job or worker_id != job.worker_id or job.job_id in self._updates:
            raise ValueError("Update lacks a current, unfulfilled job assignment")
        self._updates[job.job_id] = update_id

    def commit(
        self, node: str, epoch: int, checkpoint: CheckpointRef, *, durable: dict[str, str], reachable: set[str],
    ) -> None:
        self._fence(node, epoch)
        self._require_quorum(reachable)
        if not self._jobs or self._jobs.keys() != self._updates.keys():
            raise ValueError("Complete the round before committing")
        if self.state.checkpoint is not None and checkpoint.step <= self.state.checkpoint.step:
            raise ValueError("Checkpoint step must advance")
        replicas = {node.node_id for node in self.state.members if {"coordinator", "standby"} & set(node.roles)}
        if sum(durable.get(replica) == checkpoint.sha256 for replica in replicas) < self.state.minimum_replicas:
            raise PermissionError("Checkpoint durability policy is unsatisfied")
        self.state = replace(
            self.state,
            checkpoint=checkpoint,
            committed_round=self.state.committed_round + 1,
            applied_update_ids=tuple(sorted((*self.state.applied_update_ids, *self._updates.values()))),
            aborted_jobs=(),
        )
        self._jobs.clear()
        self._updates.clear()

    def quiesce(self, node: str, epoch: int, *, abort_uncommitted: bool = False) -> None:
        self._fence(node, epoch)
        if abort_uncommitted:
            self.state = replace(self.state, aborted_jobs=(*self.state.aborted_jobs, *self._jobs.values()))
            self._jobs.clear()
            self._updates.clear()
        self._accepting_jobs = False

    def snapshot(self) -> ClusterState:
        if self._accepting_jobs or self._jobs or self.state.checkpoint is None:
            raise ValueError("Quiesce and commit or abort the current round before taking a migration snapshot")
        return self.state

    def transfer(
        self, authorization: TransferAuthorization, verified: VerifiedMigration, host_status: HostStatus,
        *, reachable: set[str],
    ) -> ClusterState:
        from indian_ai_lab.migration import VerifiedMigration

        self._require_quorum(reachable)
        state = self.snapshot()
        if not isinstance(verified, VerifiedMigration) or verified.state != state:
            raise ValueError("Verified migration state does not match the current coordinator snapshot")
        checkpoint = state.checkpoint
        assert checkpoint is not None
        target = authorization.target_id
        expected = TransferAuthorization(
            state.administrator_id, state.cluster_id, state.run_id, state.coordinator_id, target,
            state.epoch, state.membership_version, checkpoint.sha256, verified.fingerprint,
        )
        if type(authorization.epoch) is not int or type(authorization.membership_version) is not int or (
            authorization != expected or target == state.coordinator_id
        ):
            raise PermissionError("Transfer lacks matching administrator authorization")
        state.member(target, "coordinator")
        state.requirements.check(host_status, checkpoint.schema_version, checkpoint.size_bytes)
        self.state = replace(state, coordinator_id=target, epoch=state.epoch + 1)
        self._accepting_jobs = True
        return self.state
