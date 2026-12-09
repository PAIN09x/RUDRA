"""Versioned Connect HTTPS and trusted compute contracts."""

from __future__ import annotations

from dataclasses import InitVar, dataclass
from typing import Protocol

from indian_ai_lab.data_factory.config import is_hash
from indian_ai_lab.distributed.training import RunConfig, integer

VERSION = 1
WORKLOAD = "linear_fp64"
HEARTBEAT_SECONDS = 15
MAX_SESSION_SECONDS = 240
MAX_BROWSER_SESSION_SECONDS = 3600
OPERATIONS = frozenset({"claim", "model", "submit", "status", "policy"})
JOB_FIELDS = ("round", "epoch", "version", "slot", "attempt")


class Transport(Protocol):
    """A scoped request/response channel independent of coordinator storage."""

    def call(self, operation: str, payload: dict) -> dict: ...


@dataclass(frozen=True)
class Policy:
    duty: int
    seconds: int
    browser: InitVar[bool] = False

    def __post_init__(self, browser: bool) -> None:
        integer(self.duty, 10, 100)
        integer(self.seconds, 30, MAX_BROWSER_SESSION_SECONDS if browser else MAX_SESSION_SECONDS)


def check_token(token: object) -> str:
    if not is_hash(token):
        raise PermissionError("Enrollment credential is unavailable or invalid.")
    return token


def check_workload(config: dict) -> RunConfig:
    value = RunConfig(**config)
    if value.task != WORKLOAD:
        raise ValueError("Unsupported Connect workload.")
    return value
