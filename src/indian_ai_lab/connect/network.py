"""Discover an approved provider route without creating network permissions."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from email.message import Message
from pathlib import Path
from typing import Protocol

from indian_ai_lab.distributed.private_network import overlay_address


class Ingress(Protocol):
    origin: str

    def accepts(self, headers: Message) -> bool: ...

    def ready(self, backend: str) -> bool: ...


def _tailscale() -> str:
    command = shutil.which("tailscale")
    if command is None and os.name == "nt":
        command = str(Path(os.environ["ProgramFiles"]) / "Tailscale" / "tailscale.exe")
    if command is None:
        raise RuntimeError("Install and authorize the overlay on the founder computer.")
    return command


@dataclass(frozen=True)
class TailscaleIngress:
    host: str
    peer: str
    login: str
    local_ip: str
    peer_online: bool

    @property
    def origin(self) -> str:
        return f"https://{self.host}"

    def accepts(self, headers: Message) -> bool:
        return (
            headers.get_all("Host", []) == [self.host]
            and headers.get_all("X-Forwarded-Proto", []) == ["https"]
            and headers.get_all("X-Forwarded-For", []) == [self.peer]
            and headers.get_all("Tailscale-User-Login", []) == [self.login]
        )

    def ready(self, backend: str) -> bool:
        """Confirm that only the worker listener is mapped on private HTTPS."""
        try:
            serve = json.loads(subprocess.check_output([_tailscale(), "serve", "status", "--json"], timeout=3))
            address = f"{self.host}:443"
            configurations = [serve, *serve.get("Foreground", {}).values()]
            routes = [config for config in configurations if "443" in config.get("TCP", {})]
            if len(routes) != 1 or any(config.get("AllowFunnel", {}).get(address) for config in configurations):
                return False
            chosen = routes[0]
            handlers = chosen["Web"][address]["Handlers"]
            if set(handlers) != {"/"} or chosen["TCP"]["443"] != {"HTTPS": True}:
                return False
            route = handlers["/"]
            return set(route) == {"Proxy"} and route["Proxy"] in (backend, backend + "/")
        except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError, AttributeError, RuntimeError):
            return False

    @classmethod
    def discover(cls, peer_name: str) -> TailscaleIngress:
        snapshot = json.loads(subprocess.check_output([_tailscale(), "status", "--json"], timeout=8))
        if snapshot.get("BackendState") != "Running":
            raise RuntimeError("The founder overlay must be running.")
        approved_name = peer_name.strip().casefold()
        peers = [
            item for item in (snapshot.get("Peer") or {}).values()
            if approved_name in (item["HostName"].casefold(), item["DNSName"].partition(".")[0].casefold())
        ]
        if len(peers) != 1:
            raise ValueError("Use the unique approved peer device name shown in Tailscale status.")
        machine, friend = snapshot["Self"], peers[0]
        hostname = machine["DNSName"].rstrip(".").lower()
        if not re.fullmatch(r"[a-z0-9-]+\.[a-z0-9-]+\.ts\.net", hostname):
            raise ValueError("The founder device needs a verified MagicDNS name.")
        login = snapshot["User"][str(friend["UserID"])]["LoginName"]
        return cls(hostname, cls._ipv4(friend), login, cls._ipv4(machine), friend["Online"])

    @staticmethod
    def _ipv4(node: dict) -> str:
        valid = [ip for ip in node["TailscaleIPs"] if ":" not in ip]
        if len(valid) != 1:
            raise ValueError("The approved device needs one overlay IPv4 address.")
        return overlay_address(valid[0])
