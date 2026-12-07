"""Approved-peer TLS transport settings for the private RUDRA pilot."""

from __future__ import annotations

import ipaddress
import socket
import ssl
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path

from indian_ai_lab.utils.validation import load_json_config

OVERLAY = ipaddress.ip_network("100.64.0.0/10")


def overlay_address(ip: str) -> str:
    address = ipaddress.ip_address(ip)
    if address not in OVERLAY or str(address) != ip:
        raise ValueError("Private transport requires an approved IPv4 overlay address")
    return ip


def port_number(port: int) -> int:
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError("Private transport requires a fixed unprivileged port")
    return port


@dataclass(frozen=True)
class PrivateListener:
    bind: str
    port: int
    peers: frozenset[str]
    tls: ssl.SSLContext

    @classmethod
    def load(cls, path: Path) -> PrivateListener:
        settings = load_json_config(path)
        if set(settings) != {"bind", "port", "peers", "certificate", "private_key"}:
            raise ValueError("Invalid private coordinator configuration")
        peers = settings["peers"]
        if not isinstance(peers, list) or not 1 <= len(peers) <= 8:
            raise ValueError("Provide one to eight explicitly approved peer addresses")
        bind = overlay_address(settings["bind"])
        approved = frozenset(overlay_address(peer) for peer in peers)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_3
        context.load_cert_chain(path.parent / settings["certificate"], path.parent / settings["private_key"])
        return cls(bind, port_number(settings["port"]), approved, context)


@dataclass(frozen=True)
class PrivatePeer:
    address: str
    port: int
    tls: ssl.SSLContext

    @classmethod
    def load(cls, path: Path) -> PrivatePeer:
        settings = load_json_config(path)
        if set(settings) != {"address", "port", "ca_certificate"}:
            raise ValueError("Invalid private worker connection configuration")
        context = ssl.create_default_context(cafile=path.parent / settings["ca_certificate"])
        context.minimum_version = ssl.TLSVersion.TLSv1_3
        return cls(overlay_address(settings["address"]), port_number(settings["port"]), context)

    def connect(self) -> ssl.SSLSocket:
        plain = socket.create_connection((self.address, self.port), timeout=3.0)
        try:
            return self.tls.wrap_socket(plain, server_hostname=self.address)
        except BaseException:
            plain.close()
            raise


class PeerRate:
    """Bound each approved address's total accepted connections."""

    def __init__(self) -> None:
        self.windows = defaultdict(deque)

    def allow(self, peer: str) -> bool:
        now = time.monotonic()
        window = self.windows[peer]
        while window and now - window[0] >= 10:
            window.popleft()
        if len(window) >= 250:
            return False
        window.append(now)
        return True
