"""Ask a controller's RTDE server (TCP 30004) for its version. Standard library only.

This is the one RTDE question ur_rtde gets wrong when the safety configuration
has not been confirmed: the controller answers with a text message instead of a
version, ur_rtde reads that as "PolyScope 0.0" and later fails with "Failed to
start RTDE data synchronization". Asking directly gives a clear answer.
"""

from __future__ import annotations

import socket
import struct
from dataclasses import dataclass

PORT = 30004
_REQUEST_PROTOCOL_VERSION = ord("V")
_GET_URCONTROL_VERSION = ord("v")
_TEXT_MESSAGE = ord("M")


@dataclass(frozen=True)
class RtdeProbe:
    version: tuple[int, int, int, int] | None   # major, minor, bugfix, build
    message: str | None                         # controller text message, if it sent one

    @property
    def safety_unconfirmed(self) -> bool:
        return self.message is not None and "not been confirmed" in self.message


def probe(host: str, timeout: float = 3.0) -> RtdeProbe:
    with socket.create_connection((host, PORT), timeout=timeout) as s:
        _send(s, _REQUEST_PROTOCOL_VERSION, struct.pack(">H", 2))
        _recv(s)  # accepted flag; v2 is supported by every e-Series controller
        _send(s, _GET_URCONTROL_VERSION)
        kind, body = _recv(s)
    if kind == _GET_URCONTROL_VERSION and len(body) >= 16:
        return RtdeProbe(version=struct.unpack(">IIII", body[:16]), message=None)
    if kind == _TEXT_MESSAGE:
        # protocol v2: message length (1 byte), message, source length, source, level
        n = body[0] if body else 0
        return RtdeProbe(version=None, message=body[1:1 + n].decode(errors="replace"))
    return RtdeProbe(version=None, message=f"unexpected RTDE reply type {chr(kind)!r}")


def _send(s: socket.socket, kind: int, payload: bytes = b"") -> None:
    s.sendall(struct.pack(">HB", 3 + len(payload), kind) + payload)


def _recv(s: socket.socket) -> tuple[int, bytes]:
    size, kind = struct.unpack(">HB", _read(s, 3))
    return kind, _read(s, size - 3)


def _read(s: socket.socket, n: int) -> bytes:
    buf = b""
    while len(buf) < n:
        chunk = s.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("RTDE server closed the connection")
        buf += chunk
    return buf
