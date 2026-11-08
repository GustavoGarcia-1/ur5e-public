import socket
import threading

import pytest

from urcell.dashboard import Dashboard, DashboardError


class FakeDashboard:
    """A tiny dashboard server that walks POWER_OFF -> IDLE -> RUNNING."""

    def __init__(self, refuse_power: bool = False):
        self.mode = "POWER_OFF"
        self.refuse_power = refuse_power
        self.received: list[str] = []
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(1)
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        conn, _ = self.sock.accept()
        f = conn.makefile("rwb")
        f.write(b"Connected: Universal Robots Dashboard Server\n"); f.flush()
        for line in f:
            cmd = line.decode().strip()
            self.received.append(cmd)
            if cmd == "robotmode":
                reply = f"Robotmode: {self.mode}"
            elif cmd == "power on":
                if self.refuse_power:
                    reply = "The command is not allowed while the robot is in local control"
                else:
                    reply, self.mode = "Powering on", "IDLE"
            elif cmd == "brake release":
                reply, self.mode = "Brake releasing", "RUNNING"
            elif cmd == "safetystatus":
                reply = "Safetystatus: PROTECTIVE_STOP"
            elif cmd == "is in remote control":
                reply = "false"
            elif cmd == "programState":
                reply = "STOPPED <unnamed>"
            else:
                reply = f"could not understand: '{cmd}'"
            f.write(reply.encode() + b"\n"); f.flush()


def test_queries_parse():
    srv = FakeDashboard()
    with Dashboard("127.0.0.1", srv.port) as d:
        assert d.banner.startswith("Connected")
        assert d.robot_mode() == "POWER_OFF"
        assert d.safety_status() == "PROTECTIVE_STOP"
        assert d.is_remote_control() is False
        assert d.program_state() == "STOPPED"


def test_power_on_and_brake_release_wait_for_modes():
    srv = FakeDashboard()
    with Dashboard("127.0.0.1", srv.port) as d:
        d.power_on(timeout=2)
        d.brake_release(timeout=2)
        assert d.robot_mode() == "RUNNING"
        d.power_on(timeout=2)            # already powered: no command sent
    assert srv.received.count("power on") == 1


def test_refusal_mentions_remote_mode():
    srv = FakeDashboard(refuse_power=True)
    with Dashboard("127.0.0.1", srv.port) as d:
        with pytest.raises(DashboardError, match="Remote Control"):
            d.power_on(timeout=1)


def test_unreachable_host_is_a_dashboard_error():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    with pytest.raises(DashboardError, match="cannot reach"):
        Dashboard("127.0.0.1", port, timeout=0.5)
