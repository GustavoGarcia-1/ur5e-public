"""Minimal client for the UR Dashboard Server (TCP 29999). Standard library only.

The dashboard is the "buttons" interface: power, brakes, protective-stop
unlock, stop, and status queries. It never moves the arm along a path.
"""

from __future__ import annotations

import socket
import time

PORT = 29999

# Robot is powered and brakes are released.
RUNNING = "RUNNING"


class DashboardError(RuntimeError):
    """The dashboard refused a command or answered unexpectedly."""


class Dashboard:
    def __init__(self, host: str, port: int = PORT, timeout: float = 3.0):
        self.host = host
        try:
            self._sock = socket.create_connection((host, port), timeout=timeout)
        except OSError as e:
            raise DashboardError(f"cannot reach the dashboard at {host}:{port} ({e})") from None
        self._file = self._sock.makefile("rb")
        self.banner = self._readline()

    # ------------------------------------------------------------------ plumbing

    def _readline(self) -> str:
        try:
            line = self._file.readline()
        except OSError as e:
            raise DashboardError(f"{self.host}: dashboard read failed ({e})") from None
        if not line:
            raise DashboardError(f"{self.host}: dashboard closed the connection")
        return line.decode(errors="replace").strip()

    def send(self, command: str) -> str:
        """Send one raw dashboard command and return its one-line reply."""
        try:
            self._sock.sendall(command.encode() + b"\n")
        except OSError as e:
            raise DashboardError(f"{self.host}: dashboard send failed ({e})") from None
        return self._readline()

    def close(self) -> None:
        try:
            self._file.close()
            self._sock.close()
        except OSError:
            pass

    def __enter__(self) -> Dashboard:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ------------------------------------------------------------------ queries

    def robot_mode(self) -> str:
        """POWER_OFF, BOOTING, POWER_ON, IDLE, RUNNING, ... ("Robotmode: RUNNING")."""
        return _after_colon(self.send("robotmode"))

    def safety_status(self) -> str:
        """NORMAL, REDUCED, PROTECTIVE_STOP, ROBOT_EMERGENCY_STOP, ..."""
        return _after_colon(self.send("safetystatus"))

    def program_state(self) -> str:
        """STOPPED, PLAYING or PAUSED ("STOPPED <unnamed>")."""
        return self.send("programState").split(" ", 1)[0]

    def is_remote_control(self) -> bool | None:
        """True/False on PolyScope >= 5.6; None if the controller doesn't know the command."""
        reply = self.send("is in remote control").lower()
        if reply in ("true", "false"):
            return reply == "true"
        return None

    def model(self) -> str:
        return self.send("get robot model")

    def serial(self) -> str:
        return self.send("get serial number")

    def polyscope_version(self) -> str:
        return self.send("PolyscopeVersion")

    # ------------------------------------------------------------------ actions

    def _expect(self, command: str, *ok_prefixes: str) -> str:
        reply = self.send(command)
        if not any(reply.lower().startswith(p.lower()) for p in ok_prefixes):
            hint = ""
            if "remote" in reply.lower() or "local" in reply.lower() or "not allowed" in reply.lower():
                hint = " (is the pendant in Remote Control mode?)"
            raise DashboardError(f"{self.host}: {command!r} refused: {reply}{hint}")
        return reply

    def power_on(self, timeout: float = 60.0) -> None:
        """Power on and wait for IDLE (brakes still on). No-op if already powered."""
        if self.robot_mode() in ("IDLE", RUNNING):
            return
        self._expect("power on", "Powering on")
        self.wait_mode(("IDLE", RUNNING), timeout)

    def brake_release(self, timeout: float = 30.0) -> None:
        """Release the brakes and wait for RUNNING. The joints click and may shift slightly."""
        if self.robot_mode() == RUNNING:
            return
        self._expect("brake release", "Brake releasing")
        self.wait_mode((RUNNING,), timeout)

    def power_off(self) -> None:
        self._expect("power off", "Powering off")

    def unlock_protective_stop(self) -> str:
        return self._expect("unlock protective stop", "Protective stop releasing")

    def close_safety_popup(self) -> str:
        return self.send("close safety popup")

    def stop(self) -> str:
        """Stop whatever program is running, including a ur_rtde control script."""
        return self._expect("stop", "Stopped")

    def wait_mode(self, modes: tuple[str, ...], timeout: float) -> str:
        deadline = time.monotonic() + timeout
        mode = self.robot_mode()
        while mode not in modes:
            if time.monotonic() > deadline:
                raise DashboardError(
                    f"{self.host}: robot mode is {mode} after {timeout:.0f}s, wanted {' or '.join(modes)}")
            time.sleep(0.25)
            mode = self.robot_mode()
        return mode


def _after_colon(reply: str) -> str:
    return reply.split(":", 1)[1].strip() if ":" in reply else reply.strip()
