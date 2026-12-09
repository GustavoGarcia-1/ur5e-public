"""DH-Robotics PGEA-50-26 gripper over USB-RS485 (Modbus RTU): command line.

    python gripper.py status            # read-only
    python gripper.py init              # calibrates: the fingers open and close
    python gripper.py open | close
    python gripper.py move N            # N = 0 (closed) .. 1000 (open)

The Gripper class lives in urcell/gripper.py (also used by ./ur gui); see there
for the wiring and safety notes.
"""

from __future__ import annotations

import argparse
import sys

import minimalmodbus
import serial

from urcell.gripper import DEFAULT_PORT, GRIP_STATES, INIT_STATES, Gripper, GripperError

__all__ = ["Gripper", "GripperError", "main"]


def _report(g: Gripper) -> str:
    i, s, p = g.init_state(), g.state(), g.position()
    return (f"init {i} ({INIT_STATES.get(i, '?')}), grip state {s} ({GRIP_STATES.get(s, '?')}), "
            f"position {p}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="DH PGEA-50-26 gripper over Modbus RTU")
    ap.add_argument("command", choices=["status", "init", "open", "close", "move"])
    ap.add_argument("pos", nargs="?", type=int, help="for move: 0 (closed) .. 1000 (open)")
    ap.add_argument("--port", default=DEFAULT_PORT)
    ap.add_argument("--id", type=int, default=1)
    ap.add_argument("--baud", type=int, default=115200)
    a = ap.parse_args(argv)
    if (a.command == "move") != (a.pos is not None):
        ap.error("move takes a position 0..1000; the other commands take none")
    try:
        with Gripper(a.port, a.id, a.baud) as g:
            if a.command == "init":
                g.init()
            elif a.command == "open":
                g.open()
            elif a.command == "close":
                g.close()
            elif a.command == "move":
                g.move(a.pos)
            print(_report(g))
    except (GripperError, minimalmodbus.ModbusException, serial.SerialException) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
