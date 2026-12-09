"""DH-Robotics PGEA-50-26 gripper over USB-RS485 (Modbus RTU), and a simulated one.

Wiring: gripper 24 V / GND from the UR5e control box; RS485 A/B to the USB-RS485
module, and the module's GND to the control box 0 V.

Safety: only the four command registers (init, force, position, speed) are ever
written; never the ID, baud, IO mode or save-to-flash registers. Force and speed
are capped at 30 % and written before the first motion of every session (the
gripper may power up with higher values). Constructing a Gripper sends nothing.
Every wait has a timeout, and nothing is retried. Each Modbus transaction holds
a lock, so a GUI's status poller and its buttons can share one Gripper.

Measured on arm1's gripper (2026-12-06): 1000 is fully open; closing on nothing
stops at about 30 with grip state 2 ("gripped"), because the fingertips touch.
Before init the grip state reads 65535 (-1) and the position is meaningless.
"""

from __future__ import annotations

import threading
import time

DEFAULT_PORT = "/dev/serial/by-id/usb-MACROSILICON_USB_Serial_3E0a02ae-if00-port0"

REG_INIT, REG_FORCE, REG_POSITION, REG_SPEED = 0x0100, 0x0101, 0x0103, 0x0104
REG_INIT_STATE, REG_GRIP_STATE, REG_ACTUAL = 0x0200, 0x0201, 0x0202
WRITABLE = frozenset({REG_INIT, REG_FORCE, REG_POSITION, REG_SPEED})

OPEN, CLOSED = 1000, 0
STROKE_MM = 26.0                    # PGEA-50-26 total stroke
FORCE_MIN, SPEED_MIN = 20, 1        # the gripper's own minimums (%)
FORCE_CAP, SPEED_CAP = 30, 30       # ours
SIM_OBJECT = 500                    # --sim task sequences: simulated grippers close on a pretend object here
EMPTY_BELOW = 80                    # a close that stops below this has nothing between the fingers
                                    # (they meet at ~30, which also reads "gripped")

INIT_STATES = {0: "not initialized", 1: "initialized", 2: "initializing"}
GRIP_STATES = {0: "moving", 1: "reached", 2: "gripped", 3: "dropped", -1: "error / not initialized"}


class GripperError(RuntimeError):
    pass


def _clamp(x: float, lo: int, hi: int) -> int:
    return int(min(max(round(x), lo), hi))


class Gripper:
    def __init__(self, port: str = DEFAULT_PORT, slave_id: int = 1, baud: int = 115200, timeout: float = 0.3,
                 *, instrument=None):
        self._lock = threading.Lock()
        if instrument is not None:            # tests: anything with read_register / write_register
            self._m = instrument
        else:
            import minimalmodbus
            import serial
            self._m = minimalmodbus.Instrument(port, slave_id, mode=minimalmodbus.MODE_RTU,
                                               close_port_after_each_call=False)
            s = self._m.serial
            s.baudrate, s.bytesize, s.parity, s.stopbits, s.timeout = baud, 8, serial.PARITY_NONE, 1, timeout
            self._m.clear_buffers_before_each_transaction = True
        self.port = port
        self.force, self.speed = FORCE_CAP, SPEED_CAP
        self._limits_sent = False

    @classmethod
    def from_config(cls, g) -> Gripper:
        """From an arms.yaml gripper entry (urcell.config.GripperConfig)."""
        return cls(g.port, g.slave_id, g.baud)

    # ------------------------------------------------------------------ io

    def _read(self, reg: int) -> int:
        with self._lock:
            return self._m.read_register(reg, 0, functioncode=3, signed=True)

    def _write(self, reg: int, value: int) -> None:
        if reg not in WRITABLE:
            raise GripperError(f"refusing to write register 0x{reg:04X}")
        with self._lock:
            self._m.write_register(reg, int(value), 0, functioncode=6)

    def close_port(self) -> None:
        with self._lock:
            self._m.serial.close()

    def __enter__(self) -> Gripper:
        return self

    def __exit__(self, *exc) -> None:
        self.close_port()

    # ------------------------------------------------------------------ state (read-only)

    def init_state(self) -> int:
        """0 not initialized, 1 initialized, 2 initializing."""
        return self._read(REG_INIT_STATE)

    def state(self) -> int:
        """0 moving, 1 reached, 2 gripped, 3 dropped, -1 error / not initialized."""
        return self._read(REG_GRIP_STATE)

    def position(self) -> int:
        """Actual opening, 0 (closed) .. 1000 (open). Meaningless before init()."""
        return self._read(REG_ACTUAL)

    def status(self) -> dict:
        return {"init": self.init_state(), "state": self.state(), "position": self.position(),
                "force": self.force, "speed": self.speed}

    # ------------------------------------------------------------------ settings (no motion)

    def set_force(self, pct: float) -> int:
        self.force = _clamp(pct, FORCE_MIN, FORCE_CAP)
        self._write(REG_FORCE, self.force)
        return self.force

    def set_speed(self, pct: float) -> int:
        self.speed = _clamp(pct, SPEED_MIN, SPEED_CAP)
        self._write(REG_SPEED, self.speed)
        return self.speed

    def _send_limits(self) -> None:
        self.set_force(self.force)
        self.set_speed(self.speed)
        self._limits_sent = True

    # ------------------------------------------------------------------ motion

    def init(self, wait: bool = True, timeout: float = 10.0) -> None:
        """Calibrate the stroke. THE FINGERS MOVE (open and close)."""
        self._send_limits()
        self._write(REG_INIT, 1)
        if not wait:
            return
        time.sleep(0.5)
        deadline = time.monotonic() + timeout
        while (s := self.init_state()) != 1:
            if time.monotonic() > deadline:
                raise GripperError(f"init not done after {timeout:.0f} s (init state {s}: {INIT_STATES.get(s, '?')})")
            time.sleep(0.1)

    def move(self, pos: float, wait: bool = True, timeout: float = 5.0) -> int:
        """Go to pos, 0 (closed) .. 1000 (open). Returns the grip state (with wait=True). THE FINGERS MOVE."""
        if (s := self.init_state()) != 1:
            raise GripperError(f"gripper is {INIT_STATES.get(s, s)}; run init first")
        if not self._limits_sent:
            self._send_limits()
        self._write(REG_POSITION, _clamp(pos, CLOSED, OPEN))
        if not wait:
            return 0
        time.sleep(0.2)
        deadline = time.monotonic() + timeout
        while (s := self.state()) not in (1, 2, 3):
            if s == -1:
                raise GripperError("gripper reports an error (grip state -1)")
            if time.monotonic() > deadline:
                raise GripperError(f"still moving after {timeout:.0f} s")
            time.sleep(0.05)
        return s

    def open(self, **kw) -> int:
        return self.move(OPEN, **kw)

    def close(self, **kw) -> int:
        return self.move(CLOSED, **kw)

    def stop(self) -> None:
        """Halt a moving gripper where it is (re-targets the current position). A gripper that
        isn't moving is left alone, so one that is holding something keeps holding it."""
        if self.init_state() == 1 and self.state() == 0:
            self._write(REG_POSITION, _clamp(self.position(), CLOSED, OPEN))


class SimGripper:
    """Stand-in with the real gripper's interface and observed behaviour, for --sim."""

    TOUCH = 30            # where the fingertips meet
    FULL_STROKE_S = 0.8   # open -> closed at speed 100 %

    def __init__(self, *_, object_pos: int | None = None, **__):
        """object_pos: pretend an object sits between the fingers, so closing past this stops
        there and reads "gripped" (for testing grasp checks). None: closing meets at TOUCH."""
        self.object_pos = object_pos
        self.port = "simulated" + (f" (holds a {object_pos / 1000 * STROKE_MM:.0f} mm object)" if object_pos else "")
        self.force, self.speed = FORCE_CAP, SPEED_CAP
        self._init, self._init_done = 0, 0.0
        self._pos, self._from, self._to, self._t0, self._dur = 500.0, 500.0, 500.0, 0.0, 0.0

    @classmethod
    def from_config(cls, g) -> SimGripper:
        return cls()

    def close_port(self) -> None:
        pass

    def __enter__(self) -> SimGripper:
        return self

    def __exit__(self, *exc) -> None:
        pass

    def _now_pos(self) -> float:
        if self._dur <= 0:
            return self._to
        f = min(1.0, (time.monotonic() - self._t0) / self._dur)
        return self._from + f * (self._to - self._from)

    def _stop_at(self, here: float, target: float) -> float:
        if self.object_pos is not None and here >= self.object_pos > target:
            return self.object_pos
        return max(target, self.TOUCH)

    def _go(self, target: float) -> None:
        here = self._now_pos()
        self._from, self._to, self._t0 = here, self._stop_at(here, target), time.monotonic()
        self._cmd = target
        self._dur = abs(self._to - here) / 1000 * self.FULL_STROKE_S * 100 / self.speed

    def init_state(self) -> int:
        if self._init == 2 and time.monotonic() >= self._init_done:
            self._init = 1
        return self._init

    def state(self) -> int:
        if self.init_state() != 1:
            return -1
        if self._now_pos() != self._to:
            return 0
        return 2 if self._to > getattr(self, "_cmd", self._to) or self._to <= self.TOUCH else 1

    def position(self) -> int:
        return int(round(self._now_pos()))

    def status(self) -> dict:
        return {"init": self.init_state(), "state": self.state(), "position": self.position(),
                "force": self.force, "speed": self.speed}

    def set_force(self, pct: float) -> int:
        self.force = _clamp(pct, FORCE_MIN, FORCE_CAP)
        return self.force

    def set_speed(self, pct: float) -> int:
        self.speed = _clamp(pct, SPEED_MIN, SPEED_CAP)
        return self.speed

    def init(self, wait: bool = True, timeout: float = 10.0) -> None:
        self._init, self._init_done = 2, time.monotonic() + 1.0
        self._from = self._to = self._pos = self._cmd = OPEN
        self._dur = 0.0
        if wait:
            time.sleep(1.0)

    def move(self, pos: float, wait: bool = True, timeout: float = 5.0) -> int:
        if (s := self.init_state()) != 1:
            raise GripperError(f"gripper is {INIT_STATES.get(s, s)}; run init first")
        self._go(_clamp(pos, CLOSED, OPEN))
        if wait:
            time.sleep(self._dur)
            return self.state()
        return 0

    def open(self, **kw) -> int:
        return self.move(OPEN, **kw)

    def close(self, **kw) -> int:
        return self.move(CLOSED, **kw)

    def stop(self) -> None:
        if self.init_state() == 1 and self.state() == 0:
            here = self._now_pos()
            self._from = self._to = here
            self._dur = 0.0


def open_gripper(cfg, sim: bool, sim_object: int | None = None):
    """The gripper an arms.yaml arm entry describes: real, or simulated with --sim (holding a
    pretend object at sim_object, if given). None if it has none."""
    if cfg.gripper is None:
        return None
    return SimGripper(object_pos=sim_object) if sim else Gripper.from_config(cfg.gripper)
