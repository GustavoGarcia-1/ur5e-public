"""Stream joint targets to an arm with servoJ, inside the same limits as ordinary moves.

This is the path that replayed motions use now and that teleop and policies
will use later:

    with urcell.open_arm("arm1", control=True) as arm:
        with arm.stream(hz=125) as s:
            for q in targets:            # call send() once per tick, i.e. at hz
                s.send(q)
            s.settle(targets[-1])

Every tick the commanded position moves toward the target:
  - no faster than max_joint_speed and with no more than max_joint_accel
    (arms.yaml), braking early so it can stop exactly at the target;
  - never below the floor (min_height in arms.yaml);
  - only while the safety mode is NORMAL/REDUCED and the control script runs.
A target more than MAX_JUMP away from the last command is refused outright:
that is a bug (wrong units, a stale or skipped target), not a motion.
Leaving the with-block for any reason (done, error, Ctrl-C) decelerates the
arm with servoStop.
"""

from __future__ import annotations

import contextlib
import math
import threading
import time
from typing import TYPE_CHECKING, Sequence

import numpy as np

from .arm import CAN_MOVE, Cancelled, LimitError, MotionError, check_joints
from .kinematics import lowest_point

if TYPE_CHECKING:
    from .arm import Arm

MAX_JUMP = math.radians(20)
LOOKAHEAD = 0.1      # s: servoJ smoothing, 0.03..0.2
GAIN = 300           # servoJ proportional gain, 100..2000
SETTLED_TOL = math.radians(0.05)   # settle(): arm within this of the target...
SETTLED_SPEED = 1e-3               # ...and every joint slower than this (rad/s)
JOINTS = ("base", "shoulder", "elbow", "wrist 1", "wrist 2", "wrist 3")


def limit_step(q: np.ndarray, v: np.ndarray, target: np.ndarray, dt: float,
               vmax: float, amax: float) -> tuple[np.ndarray, np.ndarray]:
    """One tick toward target, per joint: |v| <= vmax, |dv/dt| <= amax, and slow
    enough to stop at the target without overshooting. Returns (next q, its velocity)."""
    err = target - q
    # Fastest speed that can still stop at the target, decelerating amax*dt per tick:
    # stopping distance from v is v^2/(2 amax) + v dt/2, solved for v.
    h = amax * dt / 2.0
    v_stop = np.sqrt(h * h + 2.0 * amax * np.abs(err)) - h
    vlim = np.minimum(vmax, v_stop)
    v_want = np.clip(err / dt, -vlim, vlim)
    v_new = np.clip(v_want, v - amax * dt, v + amax * dt)
    return q + v_new * dt, v_new


class Streamer:
    """Made by Arm.stream(); not meant to be created directly."""

    def __init__(self, arm: "Arm", hz: float):
        if not 10.0 <= hz <= 500.0:
            raise LimitError(f"stream rate {hz} Hz: use 10..500 (125 is a good default)")
        self.arm = arm
        self.dt = 1.0 / hz
        m = arm.cfg.motion
        self.vmax, self.amax = m.max_joint_speed, m.max_joint_accel
        self.floor = arm.cfg.min_height
        self.q = arm.joints()           # last commanded position
        self.v = np.zeros(6)            # its velocity
        self.ticks = 0
        self._next = 0.0                # monotonic time of the next tick
        self._last = 0.0                # monotonic time of the last command
        # For a stream that shares the arm with other threads (./ur gui): every controller
        # call is made holding `lock` (never while waiting for the tick), and `cancel` is
        # checked under it first, so once a STOP has taken the lock and stopped the arm,
        # nothing more is sent.
        self.lock: contextlib.AbstractContextManager = contextlib.nullcontext()
        self.cancel: threading.Event | None = None

    def send(self, target: Sequence[float], exact: bool = False) -> None:
        """Wait for the next tick, then command one step toward target (rad).

        Pacing uses this process's own clock (ur_rtde's waitPeriod paces at the
        control interface's rate, not this stream's). Each step is also sized by
        the time that really passed since the last one, never more than one tick,
        so calling send() too often cannot make the arm faster than the caps.

        exact=True is for callers that already produce a smooth setpoint every tick
        (a policy's own command filter). The target is commanded as it is, without
        the braking shaping, which would make a moving setpoint trail by its stopping
        distance (v^2/2a). A step faster than max_joint_speed is refused, not slowed.
        Acceleration is then the caller's job. The floor, safety-mode and jump
        checks still run.
        """
        ctl = self.arm.ctl
        target = check_joints(target)
        jump = np.abs(target - self.q)
        if np.max(jump) > MAX_JUMP:
            j = int(np.argmax(jump))
            raise MotionError(f"{self.arm.name}: target jumped {math.degrees(jump[j]):.1f} deg on {JOINTS[j]} "
                              f"from the last command (limit {math.degrees(MAX_JUMP):.0f}); refusing")
        now = time.monotonic()
        if self.ticks:
            if now < self._next:
                time.sleep(self._next - now)
                now = time.monotonic()
            step_dt = min(now - self._last, self.dt)
        else:
            self._next = now
            step_dt = self.dt
        if exact:
            speed = np.abs(target - self.q) / self.dt
            if np.max(speed) > self.vmax * (1 + 1e-6):
                j = int(np.argmax(speed))
                raise LimitError(f"{self.arm.name}: stream step is {speed[j]:.2f} rad/s on {JOINTS[j]}, "
                                 f"above max_joint_speed {self.vmax} in arms.yaml; refusing")
            q, v = target, (target - self.q) / self.dt
        else:
            q, v = limit_step(self.q, self.v, target, step_dt, self.vmax, self.amax)
        if self.floor is not None:
            h, point = lowest_point(q, self.arm.cfg.tool)
            if h < self.floor:
                raise LimitError(f"{self.arm.name}: the stream would take the arm's surface at the {point} "
                                 f"to {h * 1000:.0f} mm, below min_height {self.floor * 1000:.0f} mm")
        with self.lock:
            if self.cancel is not None and self.cancel.is_set():
                raise Cancelled(f"{self.arm.name}: stopped")
            if self.arm.safety_mode() not in CAN_MOVE or not ctl.isProgramRunning():
                self.arm._raise_why_stopped()
            if not ctl.servoJ(q.tolist(), 0.0, 0.0, self.dt, LOOKAHEAD, GAIN):
                raise MotionError(f"{self.arm.name}: controller refused servoJ")
        self.q, self.v = q, v
        self.ticks += 1
        self._last = now
        self._next = max(self._next + self.dt, now)   # if we fell behind, don't burst to catch up

    def settle(self, target: Sequence[float], timeout: float = 10.0) -> None:
        """Keep sending target until the arm itself (not just the command) is on it and still.

        The arm trails the command (servoJ smoothing, and more so with the pendant's
        speed slider turned down), so returning when the command arrives would leave
        it short once the stream ends and servoStop brakes it where it is.
        """
        target = check_joints(target)
        deadline = time.monotonic() + timeout
        while True:
            if np.max(np.abs(target - self.q)) <= 1e-5 and np.max(np.abs(self.v)) <= 1e-4:
                with self.lock:
                    off = float(np.max(np.abs(self.arm.joints() - target)))
                    still = np.max(np.abs(self.arm.rx.getActualQd())) <= SETTLED_SPEED
                if off <= SETTLED_TOL and still:
                    return
            if time.monotonic() > deadline:
                with self.lock:
                    off = float(np.max(np.abs(self.arm.joints() - target)))
                raise MotionError(f"{self.arm.name}: still {math.degrees(off):.2f} deg from the final target "
                                  f"after {timeout:.0f} s")
            self.send(target)
