"""Recorded joint motions: teach one by hand in freedrive, then play it back.

Files live in motions/<arm>/<name>.csv (degrees, one row per sample), so they
can be read, plotted or edited anywhere. Motions recorded against the
simulators go to motions.sim/ and are never played on a real arm. An optional
8th column holds the gripper target in effect at each sample (0 closed ..
1000 open; -1 = none commanded yet).

Playback puts the gripper where it was when recording started, moves the arm
to the motion's start with an ordinary joint move, then streams the recording
through urcell.stream at the original speed (or scaled with speed=), sending
each gripper command at the moment it was given. Before anything moves, the
whole motion is checked: joint range, speed against max_joint_speed, the floor
(min_height) and the controller's own limits.
"""

from __future__ import annotations

import contextlib
import math
import os
import queue
import re
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .arm import JOINT_LIMIT, Cancelled, LimitError, MotionError
from .config import REPO_ROOT
from .kinematics import lowest_on_path

if TYPE_CHECKING:
    from .arm import Arm

REAL_DIR = REPO_ROOT / "motions"
SIM_DIR = REPO_ROOT / "motions.sim"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
COLUMNS = "t,base,shoulder,elbow,wrist1,wrist2,wrist3"
GRIPPER_COLUMN = "gripper"
NO_GRIPPER = -1
JOINTS = ("base", "shoulder", "elbow", "wrist 1", "wrist 2", "wrist 3")
PLAY_HZ = 125.0


class MotionFileError(KeyError):
    def __str__(self) -> str:
        return str(self.args[0])


@dataclass
class Motion:
    arm: str
    name: str
    t: np.ndarray       # s, starting at 0
    q: np.ndarray       # (N, 6) rad
    g: np.ndarray | None = None   # (N,) gripper target, 0..1000, NO_GRIPPER before the first one

    @property
    def duration(self) -> float:
        return float(self.t[-1]) if len(self.t) else 0.0


@dataclass
class PlayPlan:
    targets: np.ndarray        # (M, 6) rad, one per tick at PLAY_HZ
    duration: float            # s
    peak_speed: float          # rad/s, fastest joint
    peak_joint: str
    lowest_mm: float
    lowest_point: str
    gripper: np.ndarray | None = None   # (M,) gripper target per tick, or None if the motion has none
    gripper_moves: int = 0              # commands sent during playback (after the start one)


class MotionStore:
    def __init__(self, root: str | os.PathLike):
        self.root = Path(root)

    def path(self, arm: str, name: str) -> Path:
        return self.root / arm / f"{name}.csv"

    def names(self, arm: str) -> list[str]:
        d = self.root / arm
        return sorted(p.stem for p in d.glob("*.csv")) if d.is_dir() else []

    def exists(self, arm: str, name: str) -> bool:
        return self.path(arm, name).exists()

    def save(self, m: Motion, hz: float) -> Path:
        if not NAME_RE.match(m.name):
            raise MotionFileError(f"motion name {m.name!r}: use letters, digits, _ and -")
        p = self.path(m.arm, m.name)
        p.parent.mkdir(parents=True, exist_ok=True)
        g = _gripper_or_none(m.g)
        header = (f"{m.arm} '{m.name}', recorded {datetime.now():%Y-%m-%d %H:%M} at {hz:g} Hz; "
                  f"joint angles in degrees"
                  + ("; gripper target 0 closed .. 1000 open, -1 none yet" if g is not None else "")
                  + f"\n{COLUMNS}" + (f",{GRIPPER_COLUMN}" if g is not None else ""))
        cols, fmt = [m.t, np.degrees(m.q)], ["%.4f"] * 7
        if g is not None:
            cols.append(g)
            fmt.append("%d")
        data = np.column_stack(cols)
        fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".motion-")
        with os.fdopen(fd, "w") as f:
            np.savetxt(f, data, fmt=fmt, delimiter=",", header=header)
        os.replace(tmp, p)
        return p

    def load(self, arm: str, name: str) -> Motion:
        p = self.path(arm, name)
        if not p.exists():
            have = ", ".join(self.names(arm)) or "none yet"
            raise MotionFileError(f"{arm} has no motion {name!r} in {self.root.name}/ (have: {have}). "
                              f"Record one with: ./ur record {arm} {name}")
        data = np.loadtxt(p, delimiter=",", comments="#", ndmin=2)
        if data.shape[1] not in (7, 8) or len(data) < 2:
            raise MotionFileError(f"{p}: expected rows of t + 6 joint angles (+ an optional gripper target)")
        t = data[:, 0] - data[0, 0]
        if np.any(np.diff(t) <= 0):
            raise MotionFileError(f"{p}: time column must increase")
        g = None
        if data.shape[1] == 8:
            g = np.round(data[:, 7])
            if np.any((g != NO_GRIPPER) & ((g < 0) | (g > 1000))):
                raise MotionFileError(f"{p}: gripper column must be 0..1000 (or -1 for none)")
        return Motion(arm=arm, name=name, t=t, q=np.radians(data[:, 1:7]), g=_gripper_or_none(g))


def motion_store(sim: bool) -> MotionStore:
    return MotionStore(SIM_DIR if sim else REAL_DIR)


def _gripper_or_none(g: np.ndarray | None) -> np.ndarray | None:
    return None if g is None or not np.any(g != NO_GRIPPER) else np.asarray(g, dtype=float)


def _grid(m: Motion, hz: float, speed: float) -> tuple[np.ndarray, np.ndarray]:
    t_play = m.t / speed
    return t_play, np.append(np.arange(0.0, t_play[-1], 1.0 / hz), t_play[-1])


def resample(m: Motion, hz: float = PLAY_HZ, speed: float = 1.0) -> np.ndarray:
    """Joint targets at hz, with time scaled by 1/speed (speed 0.5 = half as fast)."""
    t_play, grid = _grid(m, hz, speed)
    return np.column_stack([np.interp(grid, t_play, m.q[:, j]) for j in range(6)])


def resample_gripper(m: Motion, hz: float = PLAY_HZ, speed: float = 1.0) -> np.ndarray | None:
    """The gripper target in effect at each tick of resample()'s grid (held, not interpolated:
    a command happens at an instant). None if the motion never commands the gripper."""
    g = _gripper_or_none(m.g)
    if g is None:
        return None
    t_play, grid = _grid(m, hz, speed)
    idx = np.clip(np.searchsorted(t_play, grid, side="right") - 1, 0, len(g) - 1)
    return g[idx]


def plan(arm: "Arm", m: Motion, speed: float = 1.0) -> PlayPlan:
    """Everything playback will do, checked against the arm's limits before anything moves.
    Raises LimitError. Needs an arm with control (it asks the controller about its safety limits)."""
    if not 0.05 <= speed <= 2.0:
        raise LimitError("--speed scales the recording's timing; use 0.05..2.0")
    targets = resample(m, PLAY_HZ, speed)
    if np.any(np.abs(targets) > JOINT_LIMIT):
        raise LimitError(f"motion {m.name!r} goes beyond the +-360 deg joint range")
    vel = np.abs(np.diff(targets, axis=0)) * PLAY_HZ if len(targets) > 1 else np.zeros((1, 6))
    k, j = np.unravel_index(int(np.argmax(vel)), vel.shape)
    peak = float(vel[k, j])
    cap = arm.cfg.motion.max_joint_speed
    if peak > cap:
        ok = math.floor(speed * cap / peak * 100) / 100
        raise LimitError(f"at --speed {speed:g}, {JOINTS[j]} reaches {peak:.2f} rad/s, above max_joint_speed "
                         f"{cap} in arms.yaml. Play it slower: --speed {ok:g}")
    arm.check_floor(targets, f"motion {m.name!r}")
    step = max(1, math.ceil(len(targets) / 100))   # ~100 queries to the controller
    for q in list(targets[::step]) + [targets[-1]]:
        if not arm.ctl.isJointsWithinSafetyLimits(q.tolist()):
            raise LimitError(f"motion {m.name!r} passes {np.degrees(q).round(1).tolist()} deg, outside the "
                             "arm's safety limits (pendant joint limits / safety planes)")
    arm.check_move(targets[0])           # the joint move to the start pose
    h, point, _ = lowest_on_path(targets, arm.cfg.tool)
    g = resample_gripper(m, PLAY_HZ, speed)
    moves = 0 if g is None else int(np.count_nonzero((np.diff(g) != 0) & (g[1:] != NO_GRIPPER)))
    return PlayPlan(targets=targets, duration=len(targets) / PLAY_HZ, peak_speed=peak,
                    peak_joint=JOINTS[j], lowest_mm=h * 1000, lowest_point=point, gripper=g, gripper_moves=moves)


class _GripperSender:
    """Sends gripper commands from its own thread, so a Modbus round trip (~10-20 ms)
    never holds up a 125 Hz stream tick. A failure is kept and raised by check()."""

    def __init__(self, gripper):
        self.gripper = gripper
        self.error: Exception | None = None
        self._q: queue.Queue = queue.Queue()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self) -> None:
        while (pos := self._q.get()) is not None:
            if self.error is None:
                try:
                    self.gripper.move(pos, wait=False)
                except Exception as e:       # reported to the stream loop, which stops
                    self.error = e

    def send(self, pos: int) -> None:
        self._q.put(pos)

    def check(self) -> None:
        if self.error is not None:
            raise MotionError(f"gripper: {self.error}") from self.error

    def close(self, drain: bool) -> None:
        """drain=False (an error or STOP): drop anything not yet sent."""
        if not drain:
            with contextlib.suppress(queue.Empty):
                while True:
                    self._q.get_nowait()
        self._q.put(None)
        self._t.join(timeout=3.0)


def play(arm: "Arm", m: Motion, speed: float = 1.0, p: PlayPlan | None = None, *, gripper=None,
         cancel: threading.Event | None = None, lock: contextlib.AbstractContextManager | None = None,
         start_speed: tuple[float | None, float | None] = (None, None)) -> None:
    """Put the gripper where it started (if the motion uses it), move to the motion's start,
    then stream it, sending gripper commands at their recorded moments. Ctrl-C or any error
    stops the arm.

    cancel and lock are for callers that share the arm with other threads (./ur gui): every
    controller call is made holding lock, and cancel is checked under it before each one,
    raising Cancelled. A STOP sets cancel, then takes lock and stops the arm.
    """
    p = p or plan(arm, m, speed)
    lock = lock or contextlib.nullcontext()

    def check() -> None:
        if cancel is not None and cancel.is_set():
            raise Cancelled(f"{arm.name}: playback of {m.name!r} stopped")

    g = p.gripper
    if g is not None:
        if gripper is None:
            raise MotionError(f"motion {m.name!r} uses the gripper, but {arm.name} has no gripper connected")
        if g[0] != NO_GRIPPER:
            check()
            gripper.move(int(g[0]), wait=True)      # where it was when recording started

    _move_to_start(arm, p.targets[0], lock, check, start_speed)

    sender = _GripperSender(gripper) if g is not None else None
    ok = False
    try:
        with lock:
            check()
            cm = arm.stream(PLAY_HZ)
            s = cm.__enter__()
        try:
            s.lock, s.cancel = lock, cancel
            last = g[0] if g is not None else NO_GRIPPER
            for i, q in enumerate(p.targets):
                s.send(q)
                if sender is not None:
                    sender.check()
                    if g[i] != last and g[i] != NO_GRIPPER:
                        sender.send(int(g[i]))
                        last = g[i]
            s.settle(p.targets[-1])
            ok = True
        finally:
            with lock:
                cm.__exit__(None, None, None)    # servoStop
    finally:
        if sender is not None:
            sender.close(drain=ok)
            if ok:
                sender.check()


def _move_to_start(arm: "Arm", q0: np.ndarray, lock, check, start_speed) -> None:
    if np.max(np.abs(arm.joints() - q0)) <= math.radians(0.1):
        return
    with lock:
        check()
        arm.move_joints(q0, *start_speed, wait=False)
    try:
        while True:          # arm.poll() raises if the move fails or overruns its own deadline
            with lock:
                check()
                if not arm.poll():
                    break
            time.sleep(0.02)
    except BaseException:
        with lock:
            arm.stop()
        raise
    off = float(np.max(np.abs(arm.joints() - q0)))
    if off > math.radians(0.5):
        raise MotionError(f"{arm.name}: ended {math.degrees(off):.1f} deg from the motion's start; not playing")
