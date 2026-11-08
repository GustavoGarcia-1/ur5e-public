"""Recorded joint motions: teach one by hand in freedrive, then play it back.

Files live in motions/<arm>/<name>.csv (degrees, one row per sample), so they
can be read, plotted or edited anywhere. Motions recorded against the
simulators go to motions.sim/ and are never played on a real arm.

Playback first moves to the motion's start with an ordinary joint move, then
streams the recording through urcell.stream at the original speed (or scaled
with speed=). Before anything moves, the whole motion is checked: joint range,
speed against max_joint_speed, the floor (min_height) and the controller's own
limits.
"""

from __future__ import annotations

import math
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .arm import JOINT_LIMIT, LimitError
from .config import REPO_ROOT
from .kinematics import lowest_on_path

if TYPE_CHECKING:
    from .arm import Arm

REAL_DIR = REPO_ROOT / "motions"
SIM_DIR = REPO_ROOT / "motions.sim"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
COLUMNS = "t,base,shoulder,elbow,wrist1,wrist2,wrist3"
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
        header = (f"{m.arm} '{m.name}', recorded {datetime.now():%Y-%m-%d %H:%M} at {hz:g} Hz; "
                  f"joint angles in degrees\n{COLUMNS}")
        data = np.column_stack([m.t, np.degrees(m.q)])
        fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".motion-")
        with os.fdopen(fd, "w") as f:
            np.savetxt(f, data, fmt="%.4f", delimiter=",", header=header)
        os.replace(tmp, p)
        return p

    def load(self, arm: str, name: str) -> Motion:
        p = self.path(arm, name)
        if not p.exists():
            have = ", ".join(self.names(arm)) or "none yet"
            raise MotionFileError(f"{arm} has no motion {name!r} in {self.root.name}/ (have: {have}). "
                              f"Record one with: ./ur record {arm} {name}")
        data = np.loadtxt(p, delimiter=",", comments="#", ndmin=2)
        if data.shape[1] != 7 or len(data) < 2:
            raise MotionFileError(f"{p}: expected rows of t + 6 joint angles")
        t = data[:, 0] - data[0, 0]
        if np.any(np.diff(t) <= 0):
            raise MotionFileError(f"{p}: time column must increase")
        return Motion(arm=arm, name=name, t=t, q=np.radians(data[:, 1:]))


def motion_store(sim: bool) -> MotionStore:
    return MotionStore(SIM_DIR if sim else REAL_DIR)


def resample(m: Motion, hz: float = PLAY_HZ, speed: float = 1.0) -> np.ndarray:
    """Joint targets at hz, with time scaled by 1/speed (speed 0.5 = half as fast)."""
    t_play = m.t / speed
    grid = np.arange(0.0, t_play[-1], 1.0 / hz)
    grid = np.append(grid, t_play[-1])
    return np.column_stack([np.interp(grid, t_play, m.q[:, j]) for j in range(6)])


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
    h, point, _ = lowest_on_path(targets)
    return PlayPlan(targets=targets, duration=len(targets) / PLAY_HZ, peak_speed=peak,
                    peak_joint=JOINTS[j], lowest_mm=h * 1000, lowest_point=point)


def play(arm: "Arm", m: Motion, speed: float = 1.0, p: PlayPlan | None = None) -> None:
    """Move to the motion's start, then stream it. Ctrl-C stops the arm."""
    p = p or plan(arm, m, speed)
    if np.max(np.abs(arm.joints() - p.targets[0])) > math.radians(0.1):
        arm.move_joints(p.targets[0])
    with arm.stream(PLAY_HZ) as s:
        for q in p.targets:
            s.send(q)
        s.settle(p.targets[-1])
