"""Named joint poses per arm, kept in poses.yaml (degrees, base -> wrist 3).

Poses taught in the simulator go to poses.sim.yaml instead, so a pose that was
only ever checked against an empty simulated cell is never replayed on a real arm.
"""

from __future__ import annotations

import math
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import yaml

from .config import REPO_ROOT

REAL_FILE = REPO_ROOT / "poses.yaml"
SIM_FILE = REPO_ROOT / "poses.sim.yaml"

POSE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
JOINT_LIMIT_DEG = 360.0  # every UR5e joint is +-360 deg

HEADER = """\
# Named joint poses per arm, in DEGREES, base -> wrist 3.
# Written by `./ur pose save` and `./ur freedrive --save`; fine to edit by hand.
# Simulator poses live in poses.sim.yaml and are never used on the real arms.
"""


class PoseError(KeyError):
    def __str__(self) -> str:  # KeyError quotes its message; we don't want that
        return str(self.args[0])


class PoseStore:
    def __init__(self, path: str | os.PathLike):
        self.path = Path(path)

    def load(self) -> dict[str, dict[str, list[float]]]:
        if not self.path.exists():
            return {}
        data = yaml.safe_load(self.path.read_text()) or {}
        if not isinstance(data, dict):
            raise PoseError(f"{self.path.name}: expected arm -> pose -> [6 angles]")
        return data

    def names(self, arm: str) -> list[str]:
        return list((self.load().get(arm) or {}).keys())

    def get(self, arm: str, name: str) -> np.ndarray:
        """The pose in radians, ready for Arm.move_joints."""
        poses = self.load().get(arm) or {}
        if name not in poses:
            have = ", ".join(poses) or "none yet"
            how = (f"./ur --sim pose save {arm} {name}" if self.path.name == SIM_FILE.name
                   else f"./ur freedrive {arm} --save {name}")
            raise PoseError(f"{arm} has no pose {name!r} in {self.path.name} (have: {have}). "
                            f"Teach it with: {how}")
        return np.radians(_validate(poses[name], f"{self.path.name}: {arm}.{name}"))

    def save(self, arm: str, name: str, q_rad) -> list[float]:
        if not POSE_NAME_RE.match(name):
            raise PoseError(f"pose name {name!r}: use letters, digits, _ and -")
        deg = [round(math.degrees(float(x)), 3) for x in q_rad]
        _validate(deg, f"pose {name!r}")
        data = self.load()
        data.setdefault(arm, {})[name] = deg
        self._write(data)
        return deg

    def delete(self, arm: str, name: str) -> None:
        data = self.load()
        if name not in (data.get(arm) or {}):
            raise PoseError(f"{arm} has no pose {name!r} in {self.path.name}")
        del data[arm][name]
        if not data[arm]:
            del data[arm]
        self._write(data)

    def _write(self, data: dict) -> None:
        # One flow-style list per pose keeps the file readable and diffable.
        lines = [HEADER]
        for arm, poses in data.items():
            lines.append(f"{arm}:")
            for name, deg in poses.items():
                lines.append(f"  {name}: [{', '.join(f'{x:.3f}' for x in deg)}]")
            lines.append("")
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, prefix=".poses-")
        with os.fdopen(fd, "w") as f:
            f.write("\n".join(lines))
        os.replace(tmp, self.path)


def pose_store(sim: bool) -> PoseStore:
    return PoseStore(SIM_FILE if sim else REAL_FILE)


def _validate(v, where: str) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != 6:
        raise PoseError(f"{where}: needs 6 joint angles in degrees")
    out = []
    for x in v:
        if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
            raise PoseError(f"{where}: {x!r} is not a number")
        if abs(x) > JOINT_LIMIT_DEG:
            raise PoseError(f"{where}: {x} deg is beyond the +-360 deg joint range")
        out.append(float(x))
    return out
