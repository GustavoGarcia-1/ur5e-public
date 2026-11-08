"""UR5e forward kinematics: where each joint is, for floor checks.

Uses Universal Robots' published DH parameters for the UR5e. Checked against
arm1: for its folded pose this puts the flange at (34, 48, 282) mm and the
controller reported (35, 48, 282) mm.

Floor checks use the arm's surface, not its joint centres: each point carries a
sphere (RADII) big enough to cover the links next to it. The radii were fitted
to Universal Robots' UR5e collision meshes (Universal_Robots_ROS2_Description,
meshes/ur5e/collision/*.stl, placed by its URDF): over 20,000 random poses the
fitted radii were 61 mm (upper arm), 59 (forearm), 65 (wrist 1), 65 (wrist 2)
and 44 (wrist 3), and RADII rounds each up. The resulting height is never above
the mesh's real lowest point, and is typically 1-2 mm below it (up to ~2 cm
below with the wrist stretched out sideways). A mounted tool is not modelled.
Heights are from the base's mounting surface.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

D = (0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996)
A = (0.0, -0.425, -0.3922, 0.0, 0.0, 0.0)
ALPHA = (math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0)

# Frame origins after each joint. The shoulder never moves (always 162.5 mm up), so
# floor checks look at the rest.
POINT_NAMES = ("shoulder", "elbow", "wrist 1", "wrist 2", "wrist 3", "flange")
RADII = np.array([0.065, 0.062, 0.066, 0.066, 0.066, 0.045])   # m, covering the links on either side
CHECKED = slice(1, 6)


def joint_points(q: Sequence[float]) -> np.ndarray:
    """(6, 3) positions in metres of shoulder, elbow, wrist 1-3 and flange, in the base frame."""
    T = np.eye(4)
    out = np.empty((6, 3))
    for i in range(6):
        th = float(q[i])
        ct, st = math.cos(th), math.sin(th)
        ca, sa = math.cos(ALPHA[i]), math.sin(ALPHA[i])
        T = T @ np.array([[ct, -st * ca, st * sa, A[i] * ct],
                          [st, ct * ca, -ct * sa, A[i] * st],
                          [0.0, sa, ca, D[i]],
                          [0.0, 0.0, 0.0, 1.0]])
        out[i] = T[:3, 3]
    return out


def lowest_point(q: Sequence[float]) -> tuple[float, str]:
    """(height in m, name) of the lowest point of the arm's moving surface, and which joint it is near."""
    z = joint_points(q)[CHECKED, 2] - RADII[CHECKED]
    i = int(np.argmin(z))
    return float(z[i]), POINT_NAMES[1 + i]


def lowest_on_path(qs: Sequence[Sequence[float]]) -> tuple[float, str, int]:
    """(height, name, index) of the lowest surface point over a sequence of joint configurations."""
    best = (math.inf, "", -1)
    for k, q in enumerate(qs):
        h, name = lowest_point(q)
        if h < best[0]:
            best = (h, name, k)
    return best


def joint_line(q0: Sequence[float], q1: Sequence[float], n: int = 40) -> np.ndarray:
    """Points along a moveJ: the controller interpolates joints linearly, so this is its real path."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    s = np.linspace(0.0, 1.0, n)[:, None]
    return q0 + s * (q1 - q0)
