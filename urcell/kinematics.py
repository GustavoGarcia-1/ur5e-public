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
below with the wrist stretched out sideways). A mounted tool (arms.yaml `tool`) is
modelled as a capsule from the flange to its tip. Heights are from the base's
mounting surface.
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


Tool = tuple  # (length, radius) in m: see ArmConfig.tool


def frames(q: Sequence[float]) -> list[np.ndarray]:
    """4x4 transforms of the frames after each joint (shoulder .. flange), in the base frame."""
    T = np.eye(4)
    out = []
    for i in range(6):
        th = float(q[i])
        ct, st = math.cos(th), math.sin(th)
        ca, sa = math.cos(ALPHA[i]), math.sin(ALPHA[i])
        T = T @ np.array([[ct, -st * ca, st * sa, A[i] * ct],
                          [st, ct * ca, -ct * sa, A[i] * st],
                          [0.0, sa, ca, D[i]],
                          [0.0, 0.0, 0.0, 1.0]])
        out.append(T)
    return out


def joint_points(q: Sequence[float]) -> np.ndarray:
    """(6, 3) positions in metres of shoulder, elbow, wrist 1-3 and flange, in the base frame."""
    return np.array([T[:3, 3] for T in frames(q)])


def flange_pose(q: Sequence[float]) -> np.ndarray:
    """4x4 transform of the tool flange in the base frame."""
    return frames(q)[-1]


def lowest_point(q: Sequence[float], tool: Tool | None = None) -> tuple[float, str]:
    """(height in m, name) of the lowest point of the arm's moving surface, and which part it is near.

    tool = (length, radius) adds a mounted tool as a capsule of that radius from the
    flange out to `length` along the flange's axis (e.g. a gripper to its fingertips).
    """
    Ts = frames(q)
    z = np.array([T[2, 3] for T in Ts])[CHECKED] - RADII[CHECKED]
    i = int(np.argmin(z))
    best = (float(z[i]), POINT_NAMES[1 + i])
    if tool is not None:
        length, radius = tool
        flange = Ts[-1]
        tip_z = flange[2, 3] + length * flange[2, 2]
        h = min(flange[2, 3], tip_z) - radius
        if h < best[0]:
            best = (float(h), "tool")
    return best


def lowest_on_path(qs: Sequence[Sequence[float]], tool: Tool | None = None) -> tuple[float, str, int]:
    """(height, name, index) of the lowest surface point over a sequence of joint configurations."""
    best = (math.inf, "", -1)
    for k, q in enumerate(qs):
        h, name = lowest_point(q, tool)
        if h < best[0]:
            best = (h, name, k)
    return best


# --------------------------------------------------------------------------- rotations / IK


def rotvec_to_matrix(rv: Sequence[float]) -> np.ndarray:
    rv = np.asarray(rv, dtype=float)
    th = float(np.linalg.norm(rv))
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * kx + (1 - math.cos(th)) * (kx @ kx)


def matrix_to_rotvec(R: np.ndarray) -> np.ndarray:
    c = max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))
    th = math.acos(c)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if th < 1e-9:
        return 0.5 * w
    if th > math.pi - 1e-6:                      # 180 deg: R = 2kk' - I, so k from (R + I) / 2
        M = (R + np.eye(3)) / 2.0
        i = int(np.argmax(np.diag(M)))
        k = M[:, i] / math.sqrt(M[i, i])
        return th * k / np.linalg.norm(k)
    return th / (2.0 * math.sin(th)) * w


def matrix_to_pose(T: np.ndarray) -> np.ndarray:
    """4x4 transform -> [x, y, z, rx, ry, rz] (m, axis-angle rad), as UR poses are written."""
    return np.concatenate([T[:3, 3], matrix_to_rotvec(T[:3, :3])])


def pose_to_matrix(pose: Sequence[float]) -> np.ndarray:
    """[x, y, z, rx, ry, rz] (UR axis-angle) -> 4x4."""
    T = np.eye(4)
    T[:3, :3] = rotvec_to_matrix(pose[3:])
    T[:3, 3] = pose[:3]
    return T


def _jacobian(q: Sequence[float]) -> np.ndarray:
    Ts = frames(q)
    p_end = Ts[-1][:3, 3]
    J = np.empty((6, 6))
    for i in range(6):
        T = np.eye(4) if i == 0 else Ts[i - 1]
        z, p = T[:3, 2], T[:3, 3]
        J[:3, i] = np.cross(z, p_end - p)
        J[3:, i] = z
    return J


def solve_ik(T_goal: np.ndarray, q0: Sequence[float], iters: int = 100,
             pos_tol: float = 1e-5, rot_tol: float = 1e-4) -> np.ndarray | None:
    """Joint angles putting the flange at T_goal, found by damped least squares from q0
    (so the answer is the solution nearest q0, as for a short straight-line move).
    None if it doesn't converge (out of reach, or a singularity on the way)."""
    q = np.array(q0, dtype=float)
    for _ in range(iters):
        T = flange_pose(q)
        ep = T_goal[:3, 3] - T[:3, 3]
        er = matrix_to_rotvec(T_goal[:3, :3] @ T[:3, :3].T)
        if np.linalg.norm(ep) < pos_tol and np.linalg.norm(er) < rot_tol:
            return q
        J = _jacobian(q)
        lam2 = 1e-4
        q = q + J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), np.r_[ep, er])
    return None


def linear_path(q0: Sequence[float], tcp0: Sequence[float], tcp1: Sequence[float],
                step: float = 0.005, max_points: int = 200) -> np.ndarray | None:
    """Joint configurations along a moveL from tcp0 (where the arm is, at q0) to tcp1.

    The controller's TCP offset is recovered from q0 and tcp0, so this works whatever
    TCP the pendant or arms.yaml sets. None if any point has no nearby IK solution.
    """
    T0, T1 = pose_to_matrix(tcp0), pose_to_matrix(tcp1)
    offset = np.linalg.inv(flange_pose(q0)) @ T0          # flange -> TCP
    inv_offset = np.linalg.inv(offset)
    rel = matrix_to_rotvec(T0[:3, :3].T @ T1[:3, :3])
    dist = max(float(np.linalg.norm(T1[:3, 3] - T0[:3, 3])), 0.1 * float(np.linalg.norm(rel)))
    n = int(min(max_points, max(2, math.ceil(dist / step) + 1)))
    qs, q = [np.asarray(q0, dtype=float)], np.asarray(q0, dtype=float)
    for s in np.linspace(0.0, 1.0, n)[1:]:
        T = np.eye(4)
        T[:3, :3] = T0[:3, :3] @ rotvec_to_matrix(s * rel)
        T[:3, 3] = (1 - s) * T0[:3, 3] + s * T1[:3, 3]
        q = solve_ik(T @ inv_offset, q)
        if q is None:
            return None
        qs.append(q)
    return np.array(qs)


def joint_line(q0: Sequence[float], q1: Sequence[float], n: int = 40) -> np.ndarray:
    """Points along a moveJ: the controller interpolates joints linearly, so this is its real path."""
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    s = np.linspace(0.0, 1.0, n)[:, None]
    return q0 + s * (q1 - q0)
