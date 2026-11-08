import math

import numpy as np
import pytest

from urcell.kinematics import joint_line, joint_points, lowest_on_path, lowest_point

D = math.radians


def test_matches_arm1_reading():
    # arm1's folded pose; the controller reported the flange at (35, 48, 282) mm
    q = [D(x) for x in (90.091, -0.087, -162.025, -108.609, 179.742, 90.2)]
    x, y, z = joint_points(q)[-1] * 1000
    assert (x, y, z) == pytest.approx((35, 48, 282), abs=2)


def test_upright_height():
    q = [0, D(-90), 0, D(-90), 0, 0]
    # base + upper arm + forearm + wrist 2 offset, straight up
    assert joint_points(q)[-1][2] == pytest.approx(0.1625 + 0.425 + 0.3922 + 0.0997, abs=1e-6)


def test_internet_pose_puts_elbow_below_mount():
    q = [D(x) for x in (0, 30, -45, -120, 90, 0)]
    assert joint_points(q)[1][2] == pytest.approx(-0.050, abs=0.002)     # the elbow's centre
    h, name = lowest_point(q)
    assert name == "elbow" and h == pytest.approx(-0.050 - 0.062, abs=0.002)   # its housing


def test_surface_not_centre():
    # stretched out flat at shoulder height: centres are 162.5 mm up, the housings ~6 cm less
    q = [0, D(-180), 0, D(-90), D(-90), 0]
    assert np.min(joint_points(q)[1:4, 2]) == pytest.approx(0.1625, abs=1e-6)
    assert lowest_point(q)[0] < 0.1625 - 0.06


def test_path_check_finds_lowest_point_between_safe_ends():
    # both ends clear the 30 mm floor, but a joint move between them takes the wrist into the table
    q0 = [D(x) for x in (0, -159, -17, -101, -176, 0)]
    q1 = [D(x) for x in (0, -126, -157, -175, 117, 0)]
    assert lowest_point(q0)[0] > 0.2 and lowest_point(q1)[0] > 0.05
    path = joint_line(q0, q1, 40)
    assert np.allclose(path[0], q0) and np.allclose(path[-1], q1)
    h, name, k = lowest_on_path(path)
    assert h < -0.03 and name == "wrist 3" and 0 < k < 39
