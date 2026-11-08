import math

import pytest

from urcell.arm import LimitError, _duration, check_joints, check_pose, resolve_motion, rotation_angle
from urcell.config import load_config


@pytest.fixture
def motion(write_config):
    return load_config(write_config()).arms["arm1"].motion


def test_defaults_fill_in(motion):
    assert resolve_motion(motion, "joint", None, None) == (0.5, 0.8)
    assert resolve_motion(motion, "linear", None, None) == (0.1, 0.5)


def test_caps_refuse_not_clamp(motion):
    assert resolve_motion(motion, "joint", 1.0, 2.0) == (1.0, 2.0)          # exactly at the cap is fine
    with pytest.raises(LimitError, match="max_joint_speed"):
        resolve_motion(motion, "joint", 1.01, None)
    with pytest.raises(LimitError, match="max_linear_accel"):
        resolve_motion(motion, "linear", None, 2.0)
    with pytest.raises(LimitError, match="> 0"):
        resolve_motion(motion, "joint", 0, None)
    with pytest.raises(LimitError):
        resolve_motion(motion, "joint", float("nan"), None)


def test_joint_targets_checked():
    assert check_joints([0, 1, 2, 3, 4, 5]).shape == (6,)
    for bad in ([0] * 5, [0, 0, 0, 0, 0, float("inf")], [0, 0, 0, 0, 0, 7.0]):
        with pytest.raises(LimitError):
            check_joints(bad)
    with pytest.raises(LimitError):
        check_pose([0, 0, 0])


def test_rotation_angle():
    assert rotation_angle([0, 0, 0], [0, 0, 0]) == pytest.approx(0)
    assert rotation_angle([0, 0, 0], [0, 0, math.pi / 2]) == pytest.approx(math.pi / 2)
    # the same orientation written two ways (rotvec wraps at pi)
    assert rotation_angle([0, math.pi, 0], [0, -math.pi, 0]) == pytest.approx(0, abs=1e-9)


def test_duration_trapezoid_and_triangle():
    assert _duration(1.0, 0.5, 1.0) == pytest.approx(1.0 / 0.5 + 0.5 / 1.0)   # reaches cruise speed
    assert _duration(0.01, 0.5, 1.0) == pytest.approx(2 * math.sqrt(0.01))    # never does
