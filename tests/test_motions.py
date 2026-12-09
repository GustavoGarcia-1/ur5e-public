import math
from types import SimpleNamespace

import numpy as np
import pytest

from urcell.arm import Arm, LimitError
from urcell.config import load_config
from urcell.motions import NO_GRIPPER, PLAY_HZ, Motion, MotionFileError, MotionStore, plan, resample

D = math.radians
FOLDED = np.radians([90.091, -0.087, -162.025, -108.609, 179.742, 90.2])


def fake_arm(write_config):
    cfg = load_config(write_config()).arms["arm1"]
    arm = SimpleNamespace(cfg=cfg, name="arm1", asked=[], start_checked=[], outside=lambda q: False)
    arm.check_floor = lambda qs, what="the motion": Arm.check_floor(arm, qs, what)
    arm.check_move = lambda q, *_: arm.start_checked.append(np.array(q))

    def within(q):
        arm.asked.append(q)
        return not arm.outside(q)
    arm.ctl = SimpleNamespace(isJointsWithinSafetyLimits=within)
    return arm


def wrist_wave(seconds=4.0, amp_deg=20.0, hz=50.0):
    t = np.arange(0, seconds, 1 / hz)
    q = np.tile(FOLDED, (len(t), 1))
    q[:, 5] += D(amp_deg) * np.sin(2 * np.pi * t / seconds)
    return Motion(arm="arm1", name="wave", t=t, q=q)


def test_save_load_round_trip(tmp_path):
    store = MotionStore(tmp_path)
    m = wrist_wave()
    store.save(m, 50)
    back = store.load("arm1", "wave")
    assert store.names("arm1") == ["wave"]
    np.testing.assert_allclose(back.t, m.t, atol=1e-4)
    np.testing.assert_allclose(back.q, m.q, atol=D(1e-4))
    assert (tmp_path / "arm1" / "wave.csv").read_text().startswith("# arm1 'wave'")
    with pytest.raises(MotionFileError, match="no motion 'nope'"):
        store.load("arm1", "nope")


def test_gripper_column_round_trip(tmp_path):
    store = MotionStore(tmp_path)
    m = wrist_wave(seconds=2.0)
    m.g = np.full(len(m.t), float(NO_GRIPPER))
    m.g[10:], m.g[60:] = 1000, 0
    store.save(m, 50)
    assert (tmp_path / "arm1" / "wave.csv").read_text().splitlines()[1].endswith(",gripper")
    np.testing.assert_array_equal(store.load("arm1", "wave").g, m.g)
    m.name, m.g = "plain", np.full(len(m.t), float(NO_GRIPPER))     # never commanded: 7 columns, as before
    store.save(m, 50)
    assert "gripper" not in (tmp_path / "arm1" / "plain.csv").read_text()
    assert store.load("arm1", "plain").g is None
    bad = tmp_path / "arm1" / "bad.csv"
    bad.write_text("0,0,0,0,0,0,0,500\n0.1,0,0,0,0,0,0,5000\n")
    with pytest.raises(MotionFileError, match="0..1000"):
        store.load("arm1", "bad")


def test_gripper_commands_are_held_and_timed(write_config):
    m = wrist_wave(seconds=2.0, amp_deg=5.0)
    m.g = np.where(m.t < 1.0, 700.0, 0.0)                        # close at t = 1 s
    p = plan(fake_arm(write_config), m, 1.0)
    assert p.gripper_moves == 1 and p.gripper[0] == 700
    assert set(np.unique(p.gripper)) == {0, 700}                   # held, never interpolated
    assert np.argmax(p.gripper == 0) / PLAY_HZ == pytest.approx(1.0, abs=1.5 / PLAY_HZ)
    slow = plan(fake_arm(write_config), m, 0.5)
    assert np.argmax(slow.gripper == 0) / PLAY_HZ == pytest.approx(2.0, abs=1.5 / PLAY_HZ)
    assert len(slow.gripper) == len(slow.targets)
    assert plan(fake_arm(write_config), wrist_wave(amp_deg=5.0), 1.0).gripper is None


def test_resample_scales_time():
    m = wrist_wave(seconds=4.0)
    assert len(resample(m, PLAY_HZ, 1.0)) == pytest.approx(m.duration * PLAY_HZ, abs=2)
    assert len(resample(m, PLAY_HZ, 0.5)) == pytest.approx(2 * m.duration * PLAY_HZ, abs=2)


def test_plan_reports_and_checks_speed(write_config):
    arm = fake_arm(write_config)
    p = plan(arm, wrist_wave(amp_deg=20.0), 1.0)          # peak ~0.55 rad/s
    assert p.peak_joint == "wrist 3" and 0.4 < p.peak_speed < 0.7
    with pytest.raises(LimitError, match=r"--speed 0\.\d+"):
        plan(arm, wrist_wave(amp_deg=60.0), 1.0)            # ~1.6 rad/s, over the 1.0 cap
    assert plan(arm, wrist_wave(amp_deg=60.0), 0.5).peak_speed < 1.0


def test_plan_refuses_a_motion_through_the_table(write_config):
    arm = fake_arm(write_config)
    t = np.linspace(0, 6, 300)
    a = np.radians([0, -90, 0, -90, 0, 0])
    b = np.radians([0, 30, -45, -120, 90, 0])       # the "internet pose": elbow 50 mm below the mount
    q = a + (t / t[-1])[:, None] * (b - a)
    with pytest.raises(LimitError, match="elbow.*below min_height"):
        plan(arm, Motion("arm1", "dive", t, q), 0.3)


def test_plan_asks_the_controller_and_checks_the_way_to_the_start(write_config):
    arm = fake_arm(write_config)
    m = wrist_wave()
    plan(arm, m, 1.0)
    assert 50 <= len(arm.asked) <= 102                       # subsampled, not every tick
    np.testing.assert_allclose(arm.start_checked[0], m.q[0])
    arm.outside = lambda q: q[5] > FOLDED[5] + D(15)        # pretend a pendant joint limit
    with pytest.raises(LimitError, match="outside the arm's safety limits"):
        plan(arm, m, 1.0)
