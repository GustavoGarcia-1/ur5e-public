"""Integration tests against the URSim stand-ins. Start them first: ./ur sim up

Skipped automatically when the simulators are not reachable. Most moves are a
few degrees; the floor test swings arm1's shoulder ~120 deg toward the table.
Every test puts the arms back where it found them.
"""

import dataclasses
import socket
import threading
import time

import numpy as np
import pytest

import urcell
from urcell import motions, poses
from urcell.arm import Arm, Cancelled
from urcell.config import load_config
from urcell.dashboard import Dashboard
from urcell.gripper import SimGripper
from urcell.kinematics import flange_pose, solve_ik
from urcell.sequence import Runner, parse, plan as plan_sequence
from urcell.kinematics import joint_line, lowest_point
from urcell.rtde_probe import probe

CFG = load_config()
# The simulated arms carry no tool; arms.yaml's `tool` is the real gripper (and an oversized
# estimate), which would put URSim's resting pose "below the floor". Tool modelling has unit tests.
# The tests also exercise speeds above the real cell's 10 % caps, which URSim doesn't mind.
SIM_MOTION = dict(joint_speed=0.5, max_joint_speed=1.0, linear_speed=0.1, max_linear_speed=0.25)
CFG = dataclasses.replace(CFG, arms={n: dataclasses.replace(a, tool=None, motion=dataclasses.replace(a.motion, **SIM_MOTION))
                                     for n, a in CFG.arms.items()})
SIM_HOSTS = {a.name: a.sim_ip for a in CFG.arms.values()}


def _up(host: str) -> bool:
    try:
        socket.create_connection((host, 29999), timeout=0.5).close()
        return True
    except OSError:
        return False


pytestmark = [
    pytest.mark.sim,
    pytest.mark.skipif(not all(_up(h) for h in SIM_HOSTS.values()),
                       reason="URSim not running (./ur sim up)"),
]


@pytest.fixture(autouse=True)
def scratch_poses(tmp_path, monkeypatch):
    monkeypatch.setattr(poses, "SIM_FILE", tmp_path / "poses.sim.yaml")


@pytest.fixture
def cell():
    with urcell.open_cell(control=True, sim=True, config=CFG) as c:
        start = {a.name: a.joints() for a in c}
        yield c
        for a in c:
            if not a.has_control:
                a.take_control()
        c.move_joints(start)


def test_rtde_probe_reads_version():
    for host in SIM_HOSTS.values():
        assert probe(host).version[:2] == (5, 26)


def test_two_arms_move_together(cell):
    offset = np.radians([3, -3, 3, -3, 3, -3])
    targets = {a.name: a.joints() + offset for a in cell}
    t0 = time.monotonic()
    cell.move_joints(targets)
    elapsed = time.monotonic() - t0
    for a in cell:
        np.testing.assert_allclose(a.joints(), targets[a.name], atol=urcell.arm.ARRIVED_JOINT_TOL)
    # together, not one after the other: about one move's time, not two
    one_move = urcell.arm._duration(np.radians(3), 0.5, 0.8)
    assert elapsed < 2 * one_move + 1.0


def test_named_pose_round_trip(cell):
    arm = cell["arm1"]
    poses.pose_store(True).save("arm1", "here", arm.joints())
    arm.move_joints(arm.joints() + np.radians([0, 0, 0, 0, 0, 5]))
    arm.go("here")
    np.testing.assert_allclose(arm.joints(), arm.pose("here"), atol=urcell.arm.ARRIVED_JOINT_TOL)


def test_dashboard_stop_interrupts_and_control_is_not_retaken_silently(cell):
    arm = cell["arm1"]
    arm.move_joints(arm.joints() + np.radians([0, 0, 0, 0, 0, 30]), speed=0.1, wait=False)
    time.sleep(1.0)
    with Dashboard(arm.host) as d:
        d.stop()
    with pytest.raises(urcell.MotionError, match="control script stopped"):
        arm.wait()
    with pytest.raises(urcell.NotReady, match="take_control"):
        arm.move_joints(arm.joints())
    arm.take_control()
    assert arm.has_control


def test_caps_and_reach_are_checked_before_moving(cell):
    arm = cell["arm1"]
    q0 = arm.joints()
    with pytest.raises(urcell.LimitError, match="max_joint_speed"):
        arm.move_joints(q0 + 0.1, speed=3.0)
    with pytest.raises(urcell.LimitError, match="unreachable"):
        arm.move_linear([3.0, 0, 0.2, 0, 3.14, 0])
    # a bad target for arm2 must stop the whole cell move before arm1 starts
    with pytest.raises(urcell.LimitError):
        cell.move_joints({"arm1": q0 + np.radians([0, 0, 0, 0, 0, 5]), "arm2": [0, 0, 0, 0, 0, 9.0]})
    assert not arm.moving
    np.testing.assert_allclose(arm.joints(), q0, atol=1e-4)


def test_linear_move(cell):
    arm = cell["arm1"]
    p0 = arm.tcp_pose()
    p1 = p0.copy()
    p1[2] -= 0.02
    arm.move_linear(p1)
    assert arm.tcp_pose()[2] == pytest.approx(p1[2], abs=urcell.arm.ARRIVED_POS_TOL)
    arm.move_linear(p0)


# --------------------------------------------------------------------------- streaming / playback

DIVE = np.radians([0, 30, -45, -120, 90, 0])   # the "internet stand-up pose": elbow 50 mm below the mount


class Sampler(threading.Thread):
    """Records an arm's measured joint speeds over its own read-only connection."""

    def __init__(self, name: str):
        super().__init__(daemon=True)
        self.arm = Arm(CFG.arm(name), sim=True)
        self.qd: list[np.ndarray] = []
        self._done = threading.Event()

    def run(self):
        while not self._done.is_set():
            self.qd.append(np.array(self.arm.rx.getActualQd()))
            time.sleep(0.005)

    def stop(self) -> np.ndarray:
        self._done.set()
        self.join()
        self.arm.close()
        return np.array(self.qd)


def wave_from(q0, seconds=3.0, deg=15.0, hz=50.0) -> motions.Motion:
    t = np.arange(0.0, seconds + 1e-9, 1.0 / hz)
    q = np.tile(q0, (len(t), 1))
    s = np.sin(2 * np.pi * t / seconds)
    q[:, 5] += np.radians(deg) * s
    q[:, 1] += np.radians(deg / 3) * s
    return motions.Motion("arm1", "wave", t, q)


def test_playback_follows_the_recording_within_the_caps(cell):
    arm = cell["arm1"]
    m = wave_from(arm.joints())                    # peak ~0.55 rad/s on wrist 3
    p = motions.plan(arm, m, 1.0)
    sampler = Sampler("arm1")
    sampler.start()
    t0 = time.monotonic()
    motions.play(arm, m, 1.0, p)
    elapsed = time.monotonic() - t0
    qd = sampler.stop()
    assert p.duration <= elapsed < p.duration + 1.0           # paced at the recording's speed
    assert np.abs(qd).max() < 1.05 * p.peak_speed              # measured, not commanded
    assert np.abs(qd).max() > 0.8 * p.peak_speed               # and it really moved
    np.testing.assert_allclose(arm.joints(), m.q[-1], atol=np.radians(0.05))


def test_playback_drives_the_gripper_on_time_and_cancel_stops_it(cell):
    arm = cell["arm1"]
    m = wave_from(arm.joints())                                   # 3 s, ends where it starts
    m.g = np.select([m.t < 1.0, m.t < 2.0], [1000.0, 0.0], 600.0)
    grip, sent = SimGripper(), []
    grip.init(wait=True)
    real_move = grip.move
    grip.move = lambda pos, **kw: (sent.append((time.monotonic(), pos)), real_move(pos, **kw))[1]
    p = motions.plan(arm, m, 1.0)
    motions.play(arm, m, 1.0, p, gripper=grip)
    assert [pos for _, pos in sent] == [1000, 0, 600]              # start position, then the two commands
    assert sent[2][0] - sent[1][0] == pytest.approx(1.0, abs=0.1)

    sent.clear()
    cancel, lock = threading.Event(), threading.RLock()
    threading.Timer(0.5, cancel.set).start()                       # STOP before the 1 s close
    with pytest.raises(Cancelled):
        motions.play(arm, m, 1.0, p, gripper=grip, cancel=cancel, lock=lock)
    t_stop = time.monotonic()
    while np.abs(arm.rx.getActualQd()).max() > 1e-3 and time.monotonic() - t_stop < 2.0:
        time.sleep(0.01)
    assert time.monotonic() - t_stop < 0.5
    assert [pos for _, pos in sent] == [1000]                      # nothing after the stop
    assert not arm.moving


def test_two_arm_sequence_hands_over_and_stops_on_cancel(cell):
    store = poses.pose_store(True)
    for a in cell:
        q = a.joints()
        above = q + np.radians([6, 0, 0, 0, 0, 0])
        T = flange_pose(above)
        T[2, 3] -= 0.03                                            # 30 mm straight down
        store.save(a.name, "t_ready", q)
        store.save(a.name, "t_above", above)
        store.save(a.name, "t_pick", solve_ik(T, above))
    seq = parse({"steps": [
        {"parallel": [{"arm": "arm1", "gripper": "open"}, {"arm": "arm2", "gripper": "open"}]},
        {"arm": "arm1", "go": "t_above"},
        {"arm": "arm1", "go": "t_pick", "linear": True},
        {"arm": "arm1", "gripper": "close", "expect": "gripped"},
        {"arm": "arm1", "go": "t_above", "linear": True},
        {"arm": "arm2", "go": "t_above"},
        {"arm": "arm2", "gripper": "close", "expect": "gripped"},
        {"arm": "arm1", "gripper": "open", "expect": "empty"},
        {"parallel": [{"arm": "arm1", "go": "t_ready"}, {"arm": "arm2", "go": "t_ready"}]},
    ]}, "sim-handover")
    arms = {a.name: a for a in cell}
    grippers = {}
    for n in arms:
        grippers[n] = SimGripper(object_pos=500)
        grippers[n].init(wait=False)
        grippers[n]._init = 1
    plan_sequence(seq, arms, store, 1.0)
    r = Runner(seq, arms, grippers)
    r.run()
    assert r.holding == {"arm2"}
    for n in arms:
        np.testing.assert_allclose(arms[n].joints(), store.get(n, "t_ready"), atol=np.radians(0.3))

    cancel = threading.Event()
    plan_sequence(seq, arms, store, 1.0)
    r = Runner(seq, arms, grippers, cancel=cancel)
    t = threading.Timer(0.3, cancel.set)                           # mid-way through arm1's first move
    t.start()
    with pytest.raises(Cancelled):
        r.run()
    t_stop = time.monotonic()
    while np.abs(arms["arm1"].rx.getActualQd()).max() > 1e-3 and time.monotonic() - t_stop < 2.0:
        time.sleep(0.01)
    assert time.monotonic() - t_stop < 1.0 and r.current <= 2 and not arms["arm1"].moving


def test_leaving_a_stream_early_stops_the_arm(cell):
    arm = cell["arm1"]
    p = motions.plan(arm, wave_from(arm.joints(), seconds=4.0, deg=30.0), 1.0)
    with pytest.raises(KeyboardInterrupt):                     # what Ctrl-C does mid-play
        with arm.stream(motions.PLAY_HZ) as s:
            for i, q in enumerate(p.targets):
                if i == len(p.targets) // 8:                   # mid-swing, ~0.6 rad/s
                    raise KeyboardInterrupt
                s.send(q)
    t_stop = time.monotonic()
    while np.abs(arm.rx.getActualQd()).max() > 1e-3 and time.monotonic() - t_stop < 2.0:
        time.sleep(0.01)
    assert time.monotonic() - t_stop < 0.5
    arm.move_joints(p.targets[0])                              # still in control afterwards


def test_floor_refuses_a_move_into_the_table(cell):
    arm = cell["arm1"]
    q0 = arm.joints()
    with pytest.raises(urcell.LimitError, match="elbow.*below min_height"):
        arm.move_joints(DIVE)
    with pytest.raises(urcell.LimitError, match="below min_height"):
        motions.plan(arm, motions.Motion("arm1", "dive", np.array([0.0, 30.0]), np.array([q0, DIVE])), 1.0)
    with arm.stream() as s:
        with pytest.raises(urcell.MotionError, match="jumped"):
            s.send(q0 + np.radians([0, 0, 0, 0, 0, 25]))
    np.testing.assert_allclose(arm.joints(), q0, atol=1e-4)


def test_a_stream_stops_at_the_floor(cell):
    arm = cell["arm1"]
    path = joint_line(arm.joints(), DIVE, n=600)               # small steps, under the speed cap
    with pytest.raises(urcell.LimitError, match="below min_height"):
        with arm.stream() as s:
            for q in path:
                s.send(q)
    time.sleep(0.5)
    h, _ = lowest_point(arm.joints())
    assert h > arm.cfg.min_height - 0.005
