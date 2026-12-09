import math
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from conftest import GOOD
from urcell.arm import Arm, Cancelled, LimitError
from urcell.config import load_config
from urcell.gripper import SimGripper
from urcell.kinematics import flange_pose, lowest_point, matrix_to_pose, pose_to_matrix, solve_ik
from urcell.poses import PoseError, PoseStore
from urcell.sequence import Runner, SequenceError, SeqStore, parse, plan

READY = np.radians([90.0, -100.0, 100.0, -90.0, -90.0, 0.0])      # tool pointing down, well above the table


class FakeArm:
    """Moves instantly; enough of Arm for plan() and Runner."""

    def __init__(self, cfg, q):
        self.cfg, self.name, self.q = cfg, cfg.name, np.array(q, float)
        self.stops, self.moves = 0, []
        self.ctl = SimpleNamespace(isJointsWithinSafetyLimits=lambda q: True, isPoseWithinSafetyLimits=lambda p: True)

    check_floor = Arm.check_floor

    def joints(self):
        return self.q.copy()

    def tcp_pose(self):
        return matrix_to_pose(flange_pose(self.q))

    def move_joints(self, q, v, a, wait, taught=False):
        assert taught                                                # sequences only go to taught poses
        self.moves.append(("joint", np.round(np.degrees(q), 1).tolist()))
        self.q = np.array(q, float)

    def move_linear(self, pose, v, a, wait, taught=False):
        assert taught
        self.moves.append(("linear", np.round(pose, 3).tolist()))
        self.q = solve_ik(pose_to_matrix(pose), self.q)

    def poll(self):
        return False

    def stop(self):
        self.stops += 1


def below(q, mm):
    """Joints with the tool mm lower, straight down from q."""
    T = flange_pose(q)
    T[2, 3] -= mm / 1000
    return solve_ik(T, q)


@pytest.fixture
def cell(write_config, tmp_path):
    grip = "    gripper: {port: /dev/ttyUSB9}\n"
    text = GOOD.replace("sim_ip: 192.168.56.101\n", "sim_ip: 192.168.56.101\n" + grip)
    text = text.replace("sim_ip: 192.168.56.102\n", "sim_ip: 192.168.56.102\n" + grip)
    cfg = load_config(write_config(text))
    arms = {n: FakeArm(cfg.arms[n], READY) for n in ("arm1", "arm2")}
    poses = PoseStore(tmp_path / "poses.yaml")
    for n in arms:
        poses.save(n, "ready", READY)
        poses.save(n, "above", READY + np.radians([10, 0, 0, 0, 0, 0]))
        poses.save(n, "pick", below(READY + np.radians([10, 0, 0, 0, 0, 0]), 60))
    grippers = {}
    for n, obj in (("arm1", 500), ("arm2", 500)):
        g = SimGripper(object_pos=obj)
        g.FULL_STROKE_S = 0.02
        g.init(wait=False)
        g._init = 1
        grippers[n] = g
    return SimpleNamespace(cfg=cfg, arms=arms, poses=poses, grippers=grippers)


HANDOVER = """
steps:
  - parallel: [{arm: arm1, gripper: open}, {arm: arm2, gripper: open}]
  - {arm: arm1, go: above}
  - {arm: arm1, go: pick, linear: true, speed: 0.5}
  - {arm: arm1, gripper: close, expect: gripped}
  - {arm: arm1, go: above, linear: true}
  - {arm: arm2, go: above}
  - {arm: arm2, gripper: close, expect: gripped}
  - {arm: arm1, gripper: open, expect: empty}
  - {wait: 0.05}
  - parallel: [{arm: arm1, go: ready}, {arm: arm2, go: ready}]
"""


def seq(text=HANDOVER, name="t"):
    return parse(yaml.safe_load(text), name)


def test_example_handover_file_parses():
    s = SeqStore().load("handover")
    assert s.arms == ["arm1", "arm2"] and s.gripper_arms == ["arm1", "arm2"] and len(s.steps) == 19
    assert sum(a.linear for st in s.steps for a in st.actions) == 7


@pytest.mark.parametrize("text, match", [
    ("steps: []", "non-empty"),
    ("steps: [{arm: arm1}]", "exactly one of go"),
    ("steps: [{arm: arm1, go: a, gripper: open}]", "exactly one of go"),
    ("steps: [{arm: arm1, go: a, fast: true}]", "unknown key"),
    ("steps: [{arm: arm1, gripper: half}]", "open, close or 0..1000"),
    ("steps: [{arm: arm1, gripper: 1500}]", "open, close or 0..1000"),
    ("steps: [{arm: arm1, go: a, expect: gripped}]", "expect: is for gripper"),
    ("steps: [{arm: arm1, gripper: close, expect: maybe}]", "gripped or empty"),
    ("steps: [{arm: arm1, go: a, speed: 2}]", "fraction"),
    ("steps: [{arm: arm1, gripper: open, linear: true}]", "for go: steps"),
    ("steps: [{parallel: [{arm: arm1, go: a}, {arm: arm1, go: b}]}]", "one action per arm"),
    ("steps: [{parallel: [{arm: arm1, go: a}]}]", "two or more"),
    ("steps: [{wait: 600}]", "wait: seconds"),
    ("speed: 0\nsteps: [{wait: 1}]", "fraction"),
    ("stepz: [{wait: 1}]", "unknown key"),
])
def test_bad_sequences_are_rejected(text, match):
    with pytest.raises(SequenceError, match=match):
        seq(text)


def test_plan_fills_in_moves_and_checks_them(cell):
    s = plan(seq(), cell.arms, cell.poses, 0.5)
    pick = s.steps[2].actions[0]
    assert pick.linear and pick.size == "60 mm" and pick.lowest_mm > 30
    np.testing.assert_allclose(pick.tcp[:3], cell.arms["arm1"].tcp_pose()[:3] + matrix_to_pose(
        flange_pose(cell.poses.get("arm1", "pick")))[:3] - cell.arms["arm1"].tcp_pose()[:3], atol=1e-6)
    assert s.steps[1].actions[0].q0 is not None and s.seconds > 0
    assert "straight line to pick at 0.5x (60 mm" in s.steps[2].describe()
    with pytest.raises(PoseError):
        plan(seq("steps: [{arm: arm1, go: nowhere}]"), cell.arms, cell.poses)
    with pytest.raises(SequenceError, match="arm3"):
        plan(seq("steps: [{arm: arm3, go: ready}]"), cell.arms, cell.poses)


def test_taught_poses_may_be_below_the_floor_but_paths_may_not_dip(cell):
    low = READY.copy()
    low[1] = math.radians(-10)                       # shoulder swung down toward the table
    assert lowest_point(low)[0] < 0.03
    cell.poses.save("arm1", "low", low)
    s = plan(seq("steps: [{arm: arm1, go: low}, {arm: arm1, go: ready}]"), cell.arms, cell.poses)
    assert s.steps[0].actions[0].lowest_mm < 30      # someone guided the arm there, so it's allowed
    arm = cell.arms["arm1"]
    with pytest.raises(LimitError, match="min_height"):
        arm.check_floor([READY, low], "a jog")                       # not a taught pose: refused as before
    with pytest.raises(LimitError, match="below min_height"):
        arm.check_floor([READY, low, READY], "a dip", from_here=True, taught=True)   # both ends are high
    lower = low.copy()
    lower[1] = math.radians(-5)
    with pytest.raises(LimitError, match="lower than the taught pose"):
        arm.check_floor([READY, lower, low], "a dip", taught=True)
    with pytest.raises(LimitError, match="lower than where the arm is now and the taught pose"):
        arm.check_floor([low, lower, low], "a dip", from_here=True, taught=True)
    arm.check_floor([low, READY], "back up", from_here=True)          # raising it is always allowed


def test_plan_refuses_odd_straight_lines(cell):
    flipped = solve_ik(flange_pose(READY), np.radians([90, -20, -110, -140, -90, 0]))   # same tool pose, elbow down
    assert np.abs(flipped - READY).max() > math.radians(90)
    cell.poses.save("arm1", "flipped", flipped)
    with pytest.raises(LimitError, match="different arm configuration|no straight-line path"):
        plan(seq("steps: [{arm: arm1, go: flipped, linear: true}]"), cell.arms, cell.poses)


def test_runner_does_the_handover(cell):
    s = plan(seq(), cell.arms, cell.poses, 0.5)
    log = []
    r = Runner(s, cell.arms, cell.grippers, log=log.append)
    r.run()
    assert r.current == len(s.steps) + 1
    for n in ("arm1", "arm2"):
        np.testing.assert_allclose(cell.arms[n].q, READY, atol=1e-9)
    assert [m[0] for m in cell.arms["arm1"].moves] == ["joint", "linear", "linear", "joint"]
    assert cell.grippers["arm1"].position() == 1000 and cell.grippers["arm2"].position() == 500
    assert r.holding == {"arm2"}                                    # arm1 let go, arm2 has it
    assert any("arm1 gripper: gripped at 500" in m for m in log)


def test_a_missed_grasp_stops_everything(cell):
    cell.grippers["arm1"].object_pos = None                         # nothing between the fingers
    s = plan(seq(), cell.arms, cell.poses, 0.5)
    with pytest.raises(SequenceError, match="closed on nothing"):
        Runner(s, cell.arms, cell.grippers).run()
    assert all(a.stops == 1 for a in cell.arms.values())
    np.testing.assert_allclose(cell.arms["arm1"].q, cell.poses.get("arm1", "pick"), atol=1e-4)   # went no further


def test_a_drop_while_holding_stops_everything(cell):
    s = plan(seq(), cell.arms, cell.poses, 0.5)
    g = cell.grippers["arm1"]
    real_state, calls = g.state, []

    def state():
        calls.append(1)
        return 3 if r.holding else real_state()                     # slips as soon as it's held
    g.state = state
    r = Runner(s, cell.arms, cell.grippers)
    with pytest.raises(SequenceError, match="arm1 gripper lost the object"):
        r.run()
    assert r.current <= 6


def test_cancel_and_operator_steps(cell):
    s = plan(seq(HANDOVER.replace("  - {wait: 0.05}", "  - {pause: check it}")), cell.arms, cell.poses, 0.5)
    asked = []

    def ask(step, prompt):
        asked.append((step.index, prompt))
    Runner(s, cell.arms, cell.grippers, ask=ask).run()
    assert asked == [(9, "check it")]

    s = plan(seq(), cell.arms, cell.poses, 0.5)
    asked.clear()
    Runner(s, cell.arms, cell.grippers, ask=ask, step_mode=True).run()
    assert [i for i, _ in asked] == list(range(1, 11)) and asked[1][1].startswith("next: arm1: joint move to above")

    cancel = threading.Event()

    def ask_then_stop(step, prompt):
        if step.index == 3:
            cancel.set()
    s = plan(seq(), cell.arms, cell.poses, 0.5)
    r = Runner(s, cell.arms, cell.grippers, ask=ask_then_stop, step_mode=True, cancel=cancel)
    with pytest.raises(Cancelled):
        r.run()
    assert r.current == 3 and cell.arms["arm1"].stops >= 1


def test_an_arm_moved_since_the_plan_is_refused(cell):
    s = plan(seq(), cell.arms, cell.poses, 0.5)
    cell.arms["arm1"].q = READY + np.radians([5, 0, 0, 0, 0, 0])   # someone nudged it
    with pytest.raises(SequenceError, match="was it moved"):
        Runner(s, cell.arms, cell.grippers).run()
