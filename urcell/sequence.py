"""Task sequences: taught poses and gripper actions on one or more arms, run in order.

A sequence is a YAML file, sequences/<name>.yaml:

    speed: 0.5                  # optional: scales every move in it (fraction of arms.yaml speeds)
    steps:
      - {arm: arm1, gripper: open}
      - {arm: arm1, go: a1_above_pick}
      - {arm: arm1, go: a1_pick, linear: true, speed: 0.3}
      - {arm: arm1, gripper: close, expect: gripped}
      - {pause: "check the object is seated"}
      - {wait: 0.5}
      - parallel: [{arm: arm1, go: home}, {arm: arm2, go: home}]

  go: POSE        a joint move to a pose saved for that arm (poses.yaml). With linear: true,
                  a straight line of the tool to where that pose puts it. It must arrive in the
                  taught arm configuration, so teach linear targets close to the pose before them.
  speed: F        this move at F x the normal speed (0.01..1)
  gripper: open | close | 0..1000   then waits until the fingers stop (6 s timeout)
  expect: gripped the fingers stopped on something. Closing on nothing also reads "gripped"
                  (the fingertips meet at ~30), so a stop below EMPTY_BELOW counts as a miss.
  expect: empty   they stopped without gripping ("reached")
  wait: SECONDS   (up to 60)
  pause: MESSAGE  wait for the operator (Enter, or Next in ./ur gui)
  parallel: [..]  go / gripper actions on different arms, started together, all awaited

plan() checks the whole sequence before anything moves, from where the arms are now:
  - every pose exists;
  - each move's path stays above the floor (arm and tool);
  - targets are inside the controller's safety limits;
  - straight lines have an IK path that ends at the taught pose.

Runner.run() then executes it:
  - Before each move, the arm must be where the plan expects.
  - An arm holding something (after a passed `expect: gripped`) is watched: a "dropped"
    reading stops everything.
  - Any error, Ctrl-C or STOP stops every arm. A gripper that is moving is halted, but
    one that is holding something keeps holding it.

NOT checked: the arms hitting each other. The cell has no shared frame yet. Teach poses
that keep the arms apart, move one arm at a time when they are close, and run a new
sequence step by step at low speed first.
"""

from __future__ import annotations

import contextlib
import math
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Mapping

import numpy as np
import yaml

from .arm import Cancelled, LimitError, _duration, check_joints
from .config import REPO_ROOT
from .gripper import CLOSED, EMPTY_BELOW, GRIP_STATES, OPEN
from .kinematics import flange_pose, joint_line, linear_path, lowest_on_path, matrix_to_pose, pose_to_matrix

if TYPE_CHECKING:
    from .arm import Arm
    from .poses import PoseStore

SEQ_DIR = REPO_ROOT / "sequences"
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
JOINTS = ("base", "shoulder", "elbow", "wrist 1", "wrist 2", "wrist 3")
LINEAR_END_TOL = math.radians(2.0)   # a straight line must end this close to the taught joints
START_TOL = math.radians(2.0)        # an arm must be this close to where the plan says a move starts
GRIPPER_TIMEOUT = 6.0                # s
GRIPPER_SETTLE = 0.25                # s after a command before the gripper's state means anything
MAX_WAIT = 60.0
ACTION_KEYS = {"arm", "go", "linear", "speed", "gripper", "expect"}


class SequenceError(ValueError):
    pass


@dataclass
class Action:
    """One go / gripper action on one arm. The fields after `expect` are filled in by plan()."""
    arm: str
    pose: str | None = None
    linear: bool = False
    speed: float = 1.0
    gripper: int | None = None
    expect: str | None = None
    q0: np.ndarray | None = None          # planned start (joints)
    q: np.ndarray | None = None           # target joints
    tcp: np.ndarray | None = None         # target TCP pose, for a straight line
    vel: tuple[float, float] = (0.0, 0.0)
    seconds: float = 0.0
    size: str = ""
    lowest_mm: float | None = None
    lowest_part: str = ""

    @property
    def is_move(self) -> bool:
        return self.pose is not None

    def describe(self) -> str:
        if self.is_move:
            s = f"{self.arm}: {'straight line' if self.linear else 'joint move'} to {self.pose}"
            if self.speed != 1.0:
                s += f" at {self.speed:g}x"
            if self.size:
                s += f" ({self.size}, ~{self.seconds:.1f} s, lowest {self.lowest_mm:.0f} mm, {self.lowest_part})"
            return s
        what = {OPEN: "open", CLOSED: "close"}.get(self.gripper, f"to {self.gripper}")
        return f"{self.arm} gripper: {what}" + (f", expect {self.expect}" if self.expect else "")


@dataclass
class Step:
    index: int                      # 1-based, as in the file
    kind: str                       # "do" | "wait" | "pause"
    actions: list[Action] = field(default_factory=list)
    seconds: float = 0.0
    message: str = ""

    def describe(self) -> str:
        if self.kind == "wait":
            return f"wait {self.seconds:g} s"
        if self.kind == "pause":
            return f"pause: {self.message}"
        if len(self.actions) == 1:
            return self.actions[0].describe()
        return "together: " + "; ".join(a.describe() for a in self.actions)


@dataclass
class Seq:
    name: str
    steps: list[Step]
    speed: float = 1.0

    @property
    def arms(self) -> list[str]:
        return list(dict.fromkeys(a.arm for s in self.steps for a in s.actions))

    @property
    def gripper_arms(self) -> list[str]:
        return list(dict.fromkeys(a.arm for s in self.steps for a in s.actions if not a.is_move))

    @property
    def seconds(self) -> float:
        return sum(max((a.seconds for a in s.actions), default=s.seconds) for s in self.steps)


# --------------------------------------------------------------------------- parsing


def _fraction(v, what: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.01 <= v <= 1.0:
        raise SequenceError(f"{what}: a fraction 0.01..1 of the arms.yaml speeds, got {v!r}")
    return float(v)


def _action(r, at: str) -> Action:
    if not isinstance(r, dict):
        raise SequenceError(f"{at}: expected a mapping like {{arm: arm1, go: home}}, got {r!r}")
    extra = set(r) - ACTION_KEYS
    if extra:
        raise SequenceError(f"{at}: unknown key(s) {', '.join(sorted(map(str, extra)))}")
    arm = r.get("arm")
    if not isinstance(arm, str):
        raise SequenceError(f"{at}: needs arm: (which arm)")
    if ("go" in r) == ("gripper" in r):
        raise SequenceError(f"{at}: needs exactly one of go: or gripper:")
    if "go" in r:
        if "expect" in r:
            raise SequenceError(f"{at}: expect: is for gripper steps")
        pose, linear = r["go"], r.get("linear", False)
        if not isinstance(pose, str):
            raise SequenceError(f"{at}: go: takes a saved pose's name")
        if not isinstance(linear, bool):
            raise SequenceError(f"{at}: linear: true or false")
        return Action(arm, pose=pose, linear=linear, speed=_fraction(r.get("speed", 1.0), f"{at}: speed"))
    if "linear" in r or "speed" in r:
        raise SequenceError(f"{at}: linear: and speed: are for go: steps")
    g = r["gripper"]
    pos = {"open": OPEN, "close": CLOSED}.get(g) if isinstance(g, str) else g
    if isinstance(pos, bool) or not isinstance(pos, int) or not CLOSED <= pos <= OPEN:
        raise SequenceError(f"{at}: gripper: open, close or 0..1000, got {g!r}")
    expect = r.get("expect")
    if expect not in (None, "gripped", "empty"):
        raise SequenceError(f"{at}: expect: gripped or empty, got {expect!r}")
    return Action(arm, gripper=pos, expect=expect)


def parse(data, name: str = "sequence") -> Seq:
    where = f"sequence {name!r}"
    if not isinstance(data, dict):
        raise SequenceError(f"{where}: expected a mapping with steps:")
    extra = set(data) - {"speed", "steps", "description"}
    if extra:
        raise SequenceError(f"{where}: unknown key(s) {', '.join(sorted(map(str, extra)))}")
    speed = _fraction(data.get("speed", 1.0), f"{where}: speed")
    raw = data.get("steps")
    if not isinstance(raw, list) or not raw:
        raise SequenceError(f"{where}: steps: must be a non-empty list")
    steps = []
    for i, r in enumerate(raw, 1):
        at = f"{where} step {i}"
        if isinstance(r, dict) and "parallel" in r:
            items = r["parallel"]
            if set(r) != {"parallel"} or not isinstance(items, list) or len(items) < 2:
                raise SequenceError(f"{at}: parallel: takes a list of two or more go / gripper actions, nothing else")
            acts = [_action(x, at) for x in items]
            if len({a.arm for a in acts}) != len(acts):
                raise SequenceError(f"{at}: parallel: one action per arm")
            steps.append(Step(i, "do", acts))
        elif isinstance(r, dict) and "wait" in r:
            s = r["wait"]
            if set(r) != {"wait"} or isinstance(s, bool) or not isinstance(s, (int, float)) or not 0 < s <= MAX_WAIT:
                raise SequenceError(f"{at}: wait: seconds, 0..{MAX_WAIT:g}")
            steps.append(Step(i, "wait", seconds=float(s)))
        elif isinstance(r, dict) and "pause" in r:
            if set(r) != {"pause"}:
                raise SequenceError(f"{at}: pause: takes a message, nothing else")
            steps.append(Step(i, "pause", message=str(r["pause"])))
        else:
            steps.append(Step(i, "do", [_action(r, at)]))
    return Seq(name, steps, speed)


class SeqStore:
    def __init__(self, root: str | Path = SEQ_DIR):
        self.root = Path(root)

    def path(self, name: str) -> Path:
        return self.root / f"{name}.yaml"

    def names(self) -> list[str]:
        return sorted(p.stem for p in self.root.glob("*.yaml")) if self.root.is_dir() else []

    def load(self, name: str) -> Seq:
        if not NAME_RE.match(name or ""):
            raise SequenceError(f"sequence name {name!r}: letters, digits, _ and - only")
        p = self.path(name)
        if not p.exists():
            raise SequenceError(f"no sequence {name!r} in {self.root.name}/ (have: {', '.join(self.names()) or 'none'})")
        try:
            data = yaml.safe_load(p.read_text())
        except yaml.YAMLError as e:
            raise SequenceError(f"{p.name}: not valid YAML: {e}") from e
        return parse(data, name)


# --------------------------------------------------------------------------- planning


def _locked(locks: Mapping | None, name: str):
    return (locks or {}).get(name) or contextlib.nullcontext()


def plan(seq: Seq, arms: Mapping[str, "Arm"], poses: "PoseStore", scale: float = 1.0, *,
         locks: Mapping | None = None, controller: bool = True) -> Seq:
    """Check the whole sequence from where the arms are now and fill in every move. Raises on
    the first problem. controller=False skips the controller's safety-limit queries (they need
    control); run time checks them again anyway."""
    if not 0.01 <= scale <= 1.0:
        raise SequenceError("speed scale: 0.01..1")
    missing = [n for n in seq.arms if n not in arms]
    if missing:
        raise SequenceError(f"sequence {seq.name!r} uses {', '.join(missing)}, which isn't connected")
    q, offset = {}, {}
    for n in seq.arms:
        with _locked(locks, n):
            q[n], tcp = arms[n].joints(), arms[n].tcp_pose()
        offset[n] = np.linalg.inv(flange_pose(q[n])) @ pose_to_matrix(tcp)     # flange -> TCP
    for step in seq.steps:
        for act in step.actions:
            arm, n = arms[act.arm], act.arm
            if not act.is_move:
                if arm.cfg.gripper is None:
                    raise SequenceError(f"step {step.index}: {n} has no gripper in arms.yaml")
                continue
            what = f"step {step.index} ({n} to {act.pose})"
            target = check_joints(poses.get(n, act.pose))
            m, f = arm.cfg.motion, scale * seq.speed * act.speed
            act.q0 = q[n].copy()
            if act.linear:
                T0, T1 = flange_pose(act.q0) @ offset[n], flange_pose(target) @ offset[n]
                tcp0, tcp1 = matrix_to_pose(T0), matrix_to_pose(T1)
                qs = linear_path(act.q0, tcp0, tcp1)
                if qs is None:
                    raise LimitError(f"{what}: no straight-line path (no IK solution along it). "
                                     "Make it a joint move, or teach a waypoint in between")
                off = np.abs(qs[-1] - target)
                if off.max() > LINEAR_END_TOL:
                    j = int(np.argmax(off))
                    raise LimitError(f"{what}: a straight line arrives in a different arm configuration than "
                                     f"the taught pose ({math.degrees(off[j]):.0f} deg off on {JOINTS[j]}). "
                                     "Use a joint move")
                act.tcp, act.vel = tcp1, (m.linear_speed * f, m.linear_accel * f)
                dist = float(np.linalg.norm(tcp1[:3] - tcp0[:3]))
                act.seconds, act.size = _duration(dist, *act.vel), f"{dist * 1000:.0f} mm"
                if controller:
                    with _locked(locks, n):
                        ok = arm.ctl.isPoseWithinSafetyLimits(tcp1.tolist())
                    if not ok:
                        raise LimitError(f"{what}: the tool pose is outside {n}'s safety limits")
            else:
                qs = joint_line(act.q0, target)
                d = np.abs(target - act.q0)
                j = int(np.argmax(d))
                act.vel = (m.joint_speed * f, m.joint_accel * f)
                act.seconds, act.size = _duration(float(d[j]), *act.vel), f"{math.degrees(d[j]):.1f} deg {JOINTS[j]}"
                if controller:
                    with _locked(locks, n):
                        ok = arm.ctl.isJointsWithinSafetyLimits(target.tolist())
                    if not ok:
                        raise LimitError(f"{what}: outside {n}'s safety limits (pendant joint limits / planes)")
            arm.check_floor(qs, what, from_here=True, taught=True)     # every target is a taught pose
            h, part, _ = lowest_on_path(qs, arm.cfg.tool)
            act.lowest_mm, act.lowest_part = h * 1000, part
            act.q, q[n] = target, target
    return seq


# --------------------------------------------------------------------------- running


class Runner:
    """Runs a planned sequence.

    locks:  per arm, held for every controller call (./ur gui shares the arms with its poller).
    cancel: set it (a STOP) and the run stops at the next check, stopping every arm.
    ask:    ask(step, prompt) blocks until the operator says go (pause steps, and every step
            with step_mode), or raises Cancelled.
    log:    log(message) for progress.
    """

    def __init__(self, seq: Seq, arms: Mapping[str, "Arm"], grippers: Mapping, *, locks: Mapping | None = None,
                 cancel: threading.Event | None = None, ask: Callable | None = None,
                 log: Callable[[str], None] | None = None, step_mode: bool = False):
        self.seq, self.arms, self.grippers = seq, arms, grippers
        self.locks = locks or {}
        self.cancel = cancel or threading.Event()
        self.ask, self.log = ask, log or (lambda msg: None)
        self.step_mode = step_mode
        self.current = 0                # the step being run (1-based); len(steps) + 1 when done
        self.holding: set[str] = set()  # arms whose gripper passed `expect: gripped` and hasn't moved since

    def _check(self) -> None:
        if self.cancel.is_set():
            raise Cancelled(f"sequence {self.seq.name!r} stopped")

    def _ask(self, step: Step, prompt: str) -> None:
        if self.ask is None:
            raise SequenceError(f"step {step.index} needs the operator, and there is no one to ask")
        self.ask(step, prompt)
        self._check()

    def run(self) -> None:
        try:
            n = len(self.seq.steps)
            for step in self.seq.steps:
                self.current = step.index
                self._check()
                if step.kind == "pause":
                    self._ask(step, step.message)
                    continue
                if self.step_mode:
                    self._ask(step, f"next: {step.describe()}")
                self.log(f"step {step.index}/{n}: {step.describe()}")
                if step.kind == "wait":
                    end = time.monotonic() + step.seconds
                    while (left := end - time.monotonic()) > 0:
                        if self.cancel.wait(min(0.2, left)):
                            self._check()
                        self._watch()
                else:
                    self._do(step)
            self.current = n + 1
        except BaseException:
            self._halt()
            raise

    def _do(self, step: Step) -> None:
        sent: dict[int, float] = {}
        for act in step.actions:
            self._start(act, step)
            sent[id(act)] = time.monotonic()
        pending, last_watch = list(step.actions), 0.0
        while pending:
            self._check()
            for act in list(pending):
                if act.is_move:
                    with _locked(self.locks, act.arm):
                        self._check()
                        running = self.arms[act.arm].poll()      # raises if the move failed
                    if not running:
                        pending.remove(act)
                    continue
                dt = time.monotonic() - sent[id(act)]
                if dt < GRIPPER_SETTLE:
                    continue
                g = self.grippers[act.arm]
                s = g.state()
                if s == 0:
                    if dt > GRIPPER_TIMEOUT:
                        raise SequenceError(f"{act.arm} gripper still moving after {GRIPPER_TIMEOUT:.0f} s")
                    continue
                self._judge(act, s, g.position())
                pending.remove(act)
            if time.monotonic() - last_watch > 0.2:
                self._watch()
                last_watch = time.monotonic()
            time.sleep(0.02)

    def _start(self, act: Action, step: Step) -> None:
        if act.is_move:
            arm = self.arms[act.arm]
            with _locked(self.locks, act.arm):
                self._check()
                off = float(np.max(np.abs(arm.joints() - act.q0)))
                if off > START_TOL:
                    raise SequenceError(f"step {step.index}: {act.arm} is {math.degrees(off):.1f} deg from where the "
                                        "plan has this move start (was it moved?); stopping")
                if act.linear:
                    arm.move_linear(act.tcp, *act.vel, wait=False, taught=True)
                else:
                    arm.move_joints(act.q, *act.vel, wait=False, taught=True)
            return
        g = self.grippers.get(act.arm)
        if g is None:
            raise SequenceError(f"step {step.index}: {act.arm}'s gripper isn't connected")
        self._check()
        self.holding.discard(act.arm)
        g.move(act.gripper, wait=False)

    def _judge(self, act: Action, s: int, pos: int) -> None:
        name = f"{act.arm} gripper"
        if s == -1:
            raise SequenceError(f"{name}: error / not initialized")
        if s == 3:
            raise SequenceError(f"{name}: dropped the object")
        if act.expect == "gripped":
            if s != 2 or pos < EMPTY_BELOW:
                why = "closed on nothing" if s == 2 else f"stopped at {pos} without gripping"
                raise SequenceError(f"{name}: expected to grip something, but it {why} (position {pos}); stopping")
            self.holding.add(act.arm)
            self.log(f"{name}: gripped at {pos}")
        elif act.expect == "empty" and s != 1:
            raise SequenceError(f"{name}: expected empty fingers, but it reads {GRIP_STATES.get(s, s)} at {pos}")

    def _watch(self) -> None:
        for n in list(self.holding):
            s = self.grippers[n].state()
            if s in (3, -1):
                raise SequenceError(f"{n} gripper lost the object (state: {GRIP_STATES.get(s, s)}); stopping")

    def _halt(self) -> None:
        """Stop every arm; halt any gripper that is moving (a holding one keeps holding)."""
        for n, arm in self.arms.items():
            with contextlib.suppress(Exception), _locked(self.locks, n):
                arm.stop()
        for g in self.grippers.values():
            with contextlib.suppress(Exception):
                g.stop()
