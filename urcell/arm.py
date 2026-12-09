"""One UR5e (Arm) and a group of them (Cell), over ur_rtde.

Read-only by default. Pass control=True to upload ur_rtde's control script,
which is what lets this process move the arm.

Moves run asynchronously on the controller while Python polls, so Ctrl-C
stops the arm (a blocking ur_rtde call would ignore Ctrl-C until the move
ended). The pendant e-stop is still the real stop.
"""

from __future__ import annotations

import math
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np

from .config import ArmConfig, Config, Motion, load_config
from .dashboard import Dashboard, DashboardError
from .kinematics import joint_line, linear_path, lowest_on_path, lowest_point
from .poses import pose_store

if TYPE_CHECKING:
    from .stream import Streamer

ROBOT_MODES = {
    -1: "NO_CONTROLLER", 0: "DISCONNECTED", 1: "CONFIRM_SAFETY", 2: "BOOTING",
    3: "POWER_OFF", 4: "POWER_ON", 5: "IDLE", 6: "BACKDRIVE", 7: "RUNNING",
    8: "UPDATING_FIRMWARE",
}
SAFETY_MODES = {
    1: "NORMAL", 2: "REDUCED", 3: "PROTECTIVE_STOP", 4: "RECOVERY",
    5: "SAFEGUARD_STOP", 6: "SYSTEM_EMERGENCY_STOP", 7: "ROBOT_EMERGENCY_STOP",
    8: "VIOLATION", 9: "FAULT", 10: "VALIDATE_JOINT_ID", 11: "UNDEFINED_SAFETY_MODE",
    12: "AUTOMATIC_MODE_SAFEGUARD_STOP", 13: "SYSTEM_THREE_POSITION_ENABLING_STOP",
}
CAN_MOVE = ("NORMAL", "REDUCED")

JOINT_LIMIT = 2 * math.pi        # every UR5e joint is +-360 deg
ARRIVED_JOINT_TOL = 0.005        # rad (~0.3 deg)
ARRIVED_POS_TOL = 0.002          # m
ARRIVED_ROT_TOL = 0.01           # rad


class ArmError(RuntimeError):
    """Base class for everything this module raises on purpose."""


class NotReady(ArmError):
    """The arm is not in a state that allows the request (powered off, stopped, local mode, ...)."""


class LimitError(ArmError, ValueError):
    """The request is outside arms.yaml's caps or the arm's reach / safety limits."""


class MotionError(ArmError):
    """A move was refused, interrupted, or ended away from its target."""


class Cancelled(MotionError):
    """A playback or stream stopped on request (a GUI STOP), not by a fault."""


def sim_default() -> bool:
    return os.environ.get("URCELL_SIM", "").lower() not in ("", "0", "false", "no")


# --------------------------------------------------------------------------- pure helpers


def check_joints(q: Sequence[float]) -> np.ndarray:
    a = np.asarray(q, dtype=float)
    if a.shape != (6,) or not np.all(np.isfinite(a)):
        raise LimitError(f"joint target must be 6 finite numbers (radians), got {q!r}")
    if np.any(np.abs(a) > JOINT_LIMIT):
        raise LimitError(f"joint target {np.degrees(a).round(1).tolist()} deg is beyond +-360 deg")
    return a


def check_pose(pose: Sequence[float]) -> np.ndarray:
    a = np.asarray(pose, dtype=float)
    if a.shape != (6,) or not np.all(np.isfinite(a)):
        raise LimitError(f"TCP pose must be [x, y, z, rx, ry, rz] (m, rad), got {pose!r}")
    return a


def resolve_motion(m: Motion, kind: str, speed: float | None, accel: float | None) -> tuple[float, float]:
    """Fill in defaults for a joint or linear move and enforce the caps. kind: 'joint' | 'linear'."""
    unit_v, unit_a = ("rad/s", "rad/s^2") if kind == "joint" else ("m/s", "m/s^2")
    v = getattr(m, f"{kind}_speed") if speed is None else float(speed)
    a = getattr(m, f"{kind}_accel") if accel is None else float(accel)
    vmax, amax = getattr(m, f"max_{kind}_speed"), getattr(m, f"max_{kind}_accel")
    if not (math.isfinite(v) and v > 0) or not (math.isfinite(a) and a > 0):
        raise LimitError(f"{kind} speed and acceleration must be > 0, got {v}, {a}")
    if v > vmax:
        raise LimitError(f"{kind} speed {v} {unit_v} is above max_{kind}_speed {vmax} in arms.yaml")
    if a > amax:
        raise LimitError(f"{kind} acceleration {a} {unit_a} is above max_{kind}_accel {amax} in arms.yaml")
    return v, a


def rotation_angle(rv_a: Sequence[float], rv_b: Sequence[float]) -> float:
    """Angle (rad) between two axis-angle orientations."""
    ra, rb = _rotvec_to_matrix(rv_a), _rotvec_to_matrix(rv_b)
    c = (np.trace(ra.T @ rb) - 1.0) / 2.0
    return float(math.acos(max(-1.0, min(1.0, c))))


def _rotvec_to_matrix(rv: Sequence[float]) -> np.ndarray:
    rv = np.asarray(rv, dtype=float)
    th = float(np.linalg.norm(rv))
    if th < 1e-12:
        return np.eye(3)
    k = rv / th
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * kx + (1 - math.cos(th)) * (kx @ kx)


# --------------------------------------------------------------------------- Arm


@dataclass(frozen=True)
class ArmState:
    name: str
    host: str
    robot_mode: str
    safety_mode: str
    joints: np.ndarray        # rad
    tcp: np.ndarray           # [x, y, z, rx, ry, rz], m and rad
    speed_slider: float       # pendant speed slider, 0..1 (scales every move)


class Arm:
    """One UR5e. Use as a context manager, or call close()."""

    def __init__(self, cfg: ArmConfig, *, sim: bool | None = None, control: bool = False):
        self.cfg = cfg
        self.name = cfg.name
        self.sim = sim_default() if sim is None else sim
        self.host = cfg.host(self.sim)
        self.dash: Dashboard | None = None
        self._rx = None
        self._ctl = None
        self._moving: str | None = None          # "joint" | "linear" while a move runs
        self._target: tuple[str, np.ndarray] | None = None
        self._deadline = 0.0
        self._freedrive = False
        try:
            try:
                self.dash = Dashboard(self.host)
            except DashboardError as e:
                raise NotReady(f"{self.name}: {e}. Run ./ur {'--sim ' if self.sim else ''}check {self.name}") from None
            import rtde_receive
            try:
                self._rx = rtde_receive.RTDEReceiveInterface(self.host, cfg.rtde_frequency)
            except RuntimeError as e:
                raise NotReady(f"{self.name}: RTDE connection to {self.host} failed ({e})") from None
            if control:
                self.take_control()
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------------ lifecycle

    def __enter__(self) -> Arm:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"Arm({self.name!r}, host={self.host!r}, control={self._ctl is not None})"

    def close(self) -> None:
        try:
            self.release_control()
        except Exception:
            pass
        if self._rx is not None:
            try:
                self._rx.disconnect()
            except Exception:
                pass
            self._rx = None
        if self.dash is not None:
            self.dash.close()
            self.dash = None

    # ------------------------------------------------------------------ raw access

    @property
    def rx(self):
        """The ur_rtde RTDEReceiveInterface, for anything not wrapped here."""
        return self._rx

    @property
    def ctl(self):
        """The ur_rtde RTDEControlInterface (servoJ, speedL, forceMode, ...). Needs control."""
        if self._ctl is None:
            raise NotReady(f"{self.name}: opened read-only; use control=True or arm.take_control()")
        return self._ctl

    @property
    def has_control(self) -> bool:
        return self._ctl is not None and self._ctl.isProgramRunning()

    # ------------------------------------------------------------------ reading

    def joints(self) -> np.ndarray:
        """Actual joint angles, rad, base -> wrist 3."""
        self._check_rx()
        return np.asarray(self._rx.getActualQ(), dtype=float)

    def tcp_pose(self) -> np.ndarray:
        """Actual TCP pose [x, y, z, rx, ry, rz] in the base frame (m, axis-angle rad)."""
        self._check_rx()
        return np.asarray(self._rx.getActualTCPPose(), dtype=float)

    def robot_mode(self) -> str:
        self._check_rx()
        m = int(self._rx.getRobotMode())
        return ROBOT_MODES.get(m, f"UNKNOWN({m})")

    def safety_mode(self) -> str:
        self._check_rx()
        m = int(self._rx.getSafetyMode())
        return SAFETY_MODES.get(m, f"UNKNOWN({m})")

    def state(self) -> ArmState:
        return ArmState(
            name=self.name, host=self.host,
            robot_mode=self.robot_mode(), safety_mode=self.safety_mode(),
            joints=self.joints(), tcp=self.tcp_pose(),
            speed_slider=float(self._rx.getTargetSpeedFraction()),
        )

    def _check_rx(self) -> None:
        if self._rx is None or not self._rx.isConnected():
            raise NotReady(f"{self.name}: RTDE connection to {self.host} is closed")

    # ------------------------------------------------------------------ control

    def take_control(self) -> None:
        """Upload ur_rtde's control script, or restart it after a stop.

        This is never done behind your back: if the script is stopped from the
        pendant, a protective stop, or `./ur stop`, moves raise until you call
        this again.
        """
        mode, safety = self.robot_mode(), self.safety_mode()
        if mode != "RUNNING":
            raise NotReady(f"{self.name}: robot mode is {mode}, needs RUNNING. "
                           f"Run ./ur {'--sim ' if self.sim else ''}bringup {self.name}")
        if safety not in CAN_MOVE:
            raise NotReady(f"{self.name}: safety mode is {safety}. {_safety_hint(safety, self.name, self.sim)}")
        if not self.sim and self.dash.is_remote_control() is False:
            raise NotReady(f"{self.name}: the pendant is in Local mode. Switch it to Remote Control "
                           "(icon at the top right of the pendant); see README 'First connection'")
        if self._ctl is None:
            import rtde_control
            R = rtde_control.RTDEControlInterface
            # ur_rtde's own remote-control check is flaky (it sometimes reads the dashboard
            # banner as the answer), so it is off and the deterministic check above is used.
            flags = R.FLAG_UPLOAD_SCRIPT | R.FLAG_DISABLE_REMOTE_CONTROL_CHECK
            try:
                self._ctl = R(self.host, self.cfg.rtde_frequency, flags)
            except RuntimeError as e:
                raise NotReady(f"{self.name}: could not start the control script ({e}). "
                               f"Run ./ur {'--sim ' if self.sim else ''}check {self.name}") from None
        elif not self._ctl.isProgramRunning():
            self._ctl.reuploadScript()
        _wait_for(self._ctl.isProgramRunning, 5.0,
                  NotReady(f"{self.name}: control script did not start within 5 s"))
        if self.cfg.tcp is not None:
            self._ctl.setTcp(list(self.cfg.tcp))
        if self.cfg.payload is not None:
            self._ctl.setPayload(self.cfg.payload.mass, list(self.cfg.payload.cog))

    def release_control(self) -> None:
        """Stop and remove ur_rtde's control script. The arm stays connected read-only."""
        if self._ctl is None:
            return
        try:
            if self._ctl.isProgramRunning():
                if self._freedrive:
                    self.freedrive_off()
                if self._moving:
                    self.stop()
                self._ctl.stopScript()
        finally:
            try:
                self._ctl.disconnect()
            except Exception:
                pass
            self._ctl = None
            self._freedrive = False
            self._finish()

    def _ready_to_move(self) -> None:
        ctl = self.ctl
        if self._freedrive:
            raise MotionError(f"{self.name}: in freedrive; end it before moving")
        if self._moving:
            raise MotionError(f"{self.name}: a move is still running; wait() or stop() it first")
        safety = self.safety_mode()
        if safety not in CAN_MOVE:
            raise NotReady(f"{self.name}: safety mode is {safety}. {_safety_hint(safety, self.name, self.sim)}")
        if not ctl.isProgramRunning():
            raise NotReady(f"{self.name}: the control script is not running (stopped from the pendant, "
                           "./ur stop, or a protective stop). Call arm.take_control() to resume.")

    def move_joints(self, q: Sequence[float], speed: float | None = None,
                    accel: float | None = None, *, wait: bool = True, taught: bool = False) -> None:
        """moveJ to joint angles q (rad). speed/accel default to arms.yaml and may not exceed its caps.

        taught=True says q is a pose saved by hand (poses.yaml), for the floor check: see check_floor.
        """
        self._start_joints(*self._prepare_joints(q, speed, accel, taught))
        if wait:
            self.wait()

    def check_move(self, q: Sequence[float], speed: float | None = None, accel: float | None = None,
                   *, taught: bool = False) -> None:
        """Run every check move_joints(q) would run (caps, safety limits, floor) without moving."""
        self._prepare_joints(q, speed, accel, taught)

    def _prepare_joints(self, q, speed, accel, taught: bool = False) -> tuple[np.ndarray, float, float]:
        """Every check a joint move needs, without moving."""
        q = check_joints(q)
        v, a = resolve_motion(self.cfg.motion, "joint", speed, accel)
        self._ready_to_move()
        if not self._ctl.isJointsWithinSafetyLimits(q.tolist()):
            raise LimitError(f"{self.name}: target {np.degrees(q).round(2).tolist()} deg is outside the "
                             "arm's safety limits (joint limits / safety planes set on the pendant)")
        self.check_floor(joint_line(self.joints(), q), "the move", from_here=True, taught=taught)
        return q, v, a

    def check_floor(self, qs: Sequence[Sequence[float]], what: str = "the motion", *,
                    from_here: bool = False, taught: bool = False) -> None:
        """Raise LimitError if any configuration in qs takes the arm's surface below min_height (arms.yaml).

        The floor is a margin over a deliberately fat model of the arm and tool, so a
        gripper picking something off the table is "below" it. Two ends of a move are
        trusted anyway, because the arm has really been there:

        from_here=True says qs[0] is where the arm is now (an arm parked low, or a tool
        estimate that is too long). taught=True says qs[-1] is a pose someone guided the
        arm to by hand and saved. Then the move may go as low as the lower of those
        trusted ends, and no lower: a path that dips below both is still refused.
        """
        floor = self.cfg.min_height
        if floor is None:
            return
        h, point, _ = lowest_on_path(qs, self.cfg.tool)
        if h >= floor:
            return
        h0 = lowest_point(qs[0], self.cfg.tool)[0] if from_here else math.inf
        h1 = lowest_point(qs[-1], self.cfg.tool)[0] if taught else math.inf
        low = min(h0, h1)
        if low < floor:
            if h >= low - 0.001:
                return
            if h1 < floor:
                raise LimitError(f"{self.name}: {what} would take the {point} to {h * 1000:.0f} mm, lower than "
                                 f"{'where the arm is now and ' if from_here else ''}the taught pose itself "
                                 f"({low * 1000:.0f} mm); min_height is {floor * 1000:.0f} mm. Teach a waypoint "
                                 "in between, or approach it in a straight line")
            raise LimitError(f"{self.name}: the arm is already below the floor ({h0 * 1000:.0f} mm, min_height "
                             f"{floor * 1000:.0f} mm) and {what} would take the {point} lower, to "
                             f"{h * 1000:.0f} mm. Only moves that raise it are allowed")
        raise LimitError(f"{self.name}: {what} takes the arm's surface at the {point} to {h * 1000:.0f} mm "
                         f"above the base's mounting surface, below min_height {floor * 1000:.0f} mm "
                         "in arms.yaml (it would hit the table)")

    def _start_joints(self, q: np.ndarray, v: float, a: float) -> None:
        dist = float(np.max(np.abs(q - self.joints())))
        if not self._ctl.moveJ(q.tolist(), v, a, True):
            raise MotionError(f"{self.name}: controller refused moveJ")
        self._moving, self._target = "joint", ("joint", q)
        self._deadline = time.monotonic() + 5.0 + 3.0 * _duration(dist, v, a)

    def move_linear(self, pose: Sequence[float], speed: float | None = None,
                    accel: float | None = None, *, wait: bool = True, taught: bool = False) -> None:
        """moveL to TCP pose [x, y, z, rx, ry, rz] (m, rad) in a straight line.

        taught=True says the pose is where a hand-taught pose puts the tool (see check_floor).
        """
        pose = check_pose(pose)
        v, a = resolve_motion(self.cfg.motion, "linear", speed, accel)
        self._ready_to_move()
        if not self._ctl.isPoseWithinSafetyLimits(pose.tolist()):
            raise LimitError(f"{self.name}: pose {pose.round(4).tolist()} is unreachable or outside "
                             "the arm's safety limits")
        if self.cfg.min_height is not None:
            qs = linear_path(self.joints(), self.tcp_pose(), pose)
            if qs is None:
                raise LimitError(f"{self.name}: can't check the floor along that straight line (no joint "
                                 "solution near the arm's current one; a singularity on the way?). Use a joint move")
            self.check_floor(qs, "the straight-line move", from_here=True, taught=taught)
        dist = float(np.linalg.norm(pose[:3] - self.tcp_pose()[:3]))
        if not self._ctl.moveL(pose.tolist(), v, a, True):
            raise MotionError(f"{self.name}: controller refused moveL")
        self._moving, self._target = "linear", ("linear", pose)
        self._deadline = time.monotonic() + 5.0 + 3.0 * _duration(dist, v, a)
        if wait:
            self.wait()

    def go(self, pose_name: str, speed: float | None = None, accel: float | None = None,
           *, wait: bool = True) -> None:
        """moveJ to a named pose from poses.yaml (poses.sim.yaml in simulation)."""
        self.move_joints(self.pose(pose_name), speed, accel, wait=wait, taught=True)

    def pose(self, pose_name: str) -> np.ndarray:
        return pose_store(self.sim).get(self.name, pose_name)

    @property
    def moving(self) -> bool:
        return self._moving is not None

    def poll(self) -> bool:
        """For a move started with wait=False: True while running, False once arrived. Raises on failure."""
        if not self._moving:
            return False
        if self._moving == "servo":      # a stream: its owner sends every tick and ends it
            return True
        ctl = self._ctl
        if ctl.getAsyncOperationProgressEx().isAsyncOperationRunning():
            if self.safety_mode() not in CAN_MOVE or not ctl.isProgramRunning():
                self._finish()
                self._raise_why_stopped()
            if time.monotonic() > self._deadline:
                self.stop()
                raise MotionError(f"{self.name}: move took far longer than expected; stopped it")
            return True
        self._finish()
        self._check_arrived()
        return False

    def wait(self) -> None:
        """Block until the current move ends. Ctrl-C (or any error) stops the arm first."""
        wait_all([self])

    def stop(self) -> None:
        """Decelerate to a stop (ur_rtde stopJ / stopL defaults: 2 rad/s^2, 10 m/s^2)."""
        if self._ctl is None or not self._ctl.isProgramRunning():
            self._finish()   # nothing of ours is running to stop
            return
        try:
            if self._moving == "linear":
                self._ctl.stopL()
            elif self._moving == "servo":
                self._ctl.servoStop()
            else:
                self._ctl.stopJ()
        finally:
            self._finish()

    @contextmanager
    def stream(self, hz: float = 125.0) -> Iterator["Streamer"]:
        """Stream joint targets with servoJ: for replay, teleop and policies. See urcell.stream."""
        from .stream import Streamer
        self._ready_to_move()
        s = Streamer(self, hz)
        self._moving = "servo"
        try:
            yield s
        finally:
            self.stop()

    @property
    def in_freedrive(self) -> bool:
        return self._freedrive

    def freedrive_on(self) -> None:
        """Hand-guiding mode until freedrive_off(). Moves are refused meanwhile."""
        self._ready_to_move()
        if not self._ctl.teachMode():
            raise MotionError(f"{self.name}: controller refused freedrive")
        self._freedrive = True

    def freedrive_off(self) -> None:
        if not self._freedrive:
            return
        try:
            if self._ctl is not None and self._ctl.isProgramRunning():
                self._ctl.endTeachMode()
        finally:
            self._freedrive = False

    @contextmanager
    def freedrive(self) -> Iterator[Arm]:
        """Hand-guiding mode for the duration of the with-block."""
        self.freedrive_on()
        try:
            yield self
        finally:
            self.freedrive_off()

    def is_steady(self, timeout: float = 1.0) -> bool:
        """True once the arm is fully at rest (URScript is_steady()); waits up to timeout."""
        ctl = self.ctl
        deadline = time.monotonic() + timeout
        while not ctl.isSteady():
            if time.monotonic() > deadline:
                return False
            time.sleep(0.02)
        return True

    # ------------------------------------------------------------------ internals

    def _finish(self) -> None:
        self._moving = None

    def _raise_why_stopped(self) -> None:
        safety = self.safety_mode()
        if safety not in CAN_MOVE:
            raise MotionError(f"{self.name}: move interrupted: {safety}. {_safety_hint(safety, self.name, self.sim)}")
        raise MotionError(f"{self.name}: move interrupted: the control script stopped "
                          "(pendant stop or ./ur stop). Call arm.take_control() to resume.")

    def _check_arrived(self) -> None:
        if self._target is None:
            return
        kind, target = self._target
        self._target = None

        def error() -> tuple[float, float]:
            if kind == "joint":
                return float(np.max(np.abs(self.joints() - target))), 0.0
            tcp = self.tcp_pose()
            return float(np.linalg.norm(tcp[:3] - target[:3])), rotation_angle(tcp[3:], target[3:])

        deadline = time.monotonic() + 0.5
        while True:
            lin, rot = error()
            ok = lin <= ARRIVED_JOINT_TOL if kind == "joint" else (lin <= ARRIVED_POS_TOL and rot <= ARRIVED_ROT_TOL)
            if ok:
                return
            if time.monotonic() > deadline:
                break
            time.sleep(0.02)
        if self.safety_mode() not in CAN_MOVE or not self._ctl.isProgramRunning():
            self._raise_why_stopped()
        what = f"{math.degrees(lin):.2f} deg" if kind == "joint" else f"{lin * 1000:.1f} mm / {math.degrees(rot):.2f} deg"
        raise MotionError(f"{self.name}: move ended {what} away from its target")


def wait_all(arms: Iterable[Arm]) -> None:
    """Wait for every arm's current move. Ctrl-C or a failure on any arm stops all of them."""
    arms = list(arms)
    try:
        pending = [a for a in arms if a.moving]
        while pending:
            pending = [a for a in pending if a.poll()]
            if pending:
                time.sleep(0.01)
    except BaseException:
        for a in arms:
            try:
                a.stop()
            except Exception:
                pass
        raise


def _duration(dist: float, v: float, a: float) -> float:
    """Time for a trapezoidal move of length dist."""
    if dist <= v * v / a:
        return 2.0 * math.sqrt(dist / a)
    return dist / v + v / a


def _wait_for(cond: Callable[[], bool], timeout: float, err: Exception) -> None:
    deadline = time.monotonic() + timeout
    while not cond():
        if time.monotonic() > deadline:
            raise err
        time.sleep(0.05)


def _safety_hint(safety: str, name: str, sim: bool = False) -> str:
    ur = "./ur --sim" if sim else "./ur"
    if safety == "PROTECTIVE_STOP":
        return f"Clear the cause, then {ur} unlock {name}."
    if "EMERGENCY" in safety:
        return f"Release the e-stop, then {ur} bringup {name}."
    if "SAFEGUARD" in safety:
        return "A safeguard input is open (light curtain, door, ...)."
    return "Check the pendant."


# --------------------------------------------------------------------------- Cell


class Cell:
    """Several arms opened together, addressed by name: cell["arm1"]."""

    def __init__(self, arms: Sequence[Arm]):
        self._arms = {a.name: a for a in arms}

    def __getitem__(self, name: str) -> Arm:
        try:
            return self._arms[name]
        except KeyError:
            raise KeyError(f"{name!r} is not open in this cell (open: {', '.join(self._arms)})") from None

    def __iter__(self) -> Iterator[Arm]:
        return iter(self._arms.values())

    def __len__(self) -> int:
        return len(self._arms)

    @property
    def names(self) -> list[str]:
        return list(self._arms)

    def move_joints(self, targets: Mapping[str, Sequence[float]], speed: float | None = None,
                    accel: float | None = None, *, taught: bool = False) -> None:
        """Move several arms at once and wait for all. Ctrl-C stops all of them."""
        # Check every target before any arm starts moving.
        plans = [(self[name], self[name]._prepare_joints(q, speed, accel, taught)) for name, q in targets.items()]
        started: list[Arm] = []
        try:
            for arm, plan in plans:
                arm._start_joints(*plan)
                started.append(arm)
        except BaseException:
            for a in started:
                a.stop()
            raise
        wait_all(started)

    def go(self, pose_name: str, names: Sequence[str] | None = None,
           speed: float | None = None, accel: float | None = None) -> None:
        """Send the arms (default: all in the cell) to their pose of this name, together."""
        names = list(names or self._arms)
        self.move_joints({n: self[n].pose(pose_name) for n in names}, speed, accel, taught=True)

    def stop(self) -> None:
        for a in self:
            a.stop()

    def close(self) -> None:
        for a in self:
            a.close()

    def __enter__(self) -> Cell:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# --------------------------------------------------------------------------- entry points


def open_arm(name: str, *, control: bool = False, sim: bool | None = None,
             config: Config | None = None) -> Arm:
    """Open one arm from arms.yaml. sim=None follows the URCELL_SIM environment variable."""
    cfg = config or load_config()
    return Arm(cfg.arm(name), sim=sim, control=control)


def open_cell(names: Sequence[str] | None = None, *, control: bool = False,
              sim: bool | None = None, config: Config | None = None) -> Cell:
    """Open several arms. names=None: the enabled arms (every arm in simulation)."""
    cfg = config or load_config()
    sim = sim_default() if sim is None else sim
    opened: list[Arm] = []
    try:
        for a in cfg.select(list(names) if names else None, sim):
            opened.append(Arm(a, sim=sim, control=control))
    except BaseException:
        for a in opened:
            a.close()
        raise
    return Cell(opened)
