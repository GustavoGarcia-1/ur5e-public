"""./ur gui: a browser control panel for the arms in arms.yaml and their grippers.

Serves one page at http://127.0.0.1:PORT, reachable from this laptop only. Every
POST needs the random token baked into that page, and the Host header must be
127.0.0.1 / localhost, so other web pages open in the same browser can't drive
the robot.

Nothing here bypasses urcell: jogs and pose moves are ordinary move_joints /
move_linear calls, so the speed caps, the controller's safety limits and the
floor check (arm and tool) run on every one. A background thread polls each arm
(10 Hz) and gripper (5 Hz); requests only read that cache or start a command, so
STOP is never stuck behind a slow read. Moves run without blocking and the poller
watches them finish.

Teach & replay: Record puts the arm in freedrive and samples it at 50 Hz, along
with the gripper target the page last sent, into motions/<arm>/<name>.csv (the
same files as ./ur record / ./ur play). Play runs urcell.motions.play in a
thread that takes the arm lock for each controller call; STOP sets its cancel
flag before taking the lock, so nothing is sent after the stop.

Sequences (urcell.sequence, sequences/<name>.yaml) run in a thread that claims
every arm they use the same way a playback does, so STOP on any of those arms
(or STOP ALL) cancels the sequence. In --sim the grippers close on a pretend
object (gripper.SIM_OBJECT), so `expect: gripped` steps can pass.
"""

from __future__ import annotations

import collections
import http.server
import json
import math
import secrets
import threading
import time
import webbrowser
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import numpy as np

from .arm import CAN_MOVE, Arm, ArmError, Cancelled, _duration
from .config import ArmConfig, Config
from .dashboard import Dashboard, DashboardError
from .gripper import GRIP_STATES, INIT_STATES, SIM_OBJECT, STROKE_MM, GripperError, open_gripper
from .kinematics import joint_line, lowest_on_path, lowest_point
from .motions import NAME_RE, NO_GRIPPER, Motion, MotionFileError, motion_store
from .motions import plan as plan_motion, play as play_motion
from .poses import PoseError, pose_store
from .sequence import Runner, SequenceError, SeqStore, plan as plan_sequence

PAGE = Path(__file__).with_name("gui.html")
JOINT_NAMES = ["base", "shoulder", "elbow", "wrist 1", "wrist 2", "wrist 3"]
MAX_JOG_DEG = 15.0
MAX_JOG_MM = 100.0
RECORD_HZ = 50.0
MAX_RECORD_S = 600.0
ERRORS = (ArmError, DashboardError, PoseError, GripperError, SequenceError, ValueError, KeyError, OSError)


class Log:
    def __init__(self):
        self._items: collections.deque = collections.deque(maxlen=200)
        self._lock = threading.Lock()

    def __call__(self, who: str, msg: str, level: str = "info") -> None:
        t = time.strftime("%H:%M:%S")
        with self._lock:
            self._items.append({"t": t, "who": who, "level": level, "msg": msg})
        print(f"{t} {level:5} {who:6} {msg}", flush=True)

    def items(self) -> list:
        with self._lock:
            return list(self._items)[-80:]


@dataclass
class Recording:
    name: str
    t0: float = field(default_factory=time.monotonic)
    stop: threading.Event = field(default_factory=threading.Event)
    ts: list = field(default_factory=list)
    qs: list = field(default_factory=list)
    gs: list = field(default_factory=list)
    thread: threading.Thread | None = None
    ended: str | None = None          # why sampling stopped on its own


class ArmPanel:
    """One arm and its gripper: connection, cached state, and the commands the page can send."""

    def __init__(self, cfg: ArmConfig, sim: bool, log: Log, speed: Callable[[], float]):
        self.cfg, self.sim, self.log, self.speed = cfg, sim, log, speed
        self.name = cfg.name
        self.lock = threading.RLock()        # around every Arm call
        self.arm: Arm | None = None
        self.gripper = None
        self.busy: str | None = None         # a slow command running in the background
        self._busy_lock = threading.Lock()
        self.error: str | None = None        # why the arm isn't connected
        self.gerror: str | None = None
        self.snap: dict = {}
        self.gsnap: dict | None = None
        self._had_control = False
        self.g_cmd: int | None = None            # last gripper target sent from the page (recorded)
        self.recording: Recording | None = None
        self.playing: dict | None = None         # {"name", "cancel"} while a motion plays

    # ------------------------------------------------------------------ plumbing

    def _background(self, label: str, fn: Callable[[], str | None], playing: dict | None = None) -> str:
        with self._busy_lock:       # one at a time; `playing` is set in the same step, so STOP always finds it
            if self.busy:
                raise ArmError(f"{self.name}: busy ({self.busy})")
            self.busy = label
            if playing is not None:
                self.playing = playing

        def run():
            try:
                msg = fn()
                if msg:
                    self.log(self.name, msg)
            except ERRORS as e:
                self.log(self.name, str(e), "error")
            except Exception as e:      # keep the GUI alive; show what happened
                self.log(self.name, f"{type(e).__name__}: {e}", "error")
            finally:
                if playing is not None:
                    self.playing = None
                self.busy = None
        threading.Thread(target=run, daemon=True).start()
        return f"{label}..."

    def _need_arm(self) -> Arm:
        if self.arm is None:
            raise ArmError(f"{self.name}: not connected")
        return self.arm

    def _mark(self, **changes) -> None:
        """Reflect an accepted command in the cached state at once, so the page (polling
        every 250 ms) never sees the stale 'not moving' and offers a second move."""
        if self.snap.get("connected"):
            self.snap = {**self.snap, **changes}

    def _idle(self) -> None:
        if self.recording is not None:
            raise ArmError(f"{self.name}: recording '{self.recording.name}'; Stop & save first")
        if self.playing is not None:
            raise ArmError(f"{self.name}: playing '{self.playing['name']}'; STOP it first")

    def claim(self, label: str, playing: dict) -> None:
        """Mark this arm as driven by something else (a sequence) until unclaim()."""
        with self._busy_lock:
            if self.busy:
                raise ArmError(f"{self.name}: busy ({self.busy})")
            self._idle()
            self.busy, self.playing = label, playing

    def unclaim(self) -> None:
        with self._busy_lock:
            self.playing = self.busy = None

    def _interrupt(self) -> list[str]:
        """Cancel a playback and end (and save) a recording. For STOP, release, disconnect, quit."""
        msgs = []
        if self.playing is not None:
            self.playing["cancel"].set()       # before the arm lock: the player sends nothing after
            msgs.append(f"playback of '{self.playing['name']}' cancelled")
            if self.gripper is not None:
                try:
                    self.gripper.stop()
                except ERRORS as e:
                    msgs.append(f"gripper stop: {e}")
        if self.recording is not None:
            try:
                msgs.append(self._finish_recording(self.recording))
            except ERRORS as e:
                msgs.append(str(e))
        return msgs

    def _speeds(self, kind: str) -> tuple[float, float]:
        m, f = self.cfg.motion, self.speed()
        return (m.joint_speed * f, m.joint_accel * f) if kind == "joint" else (m.linear_speed * f, m.linear_accel * f)

    # ------------------------------------------------------------------ polling (poller thread)

    def poll_arm(self) -> None:
        with self.lock:       # the snapshot is written under the lock too, so it can't undo a _mark()
            arm = self.arm
            if arm is None:
                self.snap = {"connected": False}
                return
            try:
                if arm.moving and self.playing is None:     # a playback polls its own moves
                    try:
                        arm.poll()
                    except ArmError as e:
                        self.log(self.name, str(e), "error")
                st = arm.state()
                control = arm.has_control
                moving, freedrive = arm.moving, arm.in_freedrive
            except ArmError as e:
                self.snap = {"connected": False}
                self.error = f"lost connection: {e}"
                self.log(self.name, self.error, "error")
                try:
                    arm.close()
                finally:
                    self.arm = None
                return
            if self._had_control and not control:
                self.log(self.name, "control script stopped (pendant stop, protective stop or power-off). "
                                    "Take control again to move.", "warn")
            self._had_control = control
            h, part = lowest_point(st.joints, self.cfg.tool)
            self.snap = {
                "connected": True, "robot_mode": st.robot_mode, "safety_mode": st.safety_mode,
                "slider": round(st.speed_slider * 100), "control": control, "moving": moving,
                "freedrive": freedrive, "joints": [round(math.degrees(x), 2) for x in st.joints],
                "tcp": [round(x * 1000, 1) for x in st.tcp[:3]] + [round(x, 4) for x in st.tcp[3:]],
                "clearance_mm": round(h * 1000), "clearance_part": part,
            }

    def poll_gripper(self) -> None:
        g = self.gripper
        if g is None:
            self.gsnap = None
            return
        try:
            s = g.status()
        except ERRORS as e:
            if self.gerror != str(e):
                self.log(self.name, f"gripper: {e}", "error")
            self.gerror = str(e)
            return
        self.gerror = None
        s["init_text"] = INIT_STATES.get(s["init"], str(s["init"]))
        s["state_text"] = GRIP_STATES.get(s["state"], str(s["state"]))
        s["mm"] = round(s["position"] / 1000 * STROKE_MM, 1) if s["init"] == 1 else None
        self.gsnap = s

    def view(self) -> dict:
        return {
            "name": self.name, "host": self.cfg.host(self.sim), "enabled": self.cfg.enabled,
            "busy": self.busy, "error": self.error, "floor_mm": None if self.cfg.min_height is None
            else round(self.cfg.min_height * 1000), "tool": self.cfg.tool,
            "poses": pose_store(self.sim).names(self.name), "state": self.snap,
            "has_gripper": self.cfg.gripper is not None, "gripper": self.gsnap,
            "gripper_connected": self.gripper is not None, "gripper_error": self.gerror,
            "gripper_port": None if self.cfg.gripper is None else (
                self.gripper.port if self.gripper is not None else "simulated" if self.sim else self.cfg.gripper.port),
            "motions": motion_store(self.sim).names(self.name),
            "recording": None if (r := self.recording) is None else {
                "name": r.name, "seconds": round(r.ts[-1] if r.ts else 0.0, 1), "samples": len(r.ts),
                "ended": r.ended},
            "playing": None if self.playing is None else self.playing["name"],
        }

    # ------------------------------------------------------------------ commands

    def do(self, op: str, body: dict):
        fn = getattr(self, f"op_{op}", None)
        if fn is None:
            raise ValueError(f"unknown command {op!r}")
        return fn(**body)

    # connection / control

    def op_connect(self):
        def run():
            with self.lock:
                if self.arm is None:
                    self.arm = Arm(self.cfg, sim=self.sim)
            self.error = None
            return f"connected to {self.cfg.host(self.sim)} (read-only)"

        def run_logged():
            try:
                return run()
            except ArmError as e:
                self.error = str(e)
                raise
        return self._background("connecting", run_logged)

    def op_disconnect(self):
        for m in self._interrupt():
            self.log(self.name, m, "warn")
        with self.lock:
            if self.arm is not None:
                self.arm.close()
                self.arm = None
        self._had_control = False
        return "disconnected"

    def op_control(self):
        arm = self._need_arm()

        def run():
            with self.lock:
                arm.take_control()
            self._had_control = True
            return "control script running: moves enabled"
        return self._background("taking control", run)

    def op_release(self):
        for m in self._interrupt():
            self.log(self.name, m, "warn")
        with self.lock:
            self._need_arm().release_control()
        self._had_control = False
        return "released control (read-only)"

    def op_stop(self):
        playing = self.playing
        if playing is not None:
            playing["cancel"].set()             # first, so the player sends nothing once we hold the lock
        with self.lock:
            arm = self.arm
            if arm is not None:
                arm.freedrive_off()
                arm.stop()
                self._mark(moving=False, freedrive=False)
        return "; ".join(["stop"] + self._interrupt())

    # power (dashboard, its own connection so STOP isn't blocked behind it)

    def op_bringup(self):
        host = self.cfg.host(self.sim)

        def run():
            with Dashboard(host) as d:
                safety = d.safety_status()
                if safety not in CAN_MOVE:
                    raise DashboardError(f"safety is {safety}; clear it first")
                d.close_safety_popup()
                self.log(self.name, "powering on...")
                d.power_on()
                self.log(self.name, "releasing brakes...")
                d.brake_release()
            return "RUNNING"
        return self._background("powering on", run)

    def op_poweroff(self):
        host = self.cfg.host(self.sim)

        def run():
            with Dashboard(host) as d:
                d.power_off()
            return "powered off (brakes hold the arm)"
        return self._background("powering off", run)

    def op_unlock(self):
        with Dashboard(self.cfg.host(self.sim)) as d:
            d.close_safety_popup()
            return d.unlock_protective_stop()

    def op_freedrive(self, on: bool):
        self._idle()
        with self.lock:
            arm = self._need_arm()
            if on:
                arm.freedrive_on()
                self._mark(freedrive=True)
                return "FREEDRIVE: guide the arm by hand"
            arm.freedrive_off()
            self._mark(freedrive=False)
            return "freedrive ended"

    # motion

    def op_jog_joint(self, joint: int, deg: float):
        if not (isinstance(joint, int) and 0 <= joint < 6) or not 0 < abs(float(deg)) <= MAX_JOG_DEG:
            raise ValueError(f"jog: joint 0..5 and a step up to {MAX_JOG_DEG:g} deg")
        self._idle()
        v, a = self._speeds("joint")
        with self.lock:
            arm = self._need_arm()
            q = arm.joints()
            q[joint] += math.radians(float(deg))
            arm.move_joints(q, v, a, wait=False)
            self._mark(moving=True)
        return None

    def op_jog_cart(self, axis: str, mm: float):
        if axis not in ("x", "y", "z") or not 0 < abs(float(mm)) <= MAX_JOG_MM:
            raise ValueError(f"jog: axis x, y or z and a step up to {MAX_JOG_MM:g} mm")
        self._idle()
        v, a = self._speeds("linear")
        with self.lock:
            arm = self._need_arm()
            pose = arm.tcp_pose()
            pose["xyz".index(axis)] += float(mm) / 1000.0
            arm.move_linear(pose, v, a, wait=False)
            self._mark(moving=True)
        return None

    def op_go(self, pose: str, preview: bool = False):
        target = pose_store(self.sim).get(self.name, pose)
        self._idle()
        v, a = self._speeds("joint")
        with self.lock:
            arm = self._need_arm()
            now = arm.joints()
            if not preview:
                arm.move_joints(target, v, a, wait=False, taught=True)
                self._mark(moving=True)
                return f"-> {pose}"
        delta = target - now
        j = int(np.argmax(np.abs(delta)))
        h, part, _ = lowest_on_path(joint_line(now, target), self.cfg.tool)
        return {"pose": pose, "largest_deg": round(math.degrees(abs(delta[j])), 1), "joint": JOINT_NAMES[j],
                "seconds": round(_duration(abs(float(delta[j])), v, a), 1),
                "delta_deg": [round(math.degrees(x), 1) for x in delta],
                "lowest_mm": round(h * 1000), "lowest_part": part}

    def op_save_pose(self, name: str, overwrite: bool = False):
        store = pose_store(self.sim)
        if name in store.names(self.name) and not overwrite:
            raise PoseError(f"{self.name} already has a pose {name!r}")
        with self.lock:
            q = self._need_arm().joints()
        deg = store.save(self.name, name, q)
        return f"saved pose {name} = {deg} deg -> {store.path.name}"

    # teach & replay

    def op_record(self, name: str, overwrite: bool = False):
        name = str(name).strip()
        if not NAME_RE.match(name):
            raise ValueError("motion name: letters, digits, _ and - only")
        if motion_store(self.sim).exists(self.name, name) and not overwrite:
            raise MotionFileError(f"{self.name} already has a motion {name!r}")
        self._idle()
        if self.busy:
            raise ArmError(f"{self.name}: busy ({self.busy})")
        g = self.gripper
        if g is not None and self.g_cmd is None:
            try:                                # start from where the fingers are now
                if g.init_state() == 1:
                    self.g_cmd = g.position()
            except ERRORS:
                pass                            # recorded as "no gripper" until a gripper button is used
        with self.lock:
            arm = self._need_arm()
            self._idle()                        # again, under the lock: a double click starts one recording
            if not arm.in_freedrive:
                arm.freedrive_on()
            self._mark(freedrive=True)
            rec = self.recording = Recording(name)
        rec.thread = threading.Thread(target=self._record_loop, args=(rec,), daemon=True)
        rec.thread.start()
        return (f"RECORDING '{name}' (freedrive): guide the arm by hand; gripper buttons are recorded too. "
                "Stop & save when done.")

    def _record_loop(self, rec: Recording) -> None:
        period, k = 1.0 / RECORD_HZ, 0
        try:
            while not rec.stop.is_set():
                now = time.monotonic() - rec.t0
                if now > MAX_RECORD_S:
                    rec.ended = f"stopped sampling at the {MAX_RECORD_S / 60:.0f} min limit"
                    self.log(self.name, f"recording '{rec.name}': {rec.ended}; press Stop & save", "warn")
                    return
                with self.lock:
                    if self.arm is None:
                        raise ArmError("arm disconnected")
                    q = self.arm.joints()
                rec.ts.append(now)
                rec.qs.append(q)
                rec.gs.append(NO_GRIPPER if self.g_cmd is None else self.g_cmd)
                k += 1
                rec.stop.wait(max(0.0, rec.t0 + k * period - time.monotonic()))
        except ERRORS as e:
            rec.ended = f"stopped sampling: {e}"
            self.log(self.name, f"recording '{rec.name}': {rec.ended}", "error")

    def _finish_recording(self, rec: Recording) -> str:
        rec.stop.set()
        if rec.thread is not None:
            rec.thread.join(timeout=1.0)
        self.recording = None
        with self.lock:
            if self.arm is not None:
                self.arm.freedrive_off()
                self._mark(freedrive=False)
        if len(rec.ts) < 2 or rec.ts[-1] < 0.5:
            raise MotionFileError(f"recording '{rec.name}' was under 0.5 s; nothing saved")
        m = Motion(self.name, rec.name, np.array(rec.ts) - rec.ts[0], np.array(rec.qs), np.array(rec.gs, dtype=float))
        path = motion_store(self.sim).save(m, RECORD_HZ)
        g = np.array(rec.gs)
        moves = int(np.count_nonzero((np.diff(g) != 0) & (g[1:] != NO_GRIPPER)))
        return (f"saved motion '{rec.name}': {m.duration:.1f} s, {len(rec.ts)} samples, "
                f"{moves} gripper command(s) -> {path.parent.parent.name}/{path.parent.name}/{path.name}; arm locked")

    def op_record_stop(self):
        if self.recording is None:
            raise ArmError(f"{self.name}: not recording")
        return self._finish_recording(self.recording)

    def op_play(self, name: str, speed: float = 1.0, preview: bool = False):
        name, speed = str(name), float(speed)
        m = motion_store(self.sim).load(self.name, name)
        self._idle()
        if self.busy:
            raise ArmError(f"{self.name}: busy ({self.busy})")
        with self.lock:
            arm = self._need_arm()
            p = plan_motion(arm, m, speed)          # every check, before anything moves
            now = arm.joints()
        g = None
        if p.gripper is not None:
            g = self._need_gripper()
            if g.init_state() != 1:
                raise GripperError(f"motion '{name}' uses the gripper: Init it first")
        v, a = self._speeds("joint")
        if preview:
            d = p.targets[0] - now
            j = int(np.argmax(np.abs(d)))
            g0 = None if p.gripper is None or p.gripper[0] == NO_GRIPPER else int(p.gripper[0])
            return {"name": name, "speed": speed, "seconds": round(p.duration, 1), "recorded_s": round(m.duration, 1),
                    "peak": round(p.peak_speed, 2), "peak_joint": p.peak_joint, "cap": self.cfg.motion.max_joint_speed,
                    "lowest_mm": round(p.lowest_mm), "lowest_part": p.lowest_point,
                    "start_deg": round(math.degrees(abs(d[j])), 1), "start_joint": JOINT_NAMES[j],
                    "start_s": round(_duration(abs(float(d[j])), v, a), 1),
                    "uses_gripper": p.gripper is not None, "gripper_start": g0, "gripper_moves": p.gripper_moves}
        cancel = threading.Event()

        def run():
            try:
                play_motion(arm, m, speed, p, gripper=g, cancel=cancel, lock=self.lock, start_speed=(v, a))
                return f"played '{name}' ({p.duration:.1f} s)"
            except Cancelled:
                return f"playback of '{name}' stopped"
        msg = self._background(f"playing {name}", run, playing={"name": name, "cancel": cancel})
        with self.lock:
            self._mark(moving=True)
        return msg

    # gripper

    def _need_gripper(self):
        if self.gripper is None:
            raise GripperError(f"{self.name}: gripper not connected")
        return self.gripper

    def op_g_connect(self):
        if self.cfg.gripper is None:
            raise GripperError(f"{self.name} has no gripper in arms.yaml")
        if self.gripper is None:
            try:
                self.gripper = open_gripper(self.cfg, self.sim, SIM_OBJECT)  # opens the serial port; sends nothing
            except ERRORS as e:
                self.gerror = str(e)
                raise
        self.gerror = None
        return f"gripper connected ({'simulated' if self.sim else self.cfg.gripper.port})"

    def _gripper_free(self):
        if self.playing is not None:
            raise GripperError(f"{self.name}: playback is driving the gripper; STOP it first")
        return self._need_gripper()

    def op_g_init(self):
        self._gripper_free().init(wait=False)
        self.g_cmd = None                        # it ends open; read it again when recording starts
        return "gripper: init (fingers open and close to calibrate)"

    def op_g_move(self, pos: int):
        pos = min(max(int(pos), 0), 1000)
        self._gripper_free().move(pos, wait=False)
        self.g_cmd = pos                         # a recording picks this up at its next sample
        return None

    def op_g_open(self):
        return self.op_g_move(1000)

    def op_g_close(self):
        return self.op_g_move(0)

    def op_g_stop(self):
        self._need_gripper().stop()
        return "gripper: stop"

    def op_g_limits(self, force: float, speed: float):
        g = self._gripper_free()
        f, s = g.set_force(force), g.set_speed(speed)
        return f"gripper: force {f} %, speed {s} % (capped at 30)"

    # shutdown

    def shutdown(self) -> None:
        for m in self._interrupt():
            self.log(self.name, m, "warn")
        with self.lock:
            if self.arm is not None:
                try:
                    self.arm.close()       # stops any move and removes the control script
                finally:
                    self.arm = None
        if self.gripper is not None:
            try:
                self.gripper.close_port()
            except ERRORS:
                pass


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, cfg: Config, sim: bool, port: int):
        super().__init__(("127.0.0.1", port), Handler)
        self.sim = sim
        self.token = secrets.token_urlsafe(24)
        self.port = self.server_address[1]          # the real one when port=0
        self.hosts = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        self.log = Log()
        self.speed = 0.3
        self.panels = {c.name: ArmPanel(c, sim, self.log, lambda: self.speed) for c in cfg.select(None, sim)}
        self._stop = threading.Event()
        self.seq_store = SeqStore()
        self.seq: dict | None = None          # the running (or last) sequence

    def state(self) -> dict:
        return {"sim": self.sim, "speed": self.speed, "arms": [p.view() for p in self.panels.values()],
                "log": self.log.items(), "sequences": self.seq_store.names(), "seq": self._seq_view()}

    # ------------------------------------------------------------------ sequences

    def _seq_view(self) -> dict | None:
        s = self.seq
        if s is None:
            return None
        r = s["runner"]
        return {"name": s["name"], "steps": s["steps"], "current": r.current, "status": s["status"],
                "prompt": s["prompt"], "error": s["error"], "step_mode": r.step_mode, "holding": sorted(r.holding)}

    def _seq_arms(self, seq) -> dict[str, ArmPanel]:
        missing = [n for n in seq.arms if n not in self.panels]
        if missing:
            raise SequenceError(f"sequence '{seq.name}' uses {', '.join(missing)}, which isn't in this panel "
                                "(enabled: false in arms.yaml?)")
        panels = {n: self.panels[n] for n in seq.arms}
        for p in panels.values():
            p._need_arm()
        return panels

    def seq_check(self, name: str) -> dict:
        seq = self.seq_store.load(str(name))
        panels = self._seq_arms(seq)
        arms = {n: p.arm for n, p in panels.items()}
        ctl = all(a.has_control for a in arms.values())
        plan_sequence(seq, arms, pose_store(self.sim), self.speed, locks={n: p.lock for n, p in panels.items()},
                      controller=ctl)
        notes = [] if ctl else ["controller safety limits not checked yet (needs control; Run checks them)"]
        for n in seq.gripper_arms:
            g = panels[n].gsnap
            if not panels[n].gripper or not g or g.get("init") != 1:
                notes.append(f"{n}'s gripper must be connected and initialized")
        return {"name": seq.name, "arms": seq.arms, "seconds": round(seq.seconds, 1), "speed": self.speed,
                "steps": [s.describe() for s in seq.steps], "notes": notes}

    def seq_run(self, name: str, step: bool = False) -> str:
        if self.seq is not None and self.seq["status"] in ("running", "waiting"):
            raise SequenceError(f"sequence '{self.seq['name']}' is still running")
        seq = self.seq_store.load(str(name))
        panels = self._seq_arms(seq)
        locks = {n: p.lock for n, p in panels.items()}
        grippers = {}
        for n in seq.gripper_arms:
            g = panels[n]._need_gripper()
            if g.init_state() != 1:
                raise GripperError(f"{n}'s gripper isn't initialized: Init it first")
            grippers[n] = g
        cancel = threading.Event()
        claimed: list[ArmPanel] = []
        try:
            for p in panels.values():
                p.claim(f"sequence {seq.name}", {"name": f"sequence {seq.name}", "cancel": cancel})
                claimed.append(p)
            arms = {n: p._need_arm() for n, p in panels.items()}
            plan_sequence(seq, arms, pose_store(self.sim), self.speed, locks=locks)   # needs control
        except BaseException:
            for p in claimed:
                p.unclaim()
            raise
        info = {"name": seq.name, "steps": [s.describe() for s in seq.steps], "status": "running",
                "prompt": None, "error": None, "go": threading.Event(), "cancel": cancel}

        def ask(st, prompt: str) -> None:
            info["prompt"], info["status"] = f"step {st.index}: {prompt}", "waiting"
            deadline = time.monotonic() + 3600
            while not info["go"].wait(0.1):
                if cancel.is_set():
                    raise Cancelled("stopped")
                if time.monotonic() > deadline:
                    raise SequenceError("waited an hour for Next; stopping")
            info["go"].clear()
            info["prompt"], info["status"] = None, "running"

        info["runner"] = runner = Runner(seq, arms, grippers, locks=locks, cancel=cancel, ask=ask,
                                         log=lambda m: self.log("seq", m), step_mode=bool(step))

        def run() -> None:
            try:
                runner.run()
                info["status"] = "done"
                self.log("seq", f"sequence '{seq.name}' done")
            except Cancelled:
                info["status"] = "stopped"
                self.log("seq", f"sequence '{seq.name}' stopped at step {runner.current}", "warn")
            except Exception as e:      # shown on the page; every arm was already stopped
                info["status"], info["error"] = "error", f"step {runner.current}: {e}"
                self.log("seq", info["error"], "error")
            finally:
                info["prompt"] = None
                for p in panels.values():
                    p.unclaim()
        self.seq = info
        msg = f"sequence '{seq.name}' started" + (": step by step, press Next" if step else "")
        self.log("seq", msg)
        threading.Thread(target=run, daemon=True).start()
        return msg

    def seq_next(self, auto: bool = False) -> str:
        s = self.seq
        if s is None or s["status"] not in ("running", "waiting"):
            raise SequenceError("no sequence is running")
        if auto:
            s["runner"].step_mode = False
        if s["status"] == "waiting":
            s["go"].set()
        return "running the rest" if auto else "next"

    def stop_all(self) -> str:
        for p in self.panels.values():
            for what, fn in (("arm", p.op_stop), ("gripper", p.op_g_stop)):
                if what == "gripper" and p.gripper is None:
                    continue
                try:
                    fn()
                except ERRORS as e:
                    self.log(p.name, f"stop {what}: {e}", "error")
        return "STOP ALL"

    def poller(self) -> None:
        k = 0
        while not self._stop.is_set():
            for p in self.panels.values():
                try:
                    p.poll_arm()
                    if k % 2 == 0:
                        p.poll_gripper()
                except Exception as e:      # never let the poller die
                    self.log(p.name, f"poll: {type(e).__name__}: {e}", "error")
            k += 1
            self._stop.wait(0.1)

    def shutdown_all(self) -> None:
        self._stop.set()
        for p in self.panels.values():
            p.shutdown()


class Handler(http.server.BaseHTTPRequestHandler):
    server: Server

    def log_message(self, *args) -> None:
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj).encode())

    def _host_ok(self) -> bool:
        return self.headers.get("Host", "") in self.server.hosts

    def do_GET(self) -> None:
        if not self._host_ok():
            return self._json(403, {"ok": False, "error": "bad host"})
        path = urlparse(self.path).path
        if path == "/":
            initial = json.dumps(self.server.state()).replace("</", "<\\/")    # safe inside <script>
            page = PAGE.read_text().replace("__TOKEN__", self.server.token).replace("__STATE__", initial)
            return self._send(200, page.encode(), "text/html; charset=utf-8")
        if path == "/api/state":
            return self._json(200, self.server.state())
        return self._json(404, {"ok": False, "error": "not found"})

    def do_POST(self) -> None:
        if not self._host_ok() or not secrets.compare_digest(self.headers.get("X-Token", ""), self.server.token):
            return self._json(403, {"ok": False, "error": "forbidden"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n) or b"{}") if n else {}
            if not isinstance(body, dict):
                raise ValueError("expected a JSON object")
        except ValueError as e:
            return self._json(400, {"ok": False, "error": f"bad request: {e}"})
        parts = urlparse(self.path).path.strip("/").split("/")
        log = self.server.log
        try:
            if parts == ["api", "stop_all"]:
                result = self.server.stop_all()
                log("all", result, "warn")
            elif parts == ["api", "seq", "check"]:
                result = self.server.seq_check(body["name"])
            elif parts == ["api", "seq", "run"]:
                result = self.server.seq_run(body["name"], bool(body.get("step", False)))
            elif parts == ["api", "seq", "next"]:
                result = self.server.seq_next(bool(body.get("auto", False)))
            elif parts == ["api", "speed"]:
                f = float(body["fraction"])
                if not 0.05 <= f <= 1.0:
                    raise ValueError("speed: 5..100 %")
                self.server.speed = f
                result = f"speed {f * 100:.0f} % of arms.yaml defaults"
            elif len(parts) == 4 and parts[:2] == ["api", "arm"] and parts[2] in self.server.panels:
                panel = self.server.panels[parts[2]]
                result = panel.do(parts[3], body)
                if isinstance(result, str):
                    log(panel.name, result, "warn" if parts[3] in ("stop", "g_stop") else "info")
            else:
                return self._json(404, {"ok": False, "error": "not found"})
        except TypeError as e:          # wrong/missing fields for that command
            return self._json(400, {"ok": False, "error": f"bad request: {e}"})
        except ERRORS as e:
            log(parts[2] if len(parts) > 2 else "", str(e), "error")
            return self._json(200, {"ok": False, "error": str(e)})
        return self._json(200, {"ok": True, "result": result})


def serve(cfg: Config, sim: bool, port: int = 8765, browser: bool = True) -> int:
    srv = Server(cfg, sim, port)
    url = f"http://127.0.0.1:{srv.port}/"
    threading.Thread(target=srv.poller, daemon=True).start()
    for p in srv.panels.values():                   # read-only connections; nothing moves
        try:
            p.op_connect()
            if p.cfg.gripper is not None:
                p.op_g_connect()
        except ERRORS as e:
            srv.log(p.name, str(e), "error")
    print(f"{'SIMULATION' if sim else 'REAL ROBOT'} control panel: {url}   (Ctrl-C here to quit; "
          "quitting stops the arms and releases control)", flush=True)
    if browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        srv.shutdown_all()
        srv.server_close()
    return 0
