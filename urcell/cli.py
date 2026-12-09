"""./ur: command line for the arms in arms.yaml. Run ./ur -h for the list of commands."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import math
import os
import select
import sys
import time

import numpy as np

from . import check, net, sim as simmod
from .arm import Arm, ArmError, Cancelled, _duration, open_arm, open_cell, sim_default
from .config import Config, ConfigError, load_config
from .dashboard import Dashboard, DashboardError
from .gripper import SIM_OBJECT, GripperError, open_gripper
from .motions import NO_GRIPPER, Motion, MotionFileError, motion_store, plan as plan_motion, play as play_motion
from .poses import PoseError, pose_store
from .sequence import Runner, SequenceError, SeqStore, plan as plan_sequence

JOINT_NAMES = ["base", "shoulder", "elbow", "wrist1", "wrist2", "wrist3"]


# --------------------------------------------------------------------------- helpers


def _confirm(prompt: str, yes: bool) -> bool:
    if yes:
        return True
    if not sys.stdin.isatty():
        raise ArmError("refusing without confirmation (not a terminal); pass -y if you mean it")
    return input(f"{prompt} [y/N] ").strip().lower() in ("y", "yes")


def _deg(q) -> str:
    return " ".join(f"{math.degrees(x):9.2f}" for x in q)


def _fmt_state(arm: Arm) -> str:
    s = arm.state()
    x, y, z = (s.tcp[:3] * 1000)
    return (f"{s.name:8} {s.host:15} {s.robot_mode:10} {s.safety_mode:16} slider {s.speed_slider * 100:3.0f}%\n"
            f"  joints deg {_deg(s.joints)}\n"
            f"  tcp     mm {x:9.1f} {y:9.1f} {z:9.1f}   rotvec rad {s.tcp[3]:7.4f} {s.tcp[4]:7.4f} {s.tcp[5]:7.4f}")


def _sim_prefix(sim: bool) -> str:
    return "./ur --sim" if sim else "./ur"


# --------------------------------------------------------------------------- commands


def cmd_list(cfg: Config, a, sim: bool) -> int:
    store, motions = pose_store(sim), motion_store(sim)
    print(f"{cfg.path}  ({'simulation' if sim else 'real arms'}; poses from {store.path.name}, "
          f"motions from {motions.root.name}/)")
    for arm in cfg.arms.values():
        poses = ", ".join(store.names(arm.name)) or "-"
        moves = ", ".join(motions.names(arm.name)) or "-"
        print(f"  {arm.name:8} {'enabled ' if arm.enabled else 'disabled'}  {arm.ip:15} "
              f"sim {arm.sim_ip:15} poses: {poses}   motions: {moves}")
    return 0


def cmd_check(cfg: Config, a, sim: bool) -> int:
    return 0 if check.run_check(cfg, cfg.select(a.arms, sim), sim) else 1


def cmd_scan(cfg: Config, a, sim: bool) -> int:
    try:
        return check.scan(cfg, a.subnet, sim)
    except ValueError as e:
        raise ArmError(str(e)) from None


def cmd_status(cfg: Config, a, sim: bool) -> int:
    arms, failed = [], 0
    for c in cfg.select(a.arms, sim):
        try:
            arms.append(Arm(c, sim=sim))
        except ArmError as e:
            failed += 1
            print(f"{c.name:8} {c.host(sim):15} unreachable: {e}")
    try:
        if not a.watch:
            for arm in arms:
                print(_fmt_state(arm))
            return 1 if failed else 0
        period = 1.0 / a.hz
        while True:
            text = "\n".join(_fmt_state(arm) for arm in arms)
            sys.stdout.write("\033[H\033[J" + text + "\n\n(Ctrl-C to quit)\n")
            sys.stdout.flush()
            time.sleep(period)
    except KeyboardInterrupt:
        return 0
    finally:
        for arm in arms:
            arm.close()


def _for_each_dashboard(cfg: Config, a, sim: bool, action) -> int:
    failed = 0
    for c in cfg.select(a.arms, sim):
        try:
            with Dashboard(c.host(sim)) as d:
                action(c, d)
        except DashboardError as e:
            failed += 1
            print(f"{c.name}: {e}")
    return 1 if failed else 0


def cmd_bringup(cfg: Config, a, sim: bool) -> int:
    names = [c.name for c in cfg.select(a.arms, sim)]
    if not _confirm(f"Power on and release brakes on {', '.join(names)}? "
                    "The joints click and can shift slightly.", a.yes):
        return 1

    def go(c, d: Dashboard) -> None:
        safety = d.safety_status()
        if safety not in ("NORMAL", "REDUCED"):
            raise DashboardError(f"safety is {safety}; clear it first "
                                 f"({'./ur unlock ' + c.name if safety == 'PROTECTIVE_STOP' else 'release the e-stop'})")
        d.close_safety_popup()
        print(f"{c.name}: powering on...", flush=True)
        d.power_on()
        print(f"{c.name}: releasing brakes...", flush=True)
        d.brake_release()
        print(f"{c.name}: RUNNING")

    return _for_each_dashboard(cfg, a, sim, go)


def cmd_poweroff(cfg: Config, a, sim: bool) -> int:
    def go(c, d: Dashboard) -> None:
        d.power_off()
        print(f"{c.name}: powering off (brakes hold the arm)")
    return _for_each_dashboard(cfg, a, sim, go)


def cmd_unlock(cfg: Config, a, sim: bool) -> int:
    def go(c, d: Dashboard) -> None:
        d.close_safety_popup()
        print(f"{c.name}: {d.unlock_protective_stop()}")
    return _for_each_dashboard(cfg, a, sim, go)


def cmd_stop(cfg: Config, a, sim: bool) -> int:
    def go(c, d: Dashboard) -> None:
        print(f"{c.name}: {d.stop()}")
    return _for_each_dashboard(cfg, a, sim, go)


def cmd_freedrive(cfg: Config, a, sim: bool) -> int:
    store = pose_store(sim)
    if a.save and a.save in store.names(a.arm) and not a.force:
        raise PoseError(f"{a.arm} already has a pose {a.save!r}; add --force to overwrite it")
    if sim:
        print(f"note: URSim can't be pushed by hand. Jog it in the web pendant "
              f"(http://localhost:{cfg.web_port(a.arm)}/vnc.html), then ./ur --sim pose save {a.arm} NAME")
    with open_arm(a.arm, control=True, sim=sim, config=cfg) as arm:
        with arm.freedrive():
            print(f"{a.arm}: FREEDRIVE. Guide the arm by hand; press Enter to lock it.")
            try:
                while True:
                    sys.stdout.write(f"\r  joints deg {_deg(arm.joints())}")
                    sys.stdout.flush()
                    ready, _, _ = select.select([sys.stdin], [], [], 0.1)
                    if ready:
                        sys.stdin.readline()   # Enter, or end of piped input
                        break
            except KeyboardInterrupt:
                pass
            if not sys.stdin.isatty():
                print()   # a terminal echoes the Enter; a pipe doesn't
        print(f"{a.arm}: locked.")
        if a.save:
            deg = store.save(a.arm, a.save, arm.joints())
            print(f"saved {a.arm}.{a.save} = {deg} deg -> {store.path.name}")
    return 0


def _line_typed(timeout: float) -> str | None:
    """A line typed within timeout (stripped, "" for a bare Enter), or None."""
    ready, _, _ = select.select([sys.stdin], [], [], max(0.0, timeout))
    return sys.stdin.readline().strip().lower() if ready else None


def _gripper_for(arm: Arm, sim: bool, why: str, sim_object: int | None = None):
    """The arm's gripper, opened and initialized, or None (with the reason printed)."""
    if arm.cfg.gripper is None:
        return None
    try:
        g = open_gripper(arm.cfg, sim, sim_object)
        if sim:
            g.init(wait=True)                 # the simulated one has no fingers to catch
        elif g.init_state() != 1:
            g.close_port()
            print(f"note: the gripper isn't initialized (python gripper.py init); {why}")
            return None
        return g
    except (GripperError, OSError) as e:
        print(f"note: gripper unavailable ({e}; is ./ur gui using it?); {why}")
        return None


def _gripper_command(g, line: str, current: int) -> int:
    """Handle a typed o / c / 0..1000 while teaching. Returns the new gripper target."""
    if g is None:
        print("\n  (no gripper)")
        return current
    pos = {"o": 1000, "open": 1000, "c": 0, "close": 0}.get(line)
    if pos is None:
        try:
            pos = min(max(int(line), 0), 1000)
        except ValueError:
            print("\n  type o, c or 0..1000 (then Enter) for the gripper; a bare Enter to go on")
            return current
    g.move(pos, wait=False)
    return pos


def cmd_record(cfg: Config, a, sim: bool) -> int:
    store = motion_store(sim)
    cfg.arm(a.arm)
    if store.exists(a.arm, a.name) and not a.force:
        raise MotionFileError(f"{a.arm} already has a motion {a.name!r}; add --force to overwrite it")
    if not 5 <= a.hz <= 125:
        raise ArmError("--hz: use 5..125")
    if sim:
        print("note: URSim can't be pushed by hand, so a simulated recording stays still.")
    with open_arm(a.arm, control=True, sim=sim, config=cfg) as arm, contextlib.ExitStack() as stack:
        g = None if a.no_gripper else _gripper_for(arm, sim, "recording the arm only")
        if g is not None:
            stack.callback(g.close_port)
        g_cmd = NO_GRIPPER if g is None else g.position()
        with arm.freedrive():
            print(f"{a.arm}: FREEDRIVE. Move the arm to where the motion starts, then press Enter to start recording.")
            if g is not None:
                print("  Gripper: type o (open), c (close) or 0..1000, then Enter, any time (recorded once recording).")
            while (line := _line_typed(0.1)) != "":
                if line is not None:
                    g_cmd = _gripper_command(g, line, g_cmd)
                sys.stdout.write(f"\r  joints deg {_deg(arm.joints())}")
                sys.stdout.flush()
            print(f"\n{a.arm}: RECORDING. Move it through the motion; press Enter to stop.")
            ts, qs, gs = [], [], []
            t0 = time.monotonic()
            period = 1.0 / a.hz
            while True:
                now = time.monotonic() - t0
                ts.append(now)
                qs.append(arm.joints())
                gs.append(g_cmd)
                if len(ts) % max(1, int(a.hz / 5)) == 0:
                    sys.stdout.write(f"\r  {now:6.1f} s  joints deg {_deg(qs[-1])}")
                    sys.stdout.flush()
                line = _line_typed(t0 + len(ts) * period - time.monotonic())
                if line == "":
                    break
                if line is not None:
                    g_cmd = _gripper_command(g, line, g_cmd)
        print(f"\n{a.arm}: locked.")
    m = Motion(arm=a.arm, name=a.name, t=np.array(ts), q=np.array(qs), g=np.array(gs, dtype=float))
    if m.duration < 0.5:
        raise MotionFileError(f"recording is only {m.duration:.1f} s; nothing saved")
    path = store.save(m, a.hz)
    print(f"saved {len(ts)} samples, {m.duration:.1f} s -> {path.relative_to(path.parents[2])}\n"
          f"Play it: {_sim_prefix(sim)} play {a.arm} {a.name}")
    return 0


def cmd_play(cfg: Config, a, sim: bool) -> int:
    m = motion_store(sim).load(a.arm, a.name)
    if a.loop < 1:
        raise ArmError("--loop must be 1 or more")
    with open_arm(a.arm, control=True, sim=sim, config=cfg) as arm, contextlib.ExitStack() as stack:
        p = plan_motion(arm, m, a.speed)
        g = None
        if p.gripper is not None:
            if a.no_gripper:
                p = dataclasses.replace(p, gripper=None)
            else:
                g = _gripper_for(arm, sim, "not playing")
                if g is None:
                    raise GripperError(f"motion '{a.name}' uses the gripper; fix that, or play the arm "
                                       "alone with --no-gripper")
                stack.callback(g.close_port)
        to_start = p.targets[0] - arm.joints()
        j = int(np.argmax(np.abs(to_start)))
        floor = arm.cfg.min_height
        print(f"{a.arm} plays '{a.name}': {p.duration:.1f} s at --speed {a.speed:g} "
              f"(recorded {m.duration:.1f} s){f', {a.loop} times' if a.loop > 1 else ''}\n"
              f"  fastest joint: {p.peak_joint} at {p.peak_speed:.2f} rad/s "
              f"(cap {arm.cfg.motion.max_joint_speed})\n"
              f"  lowest point:  near the {p.lowest_point}, {p.lowest_mm:.0f} mm above the table"
              f"{f' (floor {floor * 1000:.0f} mm)' if floor is not None else ''}\n"
              f"  first moves to the start pose: largest change "
              f"{math.degrees(abs(to_start[j])):.1f} deg ({JOINT_NAMES[j]})")
        if p.gripper is not None:
            g0 = p.gripper[0]
            print(f"  gripper: {f'goes to {g0:.0f} first, then ' if g0 != NO_GRIPPER else ''}"
                  f"{p.gripper_moves} command(s) during the motion")
        if not _confirm("Play it? Keep a hand on the e-stop." + (" Fingers clear?" if g else ""), a.yes):
            return 1
        for i in range(a.loop):
            if a.loop > 1:
                print(f"  {i + 1}/{a.loop}", flush=True)
            play_motion(arm, m, a.speed, p, gripper=g)
        print("done.")
    return 0


def _print_sequence(seq, scale: float) -> None:
    print(f"sequence '{seq.name}': {len(seq.steps)} steps on {', '.join(seq.arms)}, "
          f"~{seq.seconds:.0f} s of motion at --scale {scale:g}" + (f" x speed {seq.speed:g}" if seq.speed != 1 else ""))
    for s in seq.steps:
        print(f"  {s.index:3d}  {s.describe()}")


def cmd_seq_list(cfg: Config, a, sim: bool) -> int:
    store = SeqStore()
    for name in store.names():
        try:
            seq = store.load(name)
            print(f"{name:20s} {len(seq.steps):3d} steps   arms: {', '.join(seq.arms)}")
        except SequenceError as e:
            print(f"{name:20s} INVALID: {e}")
    if not store.names():
        print(f"no sequences in {store.root.name}/ yet (see README: Task sequences)")
    return 0


def cmd_seq_check(cfg: Config, a, sim: bool) -> int:
    seq = SeqStore().load(a.name)
    with open_cell(seq.arms, control=False, sim=sim, config=cfg) as cell:
        plan_sequence(seq, {arm.name: arm for arm in cell}, pose_store(sim), a.scale, controller=False)
    _print_sequence(seq, a.scale)
    print("ok: poses exist, every path stays above the floor, straight lines are reachable.\n"
          "(The controllers' safety limits are checked by `seq run`. Arms hitting each other is NOT checked.)")
    return 0


def _ask_operator(step, prompt: str) -> None:
    if not sys.stdin.isatty():
        raise ArmError(f"step {step.index} waits for the operator, but this isn't a terminal")
    if input(f"  [{step.index}] {prompt}\n      Enter = go, q = stop: ").strip().lower() in ("q", "quit", "stop"):
        raise Cancelled("stopped by the operator")


def cmd_seq_run(cfg: Config, a, sim: bool) -> int:
    seq = SeqStore().load(a.name)
    with open_cell(seq.arms, control=True, sim=sim, config=cfg) as cell, contextlib.ExitStack() as stack:
        arms = {arm.name: arm for arm in cell}
        grippers = {}
        for n in seq.gripper_arms:
            g = _gripper_for(arms[n], sim, "can't run this sequence", SIM_OBJECT if sim else None)
            if g is None:
                raise GripperError(f"sequence '{seq.name}' uses {n}'s gripper")
            stack.callback(g.close_port)
            grippers[n] = g
        plan_sequence(seq, arms, pose_store(sim), a.scale)
        _print_sequence(seq, a.scale)
        if sim and grippers:
            print(f"  (simulated grippers close on a pretend object at {SIM_OBJECT})")
        print("NOT checked: the arms hitting each other." + ("" if a.step else " Consider --step for a new sequence."))
        if not _confirm("Run it? Keep a hand on the e-stop" + (", fingers clear" if grippers else "") + ".", a.yes):
            return 1
        try:
            Runner(seq, arms, grippers, ask=_ask_operator, log=lambda m: print(f"  {m}", flush=True),
                   step_mode=a.step).run()
        except Cancelled as e:
            print(f"stopped: {e}")
            return 1
        print("done.")
    return 0


def cmd_gui(cfg: Config, a, sim: bool) -> int:
    from .gui import serve
    return serve(cfg, sim, port=a.port, browser=not a.no_browser)


def cmd_pose_list(cfg: Config, a, sim: bool) -> int:
    store = pose_store(sim)
    data = store.load()
    names = a.arms or list(cfg.arms)
    print(f"{store.path.name} (deg: {' '.join(f'{n:>9}' for n in JOINT_NAMES)})")
    for arm in names:
        cfg.arm(arm)
        poses = data.get(arm) or {}
        print(f"{arm}:{'' if poses else ' (none)'}")
        for name, deg in poses.items():
            print(f"  {name:16} " + " ".join(f"{x:9.2f}" for x in deg))
    return 0


def cmd_pose_save(cfg: Config, a, sim: bool) -> int:
    store = pose_store(sim)
    if a.name in store.names(a.arm) and not a.force:
        raise PoseError(f"{a.arm} already has a pose {a.name!r}; add --force to overwrite it")
    with open_arm(a.arm, sim=sim, config=cfg) as arm:
        deg = store.save(a.arm, a.name, arm.joints())
    print(f"saved {a.arm}.{a.name} = {deg} deg -> {store.path.name}")
    return 0


def cmd_pose_set(cfg: Config, a, sim: bool) -> int:
    cfg.arm(a.arm)
    store = pose_store(sim)
    if a.name in store.names(a.arm) and not a.force:
        raise PoseError(f"{a.arm} already has a pose {a.name!r}; add --force to overwrite it")
    deg = store.save(a.arm, a.name, [math.radians(x) for x in a.degrees])
    print(f"saved {a.arm}.{a.name} = {deg} deg -> {store.path.name}")
    return 0


def cmd_pose_rm(cfg: Config, a, sim: bool) -> int:
    pose_store(sim).delete(a.arm, a.name)
    print(f"deleted {a.arm}.{a.name}")
    return 0


def cmd_go(cfg: Config, a, sim: bool) -> int:
    arms = cfg.select(a.arms, sim)
    store = pose_store(sim)
    targets = {c.name: store.get(c.name, a.pose) for c in arms}   # fail before connecting
    with open_cell([c.name for c in arms], control=True, sim=sim, config=cfg) as cell:
        for arm in cell:
            m = arm.cfg.motion
            v = a.speed if a.speed is not None else m.joint_speed
            acc = a.accel if a.accel is not None else m.joint_accel
            now = arm.joints()
            delta = targets[arm.name] - now
            j = int(np.argmax(np.abs(delta)))
            print(f"{arm.name} -> {a.pose}   (joint speed {v} rad/s, accel {acc} rad/s^2)\n"
                  f"            {' '.join(f'{n:>9}' for n in JOINT_NAMES)}\n"
                  f"  now  deg  {_deg(now)}\n"
                  f"  goal deg  {_deg(targets[arm.name])}\n"
                  f"  move deg  {_deg(delta)}\n"
                  f"  largest: {math.degrees(abs(delta[j])):.1f} deg ({JOINT_NAMES[j]}), "
                  f"about {_duration(abs(delta[j]), v, acc):.1f} s", flush=True)
            arm.check_move(targets[arm.name], a.speed, a.accel, taught=True)   # refuse before asking, not after
        if not _confirm(f"Move {', '.join(cell.names)}? Keep a hand on the e-stop.", a.yes):
            return 1
        cell.move_joints(targets, a.speed, a.accel, taught=True)
        print("arrived.")
    return 0


# --------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--sim", action="store_true", default=argparse.SUPPRESS,
                        help="talk to the URSim stand-ins (./ur sim up) instead of the real arms")
    common.add_argument("--config", default=argparse.SUPPRESS, help="arms.yaml to use")

    p = argparse.ArgumentParser(
        prog="ur", parents=[], formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Home base for the UR5e arms described in arms.yaml.",
        epilog="ARM... defaults to the enabled arms (every arm with --sim).\n"
               "Motion commands show the move and ask before running; -y skips the question.")
    p.add_argument("--sim", action="store_true", default=False,
                   help="talk to the URSim stand-ins (./ur sim up) instead of the real arms")
    p.add_argument("--config", default=None, help="arms.yaml to use")
    sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(name, func, help_, **kw):
        sp = sub.add_parser(name, parents=[common], help=help_, description=help_, **kw)
        sp.set_defaults(func=func)
        return sp

    add("list", cmd_list, "arms in arms.yaml, their IPs and saved poses")

    sp = add("check", cmd_check, "walk the connection chain step by step (read-only)")
    sp.add_argument("arms", nargs="*", metavar="ARM")

    sp = add("scan", cmd_scan, "find UR controllers on the robot subnet")
    sp.add_argument("subnet", nargs="?", help="default: the subnet of network.host_ip")

    sp = add("status", cmd_status, "joints, TCP pose, robot and safety mode (read-only)")
    sp.add_argument("arms", nargs="*", metavar="ARM")
    sp.add_argument("-w", "--watch", action="store_true", help="keep refreshing")
    sp.add_argument("--hz", type=float, default=10.0, help="refresh rate for --watch")

    sp = add("bringup", cmd_bringup, "power on and release brakes")
    sp.add_argument("arms", nargs="*", metavar="ARM")
    sp.add_argument("-y", "--yes", action="store_true")

    sp = add("poweroff", cmd_poweroff, "power off (brakes engage, the arm holds its pose)")
    sp.add_argument("arms", nargs="*", metavar="ARM")

    sp = add("unlock", cmd_unlock, "clear a protective stop (after clearing its cause)")
    sp.add_argument("arms", nargs="*", metavar="ARM")

    sp = add("stop", cmd_stop, "stop whatever program or script is running (not an e-stop)")
    sp.add_argument("arms", nargs="*", metavar="ARM")

    sp = add("freedrive", cmd_freedrive, "hand-guide one arm until Enter; optionally save the pose")
    sp.add_argument("arm", metavar="ARM")
    sp.add_argument("--save", metavar="NAME", help="save the final pose under this name")
    sp.add_argument("--force", action="store_true", help="overwrite an existing pose")

    sp = add("go", cmd_go, "move arms to a saved pose, together")
    sp.add_argument("pose", metavar="POSE")
    sp.add_argument("arms", nargs="*", metavar="ARM")
    sp.add_argument("--speed", type=float, help="rad/s (default and cap: arms.yaml)")
    sp.add_argument("--accel", type=float, help="rad/s^2")
    sp.add_argument("-y", "--yes", action="store_true")

    sp = add("home", cmd_go, "same as: go home [ARM...]")
    sp.set_defaults(pose="home")
    sp.add_argument("arms", nargs="*", metavar="ARM")
    sp.add_argument("--speed", type=float)
    sp.add_argument("--accel", type=float)
    sp.add_argument("-y", "--yes", action="store_true")

    sp = add("record", cmd_record, "teach a motion by hand (freedrive) and save it")
    sp.add_argument("arm", metavar="ARM")
    sp.add_argument("name", metavar="NAME")
    sp.add_argument("--hz", type=float, default=50.0, help="samples per second (default 50)")
    sp.add_argument("--force", action="store_true", help="overwrite an existing motion")
    sp.add_argument("--no-gripper", action="store_true", help="record the arm only")

    sp = add("play", cmd_play, "play a recorded motion back (checked first, then asks)")
    sp.add_argument("arm", metavar="ARM")
    sp.add_argument("name", metavar="NAME")
    sp.add_argument("--speed", type=float, default=1.0, help="timing scale: 0.5 = half as fast (default 1)")
    sp.add_argument("--loop", type=int, default=1, help="play it this many times")
    sp.add_argument("--no-gripper", action="store_true", help="play the arm only, ignoring recorded gripper commands")
    sp.add_argument("-y", "--yes", action="store_true")

    sp = add("seq", None, "task sequences: taught poses + gripper steps on one or more arms")
    qsub = sp.add_subparsers(dest="seq_command", required=True, metavar="ACTION")
    qp = qsub.add_parser("list", parents=[common], help="the sequences in sequences/")
    qp.set_defaults(func=cmd_seq_list)
    for name, fn, help_ in (("check", cmd_seq_check, "plan and check a sequence without moving (read-only)"),
                            ("run", cmd_seq_run, "plan, check, show it, ask, then run it")):
        qp = qsub.add_parser(name, parents=[common], help=help_)
        qp.add_argument("name", metavar="NAME")
        qp.add_argument("--scale", type=float, default=0.3,
                        help="speed: fraction of the arms.yaml speeds (default 0.3)")
        qp.set_defaults(func=fn)
        if name == "run":
            qp.add_argument("--step", action="store_true", help="ask before every step")
            qp.add_argument("-y", "--yes", action="store_true")

    sp = add("gui", cmd_gui, "control panel in the browser: arms, poses, jogging, grippers")
    sp.add_argument("--port", type=int, default=8765, help="local port (default 8765)")
    sp.add_argument("--no-browser", action="store_true", help="don't open a browser tab")

    sp = add("pose", None, "list / save / rm named joint poses")
    psub = sp.add_subparsers(dest="pose_command", required=True, metavar="ACTION")
    pp = psub.add_parser("list", parents=[common], help="show saved poses")
    pp.add_argument("arms", nargs="*", metavar="ARM")
    pp.set_defaults(func=cmd_pose_list)
    pp = psub.add_parser("save", parents=[common], help="save the arm's current joints")
    pp.add_argument("arm", metavar="ARM")
    pp.add_argument("name", metavar="NAME")
    pp.add_argument("--force", action="store_true", help="overwrite an existing pose")
    pp.set_defaults(func=cmd_pose_save)
    pp = psub.add_parser("set", parents=[common], help="save a pose from six typed joint angles (degrees)")
    pp.add_argument("arm", metavar="ARM")
    pp.add_argument("name", metavar="NAME")
    pp.add_argument("degrees", nargs=6, type=float, metavar="DEG",
                    help="base shoulder elbow wrist1 wrist2 wrist3, in degrees")
    pp.add_argument("--force", action="store_true", help="overwrite an existing pose")
    pp.set_defaults(func=cmd_pose_set)
    pp = psub.add_parser("rm", parents=[common], help="delete a saved pose")
    pp.add_argument("arm", metavar="ARM")
    pp.add_argument("name", metavar="NAME")
    pp.set_defaults(func=cmd_pose_rm)

    sp = add("net", None, "set up the laptop's wired port for the arms (NetworkManager)")
    nsub = sp.add_subparsers(dest="net_command", required=True, metavar="ACTION")
    for name, fn, help_ in (("up", lambda c, a, s: net.net_up(c.network, a.dry_run, {n: x.ip for n, x in c.arms.items()}),
                             "create/activate the profile(s)"),
                            ("down", lambda c, a, s: net.net_down(c.network, a.dry_run), "deactivate it"),
                            ("status", lambda c, a, s: net.net_status(c.network), "show the port's state")):
        np_ = nsub.add_parser(name, parents=[common], help=help_)
        np_.add_argument("--dry-run", action="store_true", help="print the nmcli commands only")
        np_.set_defaults(func=fn)

    sp = add("sim", None, "URSim stand-ins for the arms (Docker)")
    ssub = sp.add_subparsers(dest="sim_command", required=True, metavar="ACTION")
    sp_ = ssub.add_parser("up", parents=[common], help="start one simulator per arm, powered and ready")
    sp_.add_argument("arms", nargs="*", metavar="ARM", help="default: every arm in arms.yaml")
    sp_.set_defaults(func=lambda c, a, s: simmod.up(c, c.select(a.arms, True)))
    sp_ = ssub.add_parser("down", parents=[common], help="remove the simulators")
    sp_.set_defaults(func=lambda c, a, s: simmod.down(c))
    sp_ = ssub.add_parser("status", parents=[common], help="list the simulators")
    sp_.set_defaults(func=lambda c, a, s: simmod.status(c))
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sim = args.sim or sim_default()
    if sim:
        os.environ["URCELL_SIM"] = "1"   # so library code called from here agrees
    try:
        cfg = load_config(args.config)
        return int(args.func(cfg, args, sim) or 0)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        return 130
    except (ConfigError, ArmError, DashboardError, PoseError, MotionFileError, GripperError, SequenceError,
            simmod.SimError, net.NetError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
