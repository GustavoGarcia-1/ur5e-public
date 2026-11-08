"""./ur: command line for the arms in arms.yaml. Run ./ur -h for the list of commands."""

from __future__ import annotations

import argparse
import math
import os
import select
import sys
import time

import numpy as np

from . import check, net, sim as simmod
from .arm import Arm, ArmError, _duration, open_arm, open_cell, sim_default
from .config import Config, ConfigError, load_config
from .dashboard import Dashboard, DashboardError
from .motions import Motion, MotionFileError, motion_store, plan as plan_motion, play as play_motion
from .poses import PoseError, pose_store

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


def _enter_pressed(timeout: float) -> bool:
    ready, _, _ = select.select([sys.stdin], [], [], max(0.0, timeout))
    if ready:
        sys.stdin.readline()
        return True
    return False


def cmd_record(cfg: Config, a, sim: bool) -> int:
    store = motion_store(sim)
    cfg.arm(a.arm)
    if store.exists(a.arm, a.name) and not a.force:
        raise MotionFileError(f"{a.arm} already has a motion {a.name!r}; add --force to overwrite it")
    if not 5 <= a.hz <= 125:
        raise ArmError("--hz: use 5..125")
    if sim:
        print("note: URSim can't be pushed by hand, so a simulated recording stays still.")
    with open_arm(a.arm, control=True, sim=sim, config=cfg) as arm:
        with arm.freedrive():
            print(f"{a.arm}: FREEDRIVE. Move the arm to where the motion starts, then press Enter to start recording.")
            while not _enter_pressed(0.1):
                sys.stdout.write(f"\r  joints deg {_deg(arm.joints())}")
                sys.stdout.flush()
            print(f"\n{a.arm}: RECORDING. Move it through the motion; press Enter to stop.")
            ts, qs = [], []
            t0 = time.monotonic()
            period = 1.0 / a.hz
            while True:
                now = time.monotonic() - t0
                ts.append(now)
                qs.append(arm.joints())
                if len(ts) % max(1, int(a.hz / 5)) == 0:
                    sys.stdout.write(f"\r  {now:6.1f} s  joints deg {_deg(qs[-1])}")
                    sys.stdout.flush()
                if _enter_pressed(t0 + len(ts) * period - time.monotonic()):
                    break
        print(f"\n{a.arm}: locked.")
    m = Motion(arm=a.arm, name=a.name, t=np.array(ts), q=np.array(qs))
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
    with open_arm(a.arm, control=True, sim=sim, config=cfg) as arm:
        p = plan_motion(arm, m, a.speed)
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
        if not _confirm("Play it? Keep a hand on the e-stop.", a.yes):
            return 1
        for i in range(a.loop):
            if a.loop > 1:
                print(f"  {i + 1}/{a.loop}", flush=True)
            play_motion(arm, m, a.speed, p)
        print("done.")
    return 0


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
            arm.check_move(targets[arm.name], a.speed, a.accel)   # refuse before asking, not after
        if not _confirm(f"Move {', '.join(cell.names)}? Keep a hand on the e-stop.", a.yes):
            return 1
        cell.move_joints(targets, a.speed, a.accel)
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

    sp = add("play", cmd_play, "play a recorded motion back (checked first, then asks)")
    sp.add_argument("arm", metavar="ARM")
    sp.add_argument("name", metavar="NAME")
    sp.add_argument("--speed", type=float, default=1.0, help="timing scale: 0.5 = half as fast (default 1)")
    sp.add_argument("--loop", type=int, default=1, help="play it this many times")
    sp.add_argument("-y", "--yes", action="store_true")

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
    for name, fn, help_ in (("up", lambda c, a, s: net.net_up(c.network, a.dry_run), "create/activate the profile"),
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
    except (ConfigError, ArmError, DashboardError, PoseError, MotionFileError, simmod.SimError, net.NetError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
