"""./ur check and ./ur scan. Read-only: nothing here moves an arm or changes a setting."""

from __future__ import annotations

import ipaddress
import math
import socket
import sys
from concurrent.futures import ThreadPoolExecutor

from . import net
from .config import ArmConfig, Config
from .dashboard import Dashboard, DashboardError
from .rtde_probe import probe

PORTS = [(29999, "dashboard"), (30001, "primary"), (30002, "secondary"),
         (30003, "real-time"), (30004, "RTDE")]


class Report:
    def __init__(self) -> None:
        self.failed = False
        self.color = sys.stdout.isatty()

    def _c(self, code: str, s: str) -> str:
        return f"\033[{code}m{s}\033[0m" if self.color else s

    def step(self, s: str) -> None:
        print("\n" + self._c("1", s))

    def ok(self, s: str) -> None:
        print(self._c("32", "  ok    ") + s)

    def info(self, s: str) -> None:
        print("        " + s)

    def warn(self, s: str, fix: str | None = None) -> None:
        print(self._c("33", "  warn  ") + s)
        if fix:
            print("        fix: " + fix)

    def fail(self, s: str, fix: str | None = None) -> None:
        self.failed = True
        print(self._c("31", "  FAIL  ") + s)
        if fix:
            print("        fix: " + fix)


def port_state(host: str, port: int, timeout: float = 1.5) -> str:
    """open | refused | timeout | unreachable"""
    try:
        socket.create_connection((host, port), timeout=timeout).close()
        return "open"
    except ConnectionRefusedError:
        return "refused"
    except (socket.timeout, TimeoutError):
        return "timeout"
    except OSError:
        return "unreachable"


# --------------------------------------------------------------------------- check


def run_check(cfg: Config, arms: list[ArmConfig], sim: bool) -> bool:
    r = Report()
    if not sim:
        _check_laptop(cfg, r)
    for arm in arms:
        _check_arm(cfg, arm, sim, r)
    print()
    return not r.failed


def _check_laptop(cfg: Config, r: Report) -> None:
    n = cfg.network
    r.step(f"laptop: {n.interface} on {n.host_ip}")
    if not net.iface_exists(n.interface):
        r.fail(f"no interface {n.interface} (have: {', '.join(net.all_interfaces())})",
               "set network.interface in arms.yaml to the wired port the arms plug into")
        return
    if net.iface_carrier(n.interface):
        r.ok("cable in, link up")
    else:
        r.fail("no link: cable unplugged, controller off, or the switch is off",
               f"plug {n.interface} into the control box's Ethernet port (or the arms' switch)")
    addrs = net.iface_addresses(n.interface)
    if n.iface_addr in addrs:
        r.ok(f"{n.interface} has {n.host_ip}")
    else:
        r.fail(f"{n.interface} has {', '.join(map(str, addrs)) or 'no IPv4 address'}, not {n.host_ip}",
               "./ur net up")
    for d in n.direct:
        if not net.iface_exists(d.interface):
            r.fail(f"{d.interface} (direct port for {d.arm}) isn't plugged in", "plug in its USB Ethernet adapter")
            continue
        if not net.iface_carrier(d.interface):
            r.fail(f"{d.interface} (direct port for {d.arm}): no link", f"cable it to {d.arm}'s control box")
        elif f"{d.host_ip}/32" in map(str, net.iface_addresses(d.interface)):
            r.ok(f"{d.interface} has {d.host_ip}, direct to {d.arm}")
        else:
            r.fail(f"{d.interface} (direct port for {d.arm}) doesn't have {d.host_ip}", "./ur net up")


def _check_arm(cfg: Config, arm: ArmConfig, sim: bool, r: Report) -> None:
    host = arm.host(sim)
    prefix = "./ur --sim" if sim else "./ur"
    r.step(f"{arm.name}: {host}{' (URSim)' if sim else ''}")

    # 1. route
    if not sim:
        dev, src = net.route_to(host)
        want = cfg.network.interface_for(arm.name)
        if dev == want:
            r.ok(f"route via {dev} from {src}")
        else:
            r.fail(f"traffic to {host} would leave via {dev or 'nowhere'}, not {want}",
                   f"./ur net up, and keep the arm's IP inside {cfg.network.subnet} (arms.yaml)")
            return   # don't knock on the robot's ports over the wrong network

    # 2. ports
    states = {p: port_state(host, p) for p, _ in PORTS}
    if all(s != "open" for s in states.values()):
        if sim:
            fix = "./ur sim up"
        else:
            fix = (f"is the controller on and finished booting? Is its IP really {host}? "
                   "(pendant: Settings > System > Network; or ./ur scan)")
        r.fail(f"no answer from {host} ({states[29999]})", fix)
        return
    closed = [f"{p} {name}" for p, name in PORTS if states[p] != "open"]
    if closed:
        r.fail(f"closed: {', '.join(closed)}",
               "pendant: Settings > Security > Services: enable Dashboard, Primary/Secondary and RTDE")
    else:
        r.ok("dashboard, primary, secondary, real-time and RTDE ports open")
    if states[29999] != "open":
        return

    # 3. dashboard
    try:
        with Dashboard(host) as d:
            model, serial, version = d.model(), d.serial(), d.polyscope_version()
            mode, safety = d.robot_mode(), d.safety_status()
            remote, program = d.is_remote_control(), d.program_state()
    except DashboardError as e:
        r.fail(str(e))
        return
    r.ok(f"{model} serial {serial}, {version}")
    ready = True
    if mode == "RUNNING":
        r.ok("robot mode RUNNING (powered, brakes released)")
    elif mode in ("POWER_OFF", "POWER_ON", "IDLE", "BOOTING"):
        ready = False
        r.warn(f"robot mode {mode}: readable, but it can't move yet", f"{prefix} bringup {arm.name}")
    else:
        ready = False
        r.warn(f"robot mode {mode}", "check the pendant")
    if safety in ("NORMAL", "REDUCED"):
        r.ok(f"safety {safety}")
    else:
        ready = False
        hint = {"PROTECTIVE_STOP": f"clear the cause, then {prefix} unlock {arm.name}"}.get(
            safety, "release the e-stop / close the safeguard, then bringup" if "STOP" in safety else "check the pendant")
        r.fail(f"safety {safety}", hint)
    if remote is True:
        r.ok("Remote Control mode")
    elif remote is False and sim:
        r.info("Local mode (URSim accepts commands either way)")
    elif remote is False:
        ready = False
        r.warn("pendant is in Local mode: reading works, moving from this laptop doesn't",
               "pendant: Settings > System > Remote Control > Enable, then tap the Local/Remote icon (top right) > Remote")
    else:
        r.info("Remote Control mode unknown (PolyScope older than 5.6)")
    r.info(f"program state: {program}")

    # 4. RTDE
    if states[30004] == "open":
        try:
            p = probe(host)
        except OSError as e:
            ready = False
            r.fail(f"RTDE probe failed: {e}")
        else:
            if p.version:
                r.ok("RTDE answers (controller {}.{}.{})".format(*p.version[:3]))
            elif p.safety_unconfirmed:
                ready = False
                fix = (f"open http://localhost:{cfg.web_port(arm.name)}/vnc.html and press "
                       "'Confirm Safety Configuration'" if sim
                       else "confirm the safety configuration on the pendant")
                r.fail("the safety configuration has not been confirmed, so RTDE sends no data", fix)
            else:
                ready = False
                r.fail(f"RTDE: {p.message}")
            if p.version:
                _check_stream(arm, host, r)
    else:
        ready = False

    if ready and not r.failed:
        r.ok(f"{arm.name} is ready to move from this laptop")


def _check_stream(arm: ArmConfig, host: str, r: Report) -> None:
    try:
        import rtde_receive
    except ImportError:
        r.warn("ur_rtde not installed; skipped reading joints", "see README 'Setup'")
        return
    try:
        rx = rtde_receive.RTDEReceiveInterface(host, arm.rtde_frequency)
        try:
            q = [math.degrees(x) for x in rx.getActualQ()]
        finally:
            rx.disconnect()
    except RuntimeError as e:
        r.fail(f"ur_rtde could not stream from {host}: {e}")
        return
    r.ok("joints (deg): " + "  ".join(f"{x:8.2f}" for x in q))


# --------------------------------------------------------------------------- scan


def scan(cfg: Config, subnet: str | None, sim: bool) -> int:
    if subnet:
        try:
            netw = ipaddress.IPv4Network(subnet, strict=False)
        except ValueError:
            raise ValueError(f"{subnet!r} is not a network like 192.168.10.0/24") from None
    else:
        netw = ipaddress.IPv4Network(cfg.sim.subnet) if sim else cfg.network.subnet
    if netw.num_addresses > 1024:
        raise ValueError(f"{netw} is too big to scan; use a /22 or smaller")
    mine = [(dev, i) for dev, i in net.local_ipv4() if i.ip in netw]
    if not mine:
        raise ValueError(f"this laptop has no address in {netw}, so a scan would go out over another "
                         f"network. {'Run ./ur sim up first.' if sim else 'Run ./ur net up first.'}")
    own = {i.ip for _, i in mine}
    hosts = [str(h) for h in netw.hosts() if h not in own]
    print(f"scanning {netw} via {mine[0][0]} for UR dashboards (port 29999)...")
    with ThreadPoolExecutor(max_workers=128) as ex:
        found = [h for h, s in zip(hosts, ex.map(lambda h: port_state(h, 29999, 0.5), hosts)) if s == "open"]
    if not found:
        print("none found. Check the cable/switch and the IP shown on the pendant (Settings > System > Network).")
        return 1
    by_ip = {a.host(sim): a.name for a in cfg.arms.values()}
    for h in sorted(found, key=ipaddress.IPv4Address):
        try:
            with Dashboard(h) as d:
                desc = f"{d.model():6} serial {d.serial():12} {d.polyscope_version()}"
        except DashboardError as e:
            desc = f"(dashboard error: {e})"
        tag = f"= {by_ip[h]}" if h in by_ip else "(not in arms.yaml)"
        print(f"  {h:15}  {desc}  {tag}")
    return 0
