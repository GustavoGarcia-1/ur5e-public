"""Load and validate arms.yaml."""

from __future__ import annotations

import ipaddress
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "arms.yaml"

NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]*$")

# Ceilings for the caps in arms.yaml: ur_rtde's documented limits for moveJ / moveL.
# They only catch typos; the caps you actually run with are far lower.
CEILINGS = {
    "max_joint_speed": 3.14,
    "max_joint_accel": 40.0,
    "max_linear_speed": 3.0,
    "max_linear_accel": 150.0,
}
UR5E_MAX_PAYLOAD_KG = 5.0

MOTION_KEYS = (
    "joint_speed", "joint_accel", "linear_speed", "linear_accel",
    "max_joint_speed", "max_joint_accel", "max_linear_speed", "max_linear_accel",
)
DEFAULT_KEYS = set(MOTION_KEYS) | {"rtde_frequency", "min_height"}
ARM_KEYS = DEFAULT_KEYS | {"enabled", "ip", "sim_ip", "tcp", "payload", "tool", "gripper"}
GRIPPER_BAUDS = (9600, 19200, 38400, 57600, 115200)


class ConfigError(ValueError):
    """arms.yaml is missing something or has a bad value."""


@dataclass(frozen=True)
class Motion:
    joint_speed: float
    joint_accel: float
    linear_speed: float
    linear_accel: float
    max_joint_speed: float
    max_joint_accel: float
    max_linear_speed: float
    max_linear_accel: float


@dataclass(frozen=True)
class Payload:
    mass: float
    cog: tuple[float, float, float]


@dataclass(frozen=True)
class GripperConfig:
    port: str           # serial device, ideally /dev/serial/by-id/...
    slave_id: int = 1
    baud: int = 115200


@dataclass(frozen=True)
class ArmConfig:
    name: str
    enabled: bool
    ip: str
    sim_ip: str
    motion: Motion
    rtde_frequency: float
    min_height: float | None = 0.03      # m between the arm's surface and its mounting surface; None = off
    tcp: tuple[float, ...] | None = None
    payload: Payload | None = None
    tool: tuple[float, float] | None = None     # (length, radius) m: mounted tool, for the floor check
    gripper: GripperConfig | None = None

    def host(self, sim: bool) -> str:
        return self.sim_ip if sim else self.ip


@dataclass(frozen=True)
class DirectPort:
    """A second wired port (e.g. a USB-C Ethernet adapter) with one arm cabled straight to it.
    Only that arm's IP is routed through it, so it can share the arms' subnet with `interface`."""
    interface: str
    arm: str
    host_ip: str      # this laptop's address on that port, no prefix (set as a /32)
    profile: str


@dataclass(frozen=True)
class Network:
    interface: str
    host_ip: str      # with prefix, e.g. 192.168.10.100/24
    profile: str
    direct: tuple[DirectPort, ...] = ()

    def interface_for(self, arm: str) -> str:
        """The laptop port an arm is reached through."""
        return next((d.interface for d in self.direct if d.arm == arm), self.interface)

    @property
    def iface_addr(self) -> ipaddress.IPv4Interface:
        return ipaddress.IPv4Interface(self.host_ip)

    @property
    def subnet(self) -> ipaddress.IPv4Network:
        return self.iface_addr.network


@dataclass(frozen=True)
class SimConfig:
    image: str
    network: str
    subnet: str
    web_port: int


@dataclass(frozen=True)
class Config:
    path: Path
    arms: dict[str, ArmConfig]   # in file order
    network: Network
    sim: SimConfig

    def arm(self, name: str) -> ArmConfig:
        try:
            return self.arms[name]
        except KeyError:
            raise ConfigError(
                f"no arm named {name!r} in {self.path.name} (have: {', '.join(self.arms)})"
            ) from None

    def select(self, names: list[str] | None, sim: bool) -> list[ArmConfig]:
        """The arms a command acts on.

        Named arms are always used, enabled or not. With no names: the enabled
        arms, or every arm in simulation.
        """
        if names:
            return [self.arm(n) for n in dict.fromkeys(names)]
        chosen = [a for a in self.arms.values() if sim or a.enabled]
        if not chosen:
            raise ConfigError(f"no arm is enabled in {self.path.name}")
        return chosen

    def web_port(self, name: str) -> int:
        """Host port for this arm's simulated pendant (noVNC)."""
        return self.sim.web_port + list(self.arms).index(name)


def load_config(path: str | os.PathLike | None = None) -> Config:
    path = Path(path or os.environ.get("URCELL_CONFIG") or DEFAULT_CONFIG)
    try:
        raw = yaml.safe_load(path.read_text())
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except yaml.YAMLError as e:
        raise ConfigError(f"{path.name} is not valid YAML: {e}") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"{path.name}: expected a mapping at the top level")
    _known(raw, {"defaults", "arms", "network", "sim"}, "top level")

    defaults = _mapping(raw.get("defaults") or {}, "defaults")
    _known(defaults, DEFAULT_KEYS, "defaults")

    network = _parse_network(_mapping(_required(raw, "network", "top level"), "network"))
    sim = _parse_sim(_mapping(_required(raw, "sim", "top level"), "sim"))

    arms_raw = _mapping(_required(raw, "arms", "top level"), "arms")
    if not arms_raw:
        raise ConfigError("arms: at least one arm is needed")
    arms = {name: _parse_arm(name, body, defaults) for name, body in arms_raw.items()}

    _check_unique(arms, "ip")
    _check_unique(arms, "sim_ip")
    for d in network.direct:
        if d.arm not in arms:
            raise ConfigError(f"network.direct: no arm {d.arm!r} in arms")
        if d.host_ip in {a.ip for a in arms.values()}:
            raise ConfigError(f"network.direct: host_ip {d.host_ip} is an arm's IP")
    sim_net = ipaddress.IPv4Network(sim.subnet)
    if sim_net.overlaps(network.subnet):
        raise ConfigError(f"sim.subnet {sim.subnet} overlaps network.host_ip {network.host_ip}")
    for a in arms.values():
        if ipaddress.IPv4Address(a.sim_ip) not in sim_net:
            raise ConfigError(f"arms.{a.name}.sim_ip {a.sim_ip} is outside sim.subnet {sim.subnet}")
        if ipaddress.IPv4Address(a.sim_ip) == next(sim_net.hosts()):
            raise ConfigError(f"arms.{a.name}.sim_ip {a.sim_ip} is the docker gateway address; pick another")

    return Config(path=path, arms=arms, network=network, sim=sim)


# --------------------------------------------------------------------------- parsing


def _parse_arm(name: Any, body: Any, defaults: dict) -> ArmConfig:
    where = f"arms.{name}"
    if not isinstance(name, str) or not NAME_RE.match(name):
        raise ConfigError(f"{where}: arm names must start with a letter and use only letters, digits, _ and -")
    body = _mapping(body or {}, where)
    _known(body, ARM_KEYS, where)
    merged = {**defaults, **body}

    for key in (*MOTION_KEYS, "rtde_frequency"):
        if key not in merged:
            raise ConfigError(f"{where}: {key} is not set (put it under defaults: or on the arm)")
        merged[key] = _positive(merged[key], f"{where}.{key}")

    motion = Motion(**{k: merged[k] for k in MOTION_KEYS})
    for kind in ("joint_speed", "joint_accel", "linear_speed", "linear_accel"):
        cap = f"max_{kind}"
        if getattr(motion, cap) > CEILINGS[cap]:
            raise ConfigError(f"{where}.{cap} = {getattr(motion, cap)} is above the hardware limit {CEILINGS[cap]}")
        if getattr(motion, kind) > getattr(motion, cap):
            raise ConfigError(f"{where}.{kind} = {getattr(motion, kind)} is above {cap} = {getattr(motion, cap)}")
    if merged["rtde_frequency"] > 500:
        raise ConfigError(f"{where}.rtde_frequency: the UR5e streams at most 500 Hz")

    tcp = None
    if body.get("tcp") is not None:
        tcp = tuple(_numbers(body["tcp"], 6, f"{where}.tcp"))

    payload = None
    if body.get("payload") is not None:
        p = _mapping(body["payload"], f"{where}.payload")
        _known(p, {"mass", "cog"}, f"{where}.payload")
        mass = _number(_required(p, "mass", f"{where}.payload"), f"{where}.payload.mass")
        if not 0 <= mass <= UR5E_MAX_PAYLOAD_KG:
            raise ConfigError(f"{where}.payload.mass must be 0..{UR5E_MAX_PAYLOAD_KG} kg (UR5e rating)")
        cog = tuple(_numbers(_required(p, "cog", f"{where}.payload"), 3, f"{where}.payload.cog"))
        payload = Payload(mass=mass, cog=cog)  # type: ignore[arg-type]

    min_height = merged.get("min_height", 0.03)
    if min_height is not None:
        min_height = _number(min_height, f"{where}.min_height")
        if not -1.0 <= min_height <= 1.0:
            raise ConfigError(f"{where}.min_height is in metres; {min_height} looks wrong")

    tool = None
    if body.get("tool") is not None:
        t = _mapping(body["tool"], f"{where}.tool")
        _known(t, {"length", "radius"}, f"{where}.tool")
        length = _number(_required(t, "length", f"{where}.tool"), f"{where}.tool.length")
        radius = _number(_required(t, "radius", f"{where}.tool"), f"{where}.tool.radius")
        if not (0 <= length <= 0.5 and 0 <= radius <= 0.2):
            raise ConfigError(f"{where}.tool: length 0..0.5 m and radius 0..0.2 m expected")
        tool = (length, radius)

    gripper = None
    if body.get("gripper") is not None:
        g = _mapping(body["gripper"], f"{where}.gripper")
        _known(g, {"port", "id", "baud"}, f"{where}.gripper")
        port = _required(g, "port", f"{where}.gripper")
        sid, baud = g.get("id", 1), g.get("baud", 115200)
        if not isinstance(port, str) or not port.startswith("/dev/"):
            raise ConfigError(f"{where}.gripper.port must be a /dev/... path")
        if not isinstance(sid, int) or isinstance(sid, bool) or not 1 <= sid <= 247:
            raise ConfigError(f"{where}.gripper.id must be a Modbus id 1..247")
        if baud not in GRIPPER_BAUDS:
            raise ConfigError(f"{where}.gripper.baud must be one of {GRIPPER_BAUDS}")
        gripper = GripperConfig(port=port, slave_id=sid, baud=baud)

    enabled = body.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ConfigError(f"{where}.enabled must be true or false")

    return ArmConfig(
        name=name,
        enabled=enabled,
        ip=_ip(_required(body, "ip", where), f"{where}.ip"),
        sim_ip=_ip(_required(body, "sim_ip", where), f"{where}.sim_ip"),
        motion=motion,
        rtde_frequency=merged["rtde_frequency"],
        min_height=min_height,
        tcp=tcp,
        payload=payload,
        tool=tool,
        gripper=gripper,
    )


def _parse_direct(d, i: int, main: Network) -> DirectPort:
    where = f"network.direct[{i}]"
    d = _mapping(d, where)
    _known(d, {"interface", "arm", "host_ip", "profile"}, where)
    host_ip = str(_required(d, "host_ip", where))
    try:
        addr = ipaddress.IPv4Address(host_ip)
    except ValueError:
        raise ConfigError(f"{where}.host_ip {host_ip!r}: a plain address like 192.168.10.101 (no prefix)") from None
    if addr not in main.subnet or addr == main.iface_addr.ip:
        raise ConfigError(f"{where}.host_ip {host_ip}: pick a free address inside {main.subnet}, "
                          f"not {main.iface_addr.ip}")
    port = DirectPort(interface=str(_required(d, "interface", where)), arm=str(_required(d, "arm", where)),
                      host_ip=host_ip, profile=str(d.get("profile") or f"{main.profile}-{d.get('arm')}"))
    if port.interface == main.interface:
        raise ConfigError(f"{where}.interface is network.interface; a direct port is a second port")
    return port


def _parse_network(n: dict) -> Network:
    _known(n, {"interface", "host_ip", "profile", "direct"}, "network")
    host_ip = str(_required(n, "host_ip", "network"))
    try:
        iface = ipaddress.IPv4Interface(host_ip)
    except ValueError:
        raise ConfigError(f"network.host_ip {host_ip!r} must look like 192.168.10.100/24") from None
    if "/" not in host_ip or iface.network.prefixlen == 32:
        raise ConfigError(f"network.host_ip {host_ip!r} needs a prefix, e.g. /24")
    main = Network(
        interface=str(_required(n, "interface", "network")),
        host_ip=host_ip,
        profile=str(_required(n, "profile", "network")),
    )
    raw = n.get("direct") or []
    if not isinstance(raw, list):
        raise ConfigError("network.direct: a list of {interface, arm, host_ip}")
    direct = tuple(_parse_direct(d, i, main) for i, d in enumerate(raw))
    for key in ("interface", "arm", "host_ip", "profile"):
        vals = [getattr(d, key) for d in direct]
        if len(set(vals)) != len(vals):
            raise ConfigError(f"network.direct: two entries share the same {key}")
    return Network(main.interface, main.host_ip, main.profile, direct)


def _parse_sim(s: dict) -> SimConfig:
    _known(s, {"image", "network", "subnet", "web_port"}, "sim")
    subnet = str(_required(s, "subnet", "sim"))
    try:
        ipaddress.IPv4Network(subnet)
    except ValueError:
        raise ConfigError(f"sim.subnet {subnet!r} is not a network like 192.168.56.0/24") from None
    port = _required(s, "web_port", "sim")
    if not isinstance(port, int) or not 1024 <= port <= 65000:
        raise ConfigError("sim.web_port must be an integer port 1024..65000")
    return SimConfig(
        image=str(_required(s, "image", "sim")),
        network=str(_required(s, "network", "sim")),
        subnet=subnet,
        web_port=port,
    )


# --------------------------------------------------------------------------- helpers


def _required(d: dict, key: str, where: str) -> Any:
    if d.get(key) is None:
        raise ConfigError(f"{where}: {key} is required")
    return d[key]


def _mapping(v: Any, where: str) -> dict:
    if not isinstance(v, dict):
        raise ConfigError(f"{where}: expected a mapping")
    return v


def _known(d: dict, allowed: set[str], where: str) -> None:
    unknown = set(d) - set(allowed)
    if unknown:
        raise ConfigError(f"{where}: unknown key(s) {', '.join(sorted(map(str, unknown)))} "
                          f"(allowed: {', '.join(sorted(allowed))})")


def _number(v: Any, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise ConfigError(f"{where} must be a number, got {v!r}")
    return float(v)


def _positive(v: Any, where: str) -> float:
    x = _number(v, where)
    if x <= 0:
        raise ConfigError(f"{where} must be > 0, got {v!r}")
    return x


def _numbers(v: Any, n: int, where: str) -> list[float]:
    if not isinstance(v, (list, tuple)) or len(v) != n:
        raise ConfigError(f"{where} must be a list of {n} numbers")
    return [_number(x, where) for x in v]


def _ip(v: Any, where: str) -> str:
    try:
        return str(ipaddress.IPv4Address(str(v)))
    except ValueError:
        raise ConfigError(f"{where} {v!r} is not an IPv4 address") from None


def _check_unique(arms: dict[str, ArmConfig], attr: str) -> None:
    seen: dict[str, str] = {}
    for a in arms.values():
        v = getattr(a, attr)
        if v in seen:
            raise ConfigError(f"arms.{a.name}.{attr} {v} is the same as arms.{seen[v]}.{attr}")
        seen[v] = a.name
