"""URSim stand-ins for the arms, one Docker container per arm in arms.yaml.

Each container gets the arm's sim_ip on a private Docker network, and its
pendant is served at http://localhost:<web_port + index>/vnc.html.

A fresh URSim refuses RTDE until someone presses "Confirm Safety
Configuration" in its GUI. sim/seed/ holds the files that dialog writes,
captured from URSim 5.26.3 (model UR5, which is the UR5e in the e-Series
simulator); they are copied into each container before it starts so no
click is needed. If you change sim.image and `./ur --sim check` reports the
safety configuration as unconfirmed, press the button once in the web
pendant and recapture the seed (see README).
"""

from __future__ import annotations

import shutil
import subprocess
import time

from .config import REPO_ROOT, ArmConfig, Config
from .dashboard import Dashboard, DashboardError

LABEL = "urcell.sim"
SEED_DIR = REPO_ROOT / "sim" / "seed"
SEED_FILES = {
    "safety.conf.UR5": "/ursim/.urcontrol/safety.conf.UR5",
    "default.installation": "/ursim/programs.UR5/default.installation",
    "default.variables": "/ursim/programs.UR5/default.variables",
}
ROBOT_MODEL = "UR5"   # UR5e in the e-Series simulator


class SimError(RuntimeError):
    pass


def container_name(arm: str) -> str:
    return f"urcell-sim-{arm}"


def up(cfg: Config, arms: list[ArmConfig]) -> int:
    _need_docker()
    _ensure_image(cfg.sim.image)
    _ensure_network(cfg)
    for arm in arms:
        _ensure_container(cfg, arm)
    for arm in arms:
        _bring_up(arm)
    print()
    for arm in arms:
        print(f"  {arm.name:8} {arm.sim_ip:15} pendant: http://localhost:{cfg.web_port(arm.name)}/vnc.html")
    print("\nUse it with --sim, e.g. ./ur --sim status")
    return 0


def down(cfg: Config) -> int:
    _need_docker()
    names = set(_docker("ps", "-a", "--filter", f"label={LABEL}=1", "--format", "{{.Names}}").split())
    names |= {container_name(a) for a in cfg.arms if _state(container_name(a))}
    for n in sorted(names):
        print(f"removing {n}")
        _docker("rm", "-f", n)
    if _docker("network", "ls", "-q", "--filter", f"name=^{cfg.sim.network}$"):
        _docker("network", "rm", cfg.sim.network, check=False)
    return 0


def status(cfg: Config) -> int:
    _need_docker()
    for arm in cfg.arms.values():
        name = container_name(arm.name)
        st = _state(name) or "not created"
        print(f"  {arm.name:8} {name:22} {st:10} {arm.sim_ip:15} "
              f"http://localhost:{cfg.web_port(arm.name)}/vnc.html")
    return 0


# --------------------------------------------------------------------------- steps


def _ensure_image(image: str) -> None:
    if subprocess.run(["docker", "image", "inspect", image], capture_output=True).returncode != 0:
        print(f"pulling {image} (about 1 GB, once)...")
        if subprocess.run(["docker", "pull", image]).returncode != 0:
            raise SimError(f"docker pull {image} failed")


def _ensure_network(cfg: Config) -> None:
    name, subnet = cfg.sim.network, cfg.sim.subnet
    r = subprocess.run(["docker", "network", "inspect", "-f", "{{(index .IPAM.Config 0).Subnet}}", name],
                       capture_output=True, text=True)
    if r.returncode == 0:
        if r.stdout.strip() != subnet:
            raise SimError(f"docker network {name} exists with subnet {r.stdout.strip()}, not {subnet}. "
                           f"Run ./ur sim down first.")
        return
    _docker("network", "create", "--subnet", subnet, name)


def _ensure_container(cfg: Config, arm: ArmConfig) -> None:
    name = container_name(arm.name)
    st = _state(name)
    if st == "running" and _container_ip(name, cfg.sim.network) == arm.sim_ip:
        print(f"{name}: already running")
        return
    if st:
        _docker("rm", "-f", name)
    print(f"{name}: starting URSim at {arm.sim_ip}")
    _docker("create", "--name", name,
            "--label", f"{LABEL}=1", "--label", f"{LABEL}.arm={arm.name}",
            "--network", cfg.sim.network, "--ip", arm.sim_ip,
            "-e", f"ROBOT_MODEL={ROBOT_MODEL}",
            "-p", f"127.0.0.1:{cfg.web_port(arm.name)}:6080",
            cfg.sim.image)
    for src, dst in SEED_FILES.items():
        path = SEED_DIR / src
        if path.exists():
            _docker("cp", str(path), f"{name}:{dst}")
    _docker("start", name)


def _bring_up(arm: ArmConfig, timeout: float = 120.0) -> None:
    """Wait for the controller, then power on and release brakes (sim only)."""
    deadline = time.monotonic() + timeout
    last = ""
    while time.monotonic() < deadline:
        try:
            with Dashboard(arm.sim_ip, timeout=2.0) as d:
                d.power_on(timeout=30)
                d.brake_release(timeout=30)
                print(f"{arm.name}: RUNNING")
                return
        except DashboardError as e:   # still booting
            last = str(e)
            time.sleep(2)
    raise SimError(f"{arm.name}: URSim did not come up in {timeout:.0f}s ({last}). "
                   f"Logs: docker logs {container_name(arm.name)}")


# --------------------------------------------------------------------------- docker


def _need_docker() -> None:
    if not shutil.which("docker"):
        raise SimError("docker is not installed")
    r = subprocess.run(["docker", "info"], capture_output=True, text=True)
    if r.returncode != 0:
        raise SimError("cannot talk to Docker (is the daemon running, and are you in the docker group?)")


def _state(name: str) -> str | None:
    r = subprocess.run(["docker", "inspect", "-f", "{{.State.Status}}", name], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def _container_ip(name: str, network: str) -> str | None:
    r = subprocess.run(["docker", "inspect", "-f",
                        f'{{{{(index .NetworkSettings.Networks "{network}").IPAddress}}}}', name],
                       capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def _docker(*args: str, check: bool = True) -> str:
    r = subprocess.run(["docker", *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise SimError(f"docker {' '.join(args[:2])} failed: {(r.stderr or r.stdout).strip()}")
    return r.stdout.strip()
