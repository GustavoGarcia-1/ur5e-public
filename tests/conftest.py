import textwrap
from pathlib import Path

import pytest

from urcell.config import DEFAULT_CONFIG

GOOD = textwrap.dedent("""\
    defaults:
      joint_speed: 0.5
      joint_accel: 0.8
      linear_speed: 0.1
      linear_accel: 0.5
      max_joint_speed: 1.0
      max_joint_accel: 2.0
      max_linear_speed: 0.25
      max_linear_accel: 1.5
      rtde_frequency: 500
    arms:
      arm1:
        enabled: true
        ip: 192.168.10.101
        sim_ip: 192.168.56.101
      arm2:
        enabled: false
        ip: 192.168.10.102
        sim_ip: 192.168.56.102
    network:
      interface: eno2
      host_ip: 192.168.10.100/24
      profile: ur5e
    sim:
      image: universalrobots/ursim_e-series:5.26.3
      network: urcell-sim
      subnet: 192.168.56.0/24
      web_port: 6080
    """)


@pytest.fixture
def write_config(tmp_path: Path):
    """write_config(text=None, **replace) -> path of a temp arms.yaml."""
    def _write(text: str | None = None, **replace: str) -> Path:
        body = GOOD if text is None else text
        for old, new in replace.items():
            body = body.replace(old.replace("__", " "), new)
        p = tmp_path / "arms.yaml"
        p.write_text(body)
        return p
    return _write


@pytest.fixture
def repo_config() -> Path:
    return DEFAULT_CONFIG
