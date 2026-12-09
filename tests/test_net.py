import pytest

from conftest import GOOD
from urcell import net
from urcell.config import ConfigError, load_config



def with_direct(entry: str) -> str:
    return GOOD.replace("  profile: ur5e\n", f"  profile: ur5e\n  direct:\n    - {entry}\n")


def test_direct_port_parses_and_routes_one_arm(write_config):
    cfg = load_config(write_config(with_direct("{interface: enx0011, arm: arm2, host_ip: 192.168.10.150}")))
    (d,) = cfg.network.direct
    assert (d.interface, d.arm, d.host_ip, d.profile) == ("enx0011", "arm2", "192.168.10.150", "ur5e-arm2")
    assert cfg.network.interface_for("arm2") == "enx0011" and cfg.network.interface_for("arm1") == "eno2"
    first, up = net.direct_up_commands(d, "192.168.10.102", exists=False)
    s = " ".join(first)
    assert "ipv4.addresses 192.168.10.150/32" in s and "ipv4.routes 192.168.10.102/32" in s
    assert "ipv4.never-default yes" in s and up == ["nmcli", "connection", "up", "ur5e-arm2"]


@pytest.mark.parametrize("entry, match", [
    ("{interface: enx0011, arm: arm3, host_ip: 192.168.10.150}", "no arm 'arm3'"),
    ("{interface: eno2, arm: arm2, host_ip: 192.168.10.150}", "second port"),
    ("{interface: enx0011, arm: arm2, host_ip: 192.168.10.150/24}", "no prefix"),
    ("{interface: enx0011, arm: arm2, host_ip: 10.0.0.5}", "inside 192.168.10.0/24"),
    ("{interface: enx0011, arm: arm2, host_ip: 192.168.10.100}", "free address"),
    ("{interface: enx0011, arm: arm2, host_ip: 192.168.10.102}", "an arm's IP"),
    ("{interface: enx0011, arm: arm2, host: 1}", "unknown|host_ip"),
])
def test_bad_direct_ports_are_rejected(write_config, entry, match):
    with pytest.raises(ConfigError, match=match):
        load_config(write_config(with_direct(entry)))
