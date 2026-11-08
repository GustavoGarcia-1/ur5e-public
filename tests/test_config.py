import pytest

from urcell.config import ConfigError, load_config


def test_repo_config_loads(repo_config):
    cfg = load_config(repo_config)
    assert "arm1" in cfg.arms
    assert cfg.arms["arm1"].enabled


def test_defaults_apply_and_arms_override(write_config):
    path = write_config()
    text = path.read_text().replace("    sim_ip: 192.168.56.101\n",
                                    "    sim_ip: 192.168.56.101\n    joint_speed: 0.2\n")
    path.write_text(text)
    cfg = load_config(path)
    assert cfg.arms["arm1"].motion.joint_speed == 0.2
    assert cfg.arms["arm2"].motion.joint_speed == 0.5
    assert cfg.arms["arm1"].motion.max_joint_speed == 1.0


def test_select_enabled_vs_sim_vs_named(write_config):
    cfg = load_config(write_config())
    assert [a.name for a in cfg.select(None, sim=False)] == ["arm1"]
    assert [a.name for a in cfg.select(None, sim=True)] == ["arm1", "arm2"]
    assert [a.name for a in cfg.select(["arm2"], sim=False)] == ["arm2"]   # named: even if disabled
    with pytest.raises(ConfigError, match="no arm named"):
        cfg.select(["arm9"], sim=False)


def test_host_and_web_port(write_config):
    cfg = load_config(write_config())
    assert cfg.arms["arm2"].host(sim=False) == "192.168.10.102"
    assert cfg.arms["arm2"].host(sim=True) == "192.168.56.102"
    assert cfg.web_port("arm2") == 6081


@pytest.mark.parametrize("old,new,match", [
    ("max_joint_speed: 1.0", "max_joint_sped: 1.0", "unknown key"),
    ("joint_speed: 0.5\n", "joint_speed: 1.5\n", "above max_joint_speed"),
    ("max_joint_speed: 1.0", "max_joint_speed: 9.0", "hardware limit"),
    ("linear_accel: 0.5", "linear_accel: -1", "must be > 0"),
    ("ip: 192.168.10.102", "ip: 192.168.10.101", "same as"),
    ("ip: 192.168.10.102", "ip: 999.1.1.1", "not an IPv4"),
    ("sim_ip: 192.168.56.102", "sim_ip: 10.0.0.2", "outside sim.subnet"),
    ("sim_ip: 192.168.56.102", "sim_ip: 192.168.56.1", "gateway"),
    ("host_ip: 192.168.10.100/24", "host_ip: 192.168.10.100", "prefix"),
    ("subnet: 192.168.56.0/24", "subnet: 192.168.10.0/24", "overlaps"),
    ("enabled: false", "enabled: maybe", "true or false"),
])
def test_bad_values_are_rejected(write_config, old, new, match):
    path = write_config()
    path.write_text(path.read_text().replace(old, new, 1))
    with pytest.raises(ConfigError, match=match):
        load_config(path)


def test_tcp_and_payload(write_config):
    path = write_config()
    path.write_text(path.read_text().replace(
        "    sim_ip: 192.168.56.101\n",
        "    sim_ip: 192.168.56.101\n    tcp: [0, 0, 0.15, 0, 0, 0]\n"
        "    payload: {mass: 1.2, cog: [0, 0, 0.05]}\n"))
    a = load_config(path).arms["arm1"]
    assert a.tcp == (0, 0, 0.15, 0, 0, 0)
    assert a.payload.mass == 1.2 and a.payload.cog == (0, 0, 0.05)


def test_payload_over_rating(write_config):
    path = write_config()
    path.write_text(path.read_text().replace(
        "    sim_ip: 192.168.56.101\n",
        "    sim_ip: 192.168.56.101\n    payload: {mass: 7, cog: [0, 0, 0]}\n"))
    with pytest.raises(ConfigError, match="UR5e rating"):
        load_config(path)
