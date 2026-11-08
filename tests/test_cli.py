from urcell import poses
from urcell.cli import build_parser, main


def test_every_command_parses():
    p = build_parser()
    for argv in (["list"], ["check"], ["--sim", "status", "arm1", "-w"], ["status", "--sim"],
                 ["bringup", "-y"], ["stop", "arm1", "arm2"], ["freedrive", "arm1", "--save", "x"],
                 ["go", "home", "arm1", "--speed", "0.3"], ["home", "-y"], ["pose", "list"],
                 ["pose", "save", "arm1", "p"], ["pose", "rm", "arm1", "p"],
                 ["net", "up", "--dry-run"], ["sim", "up", "arm1"], ["scan", "192.168.10.0/24"]):
        a = p.parse_args(argv)
        assert callable(a.func), argv


def test_sim_flag_before_or_after_command():
    p = build_parser()
    assert p.parse_args(["--sim", "status"]).sim is True
    assert p.parse_args(["status", "--sim"]).sim is True
    assert p.parse_args(["status"]).sim is False


def test_list_and_pose_commands(write_config, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(poses, "REAL_FILE", tmp_path / "poses.yaml")
    monkeypatch.setattr(poses, "SIM_FILE", tmp_path / "poses.sim.yaml")
    poses.PoseStore(tmp_path / "poses.yaml").save("arm1", "home", [0] * 6)
    cfg = str(write_config())
    assert main(["--config", cfg, "list"]) == 0
    assert "poses: home" in capsys.readouterr().out
    assert main(["--config", cfg, "pose", "rm", "arm1", "nope"]) == 1
    assert "no pose 'nope'" in capsys.readouterr().err
    assert main(["--config", cfg, "pose", "rm", "arm1", "home"]) == 0
    # typed angles, negative numbers included
    assert main(["--config", cfg, "pose", "set", "arm1", "up", "90", "-90", "0", "-90", "180", "-45.5"]) == 0
    assert poses.PoseStore(tmp_path / "poses.yaml").load()["arm1"]["up"] == [90, -90, 0, -90, 180, -45.5]
    assert main(["--config", cfg, "pose", "set", "arm1", "up", "0", "0", "0", "0", "0", "0"]) == 1   # exists
    assert main(["--config", cfg, "pose", "set", "arm1", "bad", "0", "0", "0", "0", "0", "400"]) == 1


def test_bad_config_is_a_clean_error(write_config, capsys):
    path = write_config()
    path.write_text(path.read_text().replace("max_joint_speed", "max_joint_sped"))
    assert main(["--config", str(path), "list"]) == 1
    assert "unknown key" in capsys.readouterr().err
