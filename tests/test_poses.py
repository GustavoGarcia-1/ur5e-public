import math

import numpy as np
import pytest
import yaml

from urcell.poses import PoseError, PoseStore


def test_round_trip_in_degrees(tmp_path):
    store = PoseStore(tmp_path / "poses.yaml")
    q = np.radians([0, -90, 90, -90, -90, 12.3456])
    deg = store.save("arm1", "home", q)
    assert deg == [0.0, -90.0, 90.0, -90.0, -90.0, 12.346]
    np.testing.assert_allclose(store.get("arm1", "home"), np.radians(deg))
    on_disk = yaml.safe_load((tmp_path / "poses.yaml").read_text())
    assert on_disk == {"arm1": {"home": deg}}
    assert (tmp_path / "poses.yaml").read_text().startswith("# Named joint poses")


def test_names_delete_and_missing(tmp_path):
    store = PoseStore(tmp_path / "poses.yaml")
    store.save("arm1", "a", [0] * 6)
    store.save("arm1", "b", [0] * 6)
    store.save("arm2", "a", [0] * 6)
    assert store.names("arm1") == ["a", "b"]
    store.delete("arm1", "a")
    assert store.names("arm1") == ["b"]
    with pytest.raises(PoseError, match="no pose 'zzz'.*freedrive arm1 --save zzz"):
        store.get("arm1", "zzz")
    with pytest.raises(PoseError):
        store.delete("arm1", "zzz")


@pytest.mark.parametrize("bad", [[0] * 5, [0, 0, 0, 0, 0, "x"], [0, 0, 0, 0, 0, 400]])
def test_hand_edited_garbage_is_caught(tmp_path, bad):
    path = tmp_path / "poses.yaml"
    path.write_text(yaml.safe_dump({"arm1": {"p": bad}}))
    with pytest.raises(PoseError):
        PoseStore(path).get("arm1", "p")


def test_bad_pose_name(tmp_path):
    with pytest.raises(PoseError, match="pose name"):
        PoseStore(tmp_path / "p.yaml").save("arm1", "has space", [0] * 6)


def test_beyond_joint_range(tmp_path):
    with pytest.raises(PoseError, match="360"):
        PoseStore(tmp_path / "p.yaml").save("arm1", "x", [0, 0, 0, 0, 0, math.radians(361)])
