"""urcell: home base for the lab's UR5e arms.

    from urcell import open_arm, open_cell

    with open_arm("arm1") as arm:                    # read-only
        print(arm.joints())

    with open_arm("arm1", control=True) as arm:      # can move
        arm.go("home")

    with open_cell(control=True) as cell:            # every enabled arm
        cell.go("home")                              # all at once; Ctrl-C stops all

Arms, IPs and speed caps come from arms.yaml; named poses from poses.yaml.
Set URCELL_SIM=1 (or pass sim=True) to talk to the URSim stand-ins instead.
"""

from .arm import (Arm, ArmError, ArmState, Cell, LimitError, MotionError, NotReady,
                  open_arm, open_cell, wait_all)
from .config import ArmConfig, Config, ConfigError, load_config
from .dashboard import Dashboard, DashboardError
from .poses import PoseError, PoseStore, pose_store

__all__ = [
    "Arm", "ArmConfig", "ArmError", "ArmState", "Cell", "Config", "ConfigError",
    "Dashboard", "DashboardError", "LimitError", "MotionError", "NotReady",
    "PoseError", "PoseStore", "load_config", "open_arm", "open_cell", "pose_store", "wait_all",
]
