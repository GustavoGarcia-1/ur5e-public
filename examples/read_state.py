#!/usr/bin/env python3
"""Print every enabled arm's joints and TCP height at 10 Hz. Read-only.

    .venv/bin/python examples/read_state.py          # real arms
    .venv/bin/python examples/read_state.py --sim    # URSim stand-ins (all arms)
"""

import sys
import time

import numpy as np

import urcell

with urcell.open_cell(sim="--sim" in sys.argv) as cell:
    try:
        while True:
            for arm in cell:
                q = np.degrees(arm.joints())
                z = arm.tcp_pose()[2] * 1000
                print(f"{arm.name}: joints {np.array2string(q, precision=1, suppress_small=True)} deg"
                      f"  tcp z {z:6.1f} mm")
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
