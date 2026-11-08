#!/usr/bin/env python3
"""Wrist wave: the Python twin of urscript/ur5e_wrist_wave.script.

Same gates and the same motion as the URScript:
  1. off unless you pass --enable          (the script's wave_enabled flag)
  2. the arm must be standing still         (is_steady)
  3. every joint within 1 deg of the taught start pose "wave_start"
                                            (the script's ready_deg)
  4. all three targets pass the controller's safety-limit check
Then wrist 3 goes +5, -5, +5, -5 deg around where it started and back to
center, at 0.10 rad/s and 0.25 rad/s^2. --degrees makes the wave bigger
(5 deg only turns the flange about 3 mm at its rim, which is hard to see).

Check the full wrist / tool / cable sweep and the cell safeguards before
using --enable on a real arm. Try it in URSim first:

    ./ur sim up
    ./ur --sim pose save arm1 wave_start
    .venv/bin/python examples/wrist_wave.py arm1 --sim --enable

On the real arm, teach the start pose by hand:

    ./ur freedrive arm1 --save wave_start
    .venv/bin/python examples/wrist_wave.py arm1 --enable
"""

import argparse
import math
import sys

import numpy as np

import urcell

START_POSE = "wave_start"
START_TOL = math.radians(1.0)
MAX_DEGREES = 45.0
SPEED = 0.10   # rad/s
ACCEL = 0.25   # rad/s^2
JOINTS = ["base", "shoulder", "elbow", "wrist 1", "wrist 2", "wrist 3"]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("arm", help="arm name from arms.yaml, e.g. arm1")
    p.add_argument("--enable", action="store_true", help="actually wave (checked the sweep and safeguards)")
    p.add_argument("--sim", action="store_true", help="use the URSim stand-in")
    p.add_argument("-y", "--yes", action="store_true", help="don't ask before moving")
    p.add_argument("--degrees", type=float, default=5.0,
                   help=f"wave size each way (default 5, as in the URScript; max {MAX_DEGREES:.0f})")
    a = p.parse_args()
    if not 0 < a.degrees <= MAX_DEGREES:
        p.error(f"--degrees must be between 0 and {MAX_DEGREES:.0f}")
    offset = math.radians(a.degrees)

    if not a.enable:
        print("Wrist wave disabled. Teach and verify the start pose first, then pass --enable.")
        return 1

    with urcell.open_arm(a.arm, control=True, sim=a.sim or None) as arm:
        start = arm.pose(START_POSE)

        if not arm.is_steady():
            print("Wrist wave blocked. Start from a standstill.")
            return 1

        center = arm.joints()
        off = np.abs(center - start)
        if np.any(off > START_TOL):
            j = int(np.argmax(off))
            print(f"Wrist wave blocked. Jog to the verified start pose "
                  f"({JOINTS[j]} is {math.degrees(off[j]):.2f} deg away from '{START_POSE}').")
            return 1

        right = center.copy()
        right[5] += offset
        left = center.copy()
        left[5] -= offset

        # Checks the three joint targets against the active limits.
        # Clearance over the whole sweep is yours to verify.
        if not all(arm.ctl.isJointsWithinSafetyLimits(q.tolist()) for q in (center, right, left)):
            print("Wrist wave blocked. A target failed the controller limit check.")
            return 1

        if not a.yes:
            answer = input(f"Wave {a.arm}'s wrist 3 by +-{a.degrees:g} deg? Keep a hand on the e-stop. [y/N] ")
            if answer.strip().lower() not in ("y", "yes"):
                return 1

        for q in (right, left, right, left, center):
            arm.move_joints(q, SPEED, ACCEL)
        print("Wrist wave done.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except urcell.ArmError as e:
        sys.exit(f"error: {e}")
    except urcell.PoseError as e:
        sys.exit(f"error: {e}")
