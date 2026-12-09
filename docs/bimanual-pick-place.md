# Two-arm pick and place (handover)

The task: arm1 picks an object up from a fixed spot on the table and holds it out in the middle. arm2 grips it, arm1 lets go and backs away, and arm2 puts it down at a second spot.

- **No camera.** The object starts on a taped mark every time.
- **Taught by hand.** Every arm pose was saved by hand-guiding the arm (freedrive).

**Status:** this ran end to end on the real cell on 2026-12-08. All 19 steps ran in one go, and both grip checks passed. arm2's gripper reported a grip at position 638 out of 1000.

**Tests:** 91 unit tests, plus 12 tests against UR's simulator (URSim), including a two-arm sequence. All pass.

## What a run does

`sequences/handover.yaml`, at the default speed:

| Steps | What happens |
|---|---|
| 1–2 | Both grippers open; both arms go to their ready poses |
| 3–6 | arm1 moves above the object, goes straight down 100 mm, closes the gripper (a grip is required to continue), and goes straight back up |
| 7 | arm1 carries the object to the handover point |
| 8–10 | arm2 moves 34 mm above the object, comes straight down, and closes (a grip is required to continue) |
| 11–13 | arm1 opens, goes straight up 80 mm, and returns to ready |
| 14–19 | arm2 lifts, moves above the place spot, goes down and opens (the gripper must report empty), then lifts and returns to ready |

Only one arm moves near the handover point at a time.

## How it works

**Poses.** The 10 named poses live in `poses.yaml`. They were taught with the browser control panel (`./ur gui`): freedrive, then "Save current". Two of them were computed instead of hand-placed, so the approaches are exact vertical lines:

- `a1_above_pick` is `a1_pick` raised 100 mm, with the gripper at the same angle.
- `a1_retreat` is `a1_handover` raised 80 mm.

**Sequence file.** The task is written as a step list in YAML. The step types are:

- `go` to a pose, as a joint move or a straight line;
- `gripper` open, close or a position, optionally with `expect: gripped` or `expect: empty`;
- `parallel` steps;
- `wait`;
- `pause`, which waits for the operator.

The parser is strict: unknown keys or values are rejected.

**Planner** (`urcell/sequence.py`, `plan`). Before anything moves, it plans the whole sequence from where the arms are now and refuses it if any step fails:

- every pose exists;
- each straight-line step has an inverse-kinematics solution all along the line, and ends within 2° of the taught joints, i.e. in the same arm configuration;
- the controllers' own safety limits (pendant joint limits and safety planes) are checked when the laptop has control of the arms;
- every path stays above the table, using UR's collision model of the arm plus a capsule for the gripper. A move may go as low as the hand-taught pose it is heading to (the arm has physically been there) but no lower. Jogging and streaming keep a fixed 30 mm margin.

**Runner** (`Runner`). It runs one step at a time:

- A move starts only if the arm is within 2° of where the plan expects it to be.
- If a gripper closes on nothing, the run stops.
- arm1 opens only after arm2 has reported a grip.
- If a gripper that is holding the object reports that it dropped it, the run stops.
- On any error, or STOP (button, Esc or Space), both arms stop. Grippers that are moving are halted; grippers that are holding keep holding.
- No motion is ever retried.

**Operator.** In the control panel's Sequence card:

- **Check** shows the plan without moving anything.
- **Step through** waits for Next before every step.
- **Run** goes straight through.

From the command line: `./ur seq check handover`, then `./ur seq run handover --step`.

## The cell

- **Arms.** Two UR5e. arm1 is at 192.168.50.2 on the laptop's wired port. arm2 is at 192.168.50.3 on a USB-Ethernet adapter, with a host route to it (`network.direct` in `arms.yaml`; `./ur net up` sets both up).
- **Grippers.** DH-Robotics PGEA-50-26, one per arm, over USB-RS485 (Modbus RTU).
  - Only the init, force, position and speed registers are ever written.
  - Force and speed are capped at 30%.
  - The fingers open to 27 mm at most, so the object must be narrower than about 25 mm.
- **Speed.** Capped at about 10% of the arm's maximum in `arms.yaml`: 0.3 rad/s for joints and 0.1 m/s for straight lines. The panel's speed slider scales down from there.
- **Tool and payload.** The tool point and payload come from the pendants, which read back 152 mm and 0.6 kg on both arms. `arms.yaml` does not override them.

## Limits and open items

- **The arms can hit each other.** Nothing checks for it. The transform between the two bases hasn't been measured; the yaw is estimated at about 200.8° and the offset is unknown. Safety rests on the taught poses and on one arm moving near the handover at a time. Measuring that transform is the next step toward a real arm-to-arm check, and toward mirrored two-arm motions.
- **No perception.** The object must start at the same spot each time. A RealSense D455 is connected to the laptop and its color and depth streams work; it isn't wired into any of this yet.
- **The e-stop may not stop the grippers.** They are powered from the control box's 24 V I/O. This is untested.
- **Payload is unconfirmed.** The pendants are set to 0.6 kg (an estimate); the gripper was quoted at 0.4 kg. Weighing it settles this.
- **arm1's network drops.** The wired port is shared with another robot's (Baxter's) network profile and sometimes falls back to it. `./ur net up` restores it.

## Files

| File | What it is |
|---|---|
| `urcell/sequence.py` | step-list parser, planner and runner |
| `sequences/handover.yaml` | this task |
| `poses.yaml` | the taught poses |
| `urcell/gripper.py` | gripper driver (Modbus RTU), plus a simulated gripper for tests |
| `urcell/gui.py`, `urcell/gui.html` | browser control panel: arms, grippers, poses, teach & replay, sequences |
| `urcell/arm.py`, `urcell/kinematics.py` | moves and the floor check (taught-pose rule); forward/inverse kinematics and straight-line paths |
| `urcell/config.py`, `urcell/net.py`, `arms.yaml` | the two-arm setup, including arm2's separate network port |
| `tests/test_sequence.py`, `tests/test_sim.py` | planner and runner tests (missed grasp, drop, cancel, arm moved since planning); two-arm run in URSim |
| `README.md` | "Control panel" and "Task sequences" sections: how to teach and run |
