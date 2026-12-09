# ur5e

Home base for the lab's two UR5e arms. **arm1** is the one in use now. **arm2**
is already described in `arms.yaml` and stays disabled until it is cabled up.

Everything goes through one config file and one command:

```
arms.yaml          the one place each arm is described: IP, speed caps, simulator stand-in
poses.yaml         named joint poses per arm (home, ...), written by ./ur
motions/           recorded motions per arm (motions/arm1/wave.csv), written by ./ur record
./ur               command line: check, status, bringup, freedrive, go, record, play, stop, sim, ...
urcell/            the Python package behind it (open_arm / open_cell, over ur_rtde)
examples/          read_state.py, wrist_wave.py
urscript/          programs for the pendant (ur5e_wrist_wave.script)
sim/seed/          lets URSim start with its safety configuration already confirmed
tests/             unit tests, plus URSim integration tests
```

## Setup

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]'
```

`./ur` uses `.venv` directly, so there's nothing to activate. Docker is only
needed for the simulator.

## Try it without a robot

```bash
./ur sim up                    # one URSim per arm in arms.yaml, powered on (~20 s; 1 GB image the first time)
./ur --sim check               # every step should say ok
./ur --sim status --watch
./ur --sim pose save arm1 home
./ur --sim home -y             # both simulated arms, together
./ur sim down
```

Each simulated pendant is in the browser: arm1 at http://localhost:6080/vnc.html,
arm2 at :6081. Jog the arm there. Poses saved in simulation go to `poses.sim.yaml`
(not committed) and are never used on a real arm.

## First connection to arm1

arm1 is at `192.168.50.2` on the laptop's built-in port (`eno2`, laptop
`192.168.50.100`). Its controller reports serial 20185500301 (checked 2026-12-07).

arm2 is at `192.168.50.3` on a USB-C Ethernet adapter (`enx000ec6953dd4`, laptop
`192.168.50.101`). Its controller reports serial 20225500823. It's listed under
`network.direct` in `arms.yaml`: only arm2's address is routed through that adapter,
so both arms share the subnet without a switch.

`./ur net up` sets up both ports, and `./ur check` shows each arm's serial. Both
PolyScope 5.26.2. This section is what to check if a connection stops working.

**On the pendant (once):**

1. *Settings > System > Network*: Static Address `192.168.50.2`, netmask
   `255.255.255.0`. If someone changes it, update `arms.yaml` (`ip`, and
   `network.host_ip` if the subnet changes).
2. *Settings > System > Remote Control*: Enable. Then tap **Local** at the top
   right and pick **Remote**. In Local mode this laptop can read the arm but can't
   move it. Switching back to Local on the pendant always takes control back.
3. On newer PolyScope versions, check *Settings > Security > Services*: Dashboard
   Server, RTDE and the Primary/Secondary client interfaces must be enabled. They
   are by default.

**On the laptop:** plug `eno2` into the Ethernet port in the control box.

```bash
./ur net up        # NetworkManager profile "ur5e": eno2 = 192.168.50.100/24; Wi-Fi keeps the internet
./ur check arm1    # cable -> address -> route -> ports -> dashboard -> RTDE, with the fix for anything that fails
```

The profile doesn't connect automatically, because `eno2` is shared with
another robot's profile (Baxter). Run `./ur net up` when you switch to the arms
and `./ur net down` to free the port. Not sure of the arm's IP? `./ur scan`
lists every UR controller on the subnet.

## Daily use

```bash
./ur bringup arm1                  # power on, release brakes (asks first)
./ur status --watch                # joints, TCP pose, robot and safety mode
./ur freedrive arm1 --save home    # hand-guide it, press Enter to lock, save the pose
./ur pose set arm1 upright 90.088 -90 0 -90 179.744 90.198   # or type the six angles (deg)
./ur home                          # every enabled arm to "home", together: shows the move, then asks
./ur go pick arm1 --speed 0.3      # any saved pose
./ur record arm1 wave              # teach a motion by hand (next section)
./ur play arm1 wave --speed 0.5    # and play it back
./ur stop                          # stop whatever is running on every arm
./ur poweroff
./ur gui                           # all of the above (and the gripper) in a browser page
```

`./ur -h` lists everything. Commands default to the enabled arms; name arms to
narrow it down (`./ur status arm1`). Add `--sim` to any command to target the
simulators.

## Control panel

```bash
./ur gui            # real arms: http://127.0.0.1:8765 (opens the browser)
./ur --sim gui      # the URSim stand-ins and a simulated gripper
```

One card per arm:
- connect, power on/off, take and release control, freedrive and STOP;
- joint and Cartesian jogs;
- saved poses, shown first and then confirmed;
- teach & replay;
- the gripper, with init, open, close, position, force and speed (all capped at 30 %).

It starts read-only. The pendant must be in Remote mode for Take control.

Every move goes through the same checks as the command line. The header slider
scales the move speeds (default 30 % of arms.yaml). Esc or Space is STOP ALL.

The page is served on 127.0.0.1 only, and every command carries a per-run token.
Quitting (Ctrl-C) stops the arms and releases control.

Only one program can use a gripper's serial port at a time: the GUI, `./ur
record`/`play`, or `python gripper.py`.

## Teach a motion and play it back

No camera is needed. Guide the arm through a motion by hand, and it repeats it,
gripper included.

```bash
./ur record arm1 wave              # freedrive: move to the start, Enter, move through it, Enter
                                   #   type o / c / 0..1000 + Enter meanwhile to drive the gripper
./ur play arm1 wave --speed 0.5    # half speed first; prints a summary and asks
./ur play arm1 wave --loop 3       # full speed, three times
./ur list                          # poses and motions per arm
```

In `./ur gui` it's the Teach & replay box: name it, then press Record (the arm
goes into freedrive). Click the gripper buttons as you go, then press Stop & save.
To replay, pick the motion and press Play. STOP / Esc / Space cancels a playback,
and nothing more is sent to the arm or gripper.

`record` samples the joints at 50 Hz (`--hz`) into `motions/arm1/wave.csv`. The
file is one row per sample, with time and six joint angles in degrees, so it can
be plotted, edited or generated by a script.

If the gripper was used, there is an 8th column: the gripper target in effect at
that moment (0 closed .. 1000 open, -1 before the first command).

`play` works in this order:
1. Puts the gripper back where it was when recording started.
2. Makes an ordinary joint move to the motion's start pose.
3. Streams the recording at its original timing, scaled by `--speed`, sending
   each gripper command at the moment it was given.

`--no-gripper` plays the arm alone.

Before anything moves, `play` checks the whole motion:
- joint range;
- speed: a motion faster than `max_joint_speed` is refused, with the `--speed`
  that would fit;
- the floor (below);
- the controller's own joint limits and safety planes.

The summary shows the duration, the fastest joint and the lowest point. Ctrl-C
brakes the arm at once. In URSim it was still within half a second. Killing the
process outright also stops the arm, because the controller's script halts when
the connection drops (also verified in URSim).

Motions recorded with `--sim` go to `motions.sim/` (not committed) and are never
played on a real arm. URSim can't be hand-guided, so a simulated recording stays
still; write a CSV instead to test playback there.

## Task sequences (two arms, no camera)

A sequence is a list of steps in `sequences/NAME.yaml`. Each step is one of:
- a move to a pose you taught by hand;
- a gripper action;
- a wait;
- a pause for the operator;
- several of these, one per arm, run together.

`sequences/handover.yaml` hands an object from arm1 to arm2. The object starts in
the same place every time, so no camera is needed.

```bash
./ur freedrive arm1 --save a1_above_pick   # teach each pose the file lists (or "Save current" in ./ur gui)
./ur seq list
./ur seq check handover                    # plans and checks everything, moves nothing
./ur seq run handover --step               # first time: asks before every step (scale 0.3)
./ur seq run handover --scale 0.5          # then straight through
```

In `./ur gui` it's the Sequence panel. Check shows every step with its size, time
and lowest point. Step through waits for Next before each step, and Run the rest
continues on its own. While a sequence runs, it owns both arm cards, so jogs and
gripper buttons are refused. STOP on either card, or STOP ALL, ends it.

```yaml
speed: 1.0                                           # optional, scales every move
steps:
  - parallel: [{arm: arm1, gripper: open}, {arm: arm2, gripper: open}]
  - {arm: arm1, go: a1_above_pick}                   # joint move to a saved pose
  - {arm: arm1, go: a1_pick, linear: true, speed: 0.5}   # straight line, half speed
  - {arm: arm1, gripper: close, expect: gripped}     # stops if it missed
  - {pause: "is it seated?"}                         # waits for Enter / Next
  - {wait: 0.5}
```

**Before anything moves**, the whole sequence is planned from where the arms are:
- every pose exists;
- every path (arm and tool) stays above the floor;
- targets are inside the controller's safety limits;
- each straight line has a path that ends at the taught joints. Teach a `linear`
  target close to the step before it.

**While it runs:**
- **Arm position.** Each move starts only if its arm is where the plan expects.
- **Missed grasp.** `expect: gripped` fails if the fingers closed on nothing. They
  meet at about 30, which the gripper also reports as "gripped".
- **Dropped object.** An arm that is holding something is watched, and a "dropped"
  reading stops everything.
- **Errors and stops.** Any error, Ctrl-C or STOP stops both arms and halts any
  moving gripper. A gripper that is holding something keeps holding it.

**Not checked: the two arms hitting each other.** The cell has no shared frame yet.
- Teach poses that keep the arms apart.
- Move one arm at a time when they are close.
- Run a new sequence with `--step` at low speed first.

With `--sim`, the simulated grippers close on a pretend object, so `expect:
gripped` can pass.

## From Python

Run scripts with `.venv/bin/python`. Set `URCELL_SIM=1` to target the simulators.

```python
from urcell import open_arm, open_cell

with open_arm("arm1") as arm:                    # read-only
    print(arm.joints(), arm.tcp_pose())          # rad; [x, y, z, rx, ry, rz] in m and rad

with open_arm("arm1", control=True) as arm:      # can move
    arm.go("home")                               # a pose from poses.yaml
    q = arm.joints(); q[5] += 0.2
    arm.move_joints(q)                           # default speed from arms.yaml; above the cap is refused
    p = arm.tcp_pose(); p[2] += 0.05
    arm.move_linear(p)                           # straight line

with open_cell(control=True) as cell:            # every enabled arm
    cell.go("home")                              # all at once; Ctrl-C stops all of them
```

Moves block until the arm arrives, and Ctrl-C still works because it stops the
arm first. They raise `MotionError` if the move is interrupted or ends away from
its target, and `LimitError` if the target or speed is out of bounds. To run two
moves at once, pass `wait=False`, then call `arm.wait()`.

Teleop and policies should stream joint targets through `arm.stream()`. It runs
every tick through the same limits as `play`:
- the speed and acceleration caps in `arms.yaml`, braking early so it stops on
  the target;
- the floor;
- the safety mode.

A target more than 20° from the last command is refused as a bug.

```python
with open_arm("arm1", control=True) as arm:
    with arm.stream(hz=125) as s:     # leaving the block, Ctrl-C included, brakes the arm
        for q in targets:             # rad; call send() once per tick, i.e. at hz
            s.send(q)
        s.settle(targets[-1])         # returns once the arm itself is on the target
```

For anything not wrapped here (force mode, I/O), `arm.ctl` and `arm.rx` are the
raw ur_rtde control and receive interfaces. The `arms.yaml` caps and the floor
don't apply to calls made through them.

## The wrist wave

`urscript/ur5e_wrist_wave.script` is the original pendant program (put it in a
Script node). One fix was needed: URScript has no `abs()`, so the program didn't
compile on PolyScope 5.26 (`Compile error: name 'abs' is not defined`). It now
uses `norm()`, which returns the absolute value of a number. With the fix, an
enabled copy waved ±5° in URSim as intended.

`examples/wrist_wave.py` is the same program in Python, with the same four
gates: an enable flag, standing still, within 1° of the taught start pose
`wave_start`, and targets inside the controller's limits.

```bash
./ur freedrive arm1 --save wave_start          # the verified clear pose
.venv/bin/python examples/wrist_wave.py arm1 --enable
```

## Safety

- **The pendant e-stop is the stop.** `./ur stop` and Ctrl-C are conveniences.
- The speed caps in `arms.yaml` refuse a faster move outright. They don't slow
  it down. Defaults: 0.5 rad/s for joint moves (cap 1.0) and 0.10 m/s for linear
  moves (cap 0.25).
- Every motion command prints the move (per-joint degrees, the largest move,
  and the time) and asks first. `-y` skips the question.
- Every target is checked against the controller's own limits before *any* arm
  moves. Those limits are joint limits and safety planes.
- **The floor.** Joint moves, played motions and streams are refused if the arm's
  surface would come within `min_height` (default 3 cm) of the table the base
  stands on. The check covers the whole path, not just the target, because a
  joint move's path isn't a straight line in space. Heights come from UR's
  collision model of the UR5e: it covers the arm's housings, and errs low by
  1-2 mm. A mounted tool is **not** modelled: add how far it sticks out past the
  flange to `min_height`. Nothing checks for collisions with anything else on the
  table or with the other arm.
- **The pendant speed slider doesn't slow a played motion.** In URSim, at 30%,
  the arm moved as fast as at 100% and just lagged further behind. Use `--speed`
  to slow playback. The slider does scale `go` and `home`.
- Once an arm stops (pendant stop, `./ur stop`, or a protective stop), Python
  never takes it back on its own. Moves raise until you call
  `arm.take_control()`.
- No `home` pose comes with the repo. Teach one on each real arm.
- The TCP and payload come from the pendant's installation unless `arms.yaml`
  sets them.

## Adding arm2

1. Put an unmanaged gigabit switch between the laptop's `eno2` and both
   control boxes.
2. arm2's pendant: static `192.168.50.3`, and Remote Control enabled, as above.
3. Run `./ur check arm2` until it's clean, then set `enabled: true` in `arms.yaml`.
4. `./ur freedrive arm2 --save home`

You can write two-arm code now, against the simulators: `./ur sim up` starts
both arms.

## Troubleshooting

`./ur check` names the failing step and prints the fix. The usual ones:

| `check` says | Fix |
|---|---|
| no link | cable, control box powered on, switch powered on |
| traffic would leave via wlo1 | `./ur net up`; the arm's IP must be inside `192.168.50.0/24` |
| no answer (timeout) | controller still booting, or a different IP: read it on the pendant or run `./ur scan` |
| ports closed (refused) | *Settings > Security > Services* on the pendant |
| pendant is in Local mode | switch it to Remote (see First connection, step 2) |
| safety configuration not confirmed | confirm it on the pendant. For URSim, open the web pendant and press the button |
| PROTECTIVE_STOP | clear the cause, then `./ur unlock arm1` |

When Python says "the control script is not running", someone pressed stop on
the pendant or ran `./ur stop`. Call `arm.take_control()` and retry.

## Simulator notes

- The image is pinned to URSim 5.26.3. In the e-Series simulator, model `UR5`
  *is* the UR5e.
- A fresh URSim sends no RTDE data until someone confirms its safety
  configuration in the GUI. `sim/seed/` holds the files that confirmation writes,
  and `./ur sim up` copies them into each container. If you change `sim.image`
  and `./ur --sim check` reports the configuration as unconfirmed, press
  *Confirm Safety Configuration* in the web pendant once, then recapture the files:
  ```bash
  docker cp urcell-sim-arm1:/ursim/.urcontrol/safety.conf.UR5 sim/seed/
  docker cp urcell-sim-arm1:/ursim/programs.UR5/default.installation sim/seed/
  docker cp urcell-sim-arm1:/ursim/programs.UR5/default.variables sim/seed/
  ```
- URSim accepts commands in Local mode. A real arm doesn't.

## Tests

```bash
.venv/bin/python -m pytest              # unit tests, plus URSim tests when ./ur sim up is running
```

## Notes

- Built on `ur_rtde` 1.6.5, which is pinned. Everything was developed against
  URSim 5.26.3. On the real arm1, `check`, `status`, `freedrive`, saved poses and
  the wrist wave have run. `go` between saved poses and `record` / `play` are
  tested in URSim only so far. For the first real `play`, use `--speed 0.5` and
  keep a hand on the e-stop.
- `ur_rtde`'s own remote-control check is flaky: it sometimes passes in Local
  mode. `urcell` turns it off and does its own check against the dashboard.
- ROS 2 isn't used. If the ROS 2 driver is added later, don't run it and an
  `urcell` control connection on the same arm at the same time.
