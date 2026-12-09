import pytest

from urcell.gripper import (REG_ACTUAL, REG_FORCE, REG_GRIP_STATE, REG_INIT, REG_INIT_STATE, REG_POSITION,
                            REG_SPEED, Gripper, GripperError, SimGripper)


class FakeInstrument:
    def __init__(self, init=1, position=1000):
        self.regs = {REG_INIT_STATE: init, REG_GRIP_STATE: 1 if init == 1 else -1, REG_ACTUAL: position}
        self.writes = []

    def read_register(self, reg, decimals, functioncode, signed):
        assert functioncode == 3
        return self.regs[reg]

    def write_register(self, reg, value, decimals, functioncode):
        assert functioncode == 6
        self.writes.append((reg, value))


def test_only_command_registers_are_written_and_limits_are_capped():
    m = FakeInstrument()
    g = Gripper(instrument=m)
    assert m.writes == []                                  # constructing sends nothing
    assert g.set_force(80) == 30 and g.set_force(5) == 20
    assert g.set_speed(100) == 30 and g.set_speed(0) == 1
    assert m.writes == [(REG_FORCE, 30), (REG_FORCE, 20), (REG_SPEED, 30), (REG_SPEED, 1)]
    with pytest.raises(GripperError, match="refusing to write register 0x0302"):
        g._write(0x0302, 1)


def test_first_move_sends_the_limits_and_positions_are_clamped():
    m = FakeInstrument()
    g = Gripper(instrument=m)
    g.move(500, wait=False)
    g.move(5000, wait=False)
    g.move(-3, wait=False)
    assert m.writes == [(REG_FORCE, 30), (REG_SPEED, 30), (REG_POSITION, 500),
                        (REG_POSITION, 1000), (REG_POSITION, 0)]


def test_no_motion_before_init_and_stop_holds_position():
    m = FakeInstrument(init=0)
    g = Gripper(instrument=m)
    with pytest.raises(GripperError, match="run init first"):
        g.close(wait=False)
    g.stop()                                               # nothing to stop: sends nothing
    assert m.writes == []
    g.init(wait=False)
    assert m.writes == [(REG_FORCE, 30), (REG_SPEED, 30), (REG_INIT, 1)]
    m.regs[REG_INIT_STATE], m.regs[REG_ACTUAL], m.regs[REG_GRIP_STATE] = 1, 640, 2
    n = len(m.writes)
    g.stop()                                               # holding something: leave it holding
    assert len(m.writes) == n
    m.regs[REG_GRIP_STATE] = 0                             # moving: halt it where it is
    g.stop()
    assert m.writes[-1] == (REG_POSITION, 640)


def test_sim_gripper_behaves_like_the_real_one():
    g = SimGripper()
    assert g.state() == -1
    with pytest.raises(GripperError):
        g.open(wait=False)
    g.init(wait=True)
    assert g.init_state() == 1 and g.position() == 1000 and g.state() == 1
    g.set_speed(100)
    assert g.speed == 30
    assert g.close() == 2 and g.position() == SimGripper.TOUCH     # fingertips meet: "gripped" at ~30
    assert g.move(600) == 1 and g.position() == 600
    h = SimGripper(object_pos=500)
    h.init(wait=True)
    assert h.close() == 2 and h.position() == 500                  # stopped on the pretend object
    assert h.open() == 1 and h.position() == 1000
    assert h.move(700) == 1 and h.move(300) == 2 and h.position() == 500   # still in the way
