import numpy as np

from urcell.stream import limit_step

DT = 1 / 125


def run(target, vmax=1.0, amax=2.0, steps=2000, q0=None):
    q = np.zeros(6) if q0 is None else q0
    v = np.zeros(6)
    qs, vs = [q], [v]
    for _ in range(steps):
        q, v = limit_step(q, v, np.asarray(target, float), DT, vmax, amax)
        qs.append(q)
        vs.append(v)
    return np.array(qs), np.array(vs)


def test_reaches_target_without_overshoot():
    qs, vs = run([1.0, -0.5, 0, 0, 0, 0.2])
    assert np.allclose(qs[-1], [1.0, -0.5, 0, 0, 0, 0.2], atol=1e-5)
    assert qs[:, 0].max() <= 1.0 + 1e-3          # never past the target
    assert qs[:, 1].min() >= -0.5 - 1e-3


def test_speed_and_acceleration_are_capped():
    qs, vs = run([3.0, 0, 0, 0, 0, 0], vmax=1.0, amax=2.0)
    assert np.abs(vs).max() <= 1.0 + 1e-9
    assert np.abs(np.diff(vs, axis=0)).max() <= 2.0 * DT + 1e-9


def test_follows_a_moving_target_with_bounded_lag():
    q, v = np.zeros(6), np.zeros(6)
    lag = []
    for k in range(1, 1000):
        target = np.full(6, 0.3 * k * DT)        # ramp at 0.3 rad/s
        q, v = limit_step(q, v, target, DT, 1.0, 2.0)
        lag.append(target[0] - q[0])
    assert max(lag[-200:]) < 0.3 ** 2 / (2 * 2.0) + 0.01   # ~ v^2 / 2a
