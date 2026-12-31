"""The JAX vehicle model against the ecosystem sources it ports (firmware PID, mixer, SILS motor)."""
import functools

import numpy as np
import jax
import jax.numpy as jnp
import pytest

from stampfly_fpv import config, vehicle as V


@pytest.fixture(scope="module")
def p37():
    return V.params_from_config(config.load_yaml("vehicle/stampfly_37g.yaml"))


@pytest.fixture(scope="module")
def pxiao():
    return V.params_from_config(config.load_yaml("vehicle/stampfly_xiao.yaml"))


def test_hover_throttle_matches_sils_scenario(p37):
    # simulator/sils/scenarios/alt_flight.scn: open-loop hover at raw 3088 = (3088-2048)/2048 = 0.508, 3.87 V
    # (the scenario's sweep holds the terminal voltage at 3.87 V)
    assert float(V.hover_throttle(p37, jnp.float32(3.87))) == pytest.approx(0.508, abs=0.01)


def test_hover_voltage_sags_by_r_int(p37):
    v = float(V.hover_voltage(p37))
    assert 0.2 < float(p37.v_oc) - v < 0.5          # ~3.4 A through 0.1 ohm


def test_heavier_vehicle_needs_more_throttle(p37, pxiao):
    assert float(V.hover_throttle(pxiao)) > float(V.hover_throttle(p37)) + 0.03


def test_deadband():
    x = jnp.array([0.0, 0.04, -0.04, 0.05 + 1e-6, 1.0, -1.0, 0.525])
    y = np.asarray(V.deadband(x))
    assert y[:3].tolist() == [0.0, 0.0, 0.0]
    assert y[4] == pytest.approx(1.0) and y[5] == pytest.approx(-1.0)
    assert y[6] == pytest.approx(0.5)


def test_mixer_reproduces_roll_pitch_torque(p37):
    for tq in ([1e-3, 0, 0], [0, -2e-3, 0], [5e-4, 7e-4, 0]):
        t = V.mixer(p37, 0.4, jnp.array(tq))
        assert float(jnp.sum(t)) == pytest.approx(0.4, rel=1e-5)
        f = jnp.stack([jnp.zeros(4), jnp.zeros(4), -t], 1)
        torque = jnp.sum(jnp.cross(V.rotor_positions(p37), f), 0)
        np.testing.assert_allclose(np.asarray(torque[:2]), tq[:2], atol=1e-8)


def test_mixer_yaw_sign_matches_plant(p37):
    # a positive yaw torque command must speed up the motors whose reaction torque is +z (FR, RL)
    t = np.asarray(V.mixer(p37, 0.4, jnp.array([0.0, 0.0, 5e-4])))
    assert t[0] > t[1] and t[2] > t[3]
    assert (V.SPIN[0], V.SPIN[2]) == (1.0, 1.0)


def test_thrust_to_duty_monotone_and_clamped(p37):
    d = np.asarray(V.thrust_to_duty(p37, jnp.linspace(0, 0.3, 50), 3.8))
    assert d[0] == 0.0 and np.all(np.diff(d) >= 0) and d.max() == 1.0


def _pid_ref(sps, meas, dt, kp, ti, td, limit, eta=0.125):
    """Line-by-line scalar port of firmware sf_controller_pid/include/pid.hpp PID::compute."""
    integral = deriv = prev_error = prev_meas = 0.0
    first = True
    out = []
    for sp, y in zip(sps, meas):
        error = sp - y
        p = kp * error
        d = 0.0
        if td > 0:
            if not first:
                alpha = 2 * eta * td / dt
                a = (alpha - 1) / (alpha + 1)
                b = 2 * td / ((alpha + 1) * dt)
                deriv = a * deriv - b * (y - prev_meas)
                d = kp * deriv
        else:
            deriv = 0.0
        prev_meas = y
        first = False
        i_next = integral + (kp / ti) * (error + prev_error) * (dt * 0.5)
        o = p + i_next + d
        if not ((o > limit and error > 0) or (o < -limit and error < 0)):
            integral = i_next
        integral = min(max(integral, -limit), limit)
        prev_error = error
        out.append(min(max(p + integral + d, -limit), limit))
    return np.array(out)


@jax.jit
def _pid_scan(sps, meas, kp, ti, td, lim):
    kp_a, ti_a, td_a, lim_a = jnp.array([kp]), jnp.array([ti]), jnp.array([td]), jnp.array([lim])

    def step(st, xy):
        st, o = V.pid_compute(st, xy[0:1], xy[1:2], 0.0025, kp_a, ti_a, td_a, lim_a)
        return st, o[0]
    _, outs = jax.lax.scan(step, V.pid_init(1), jnp.stack([sps, meas], 1))
    return outs


@pytest.mark.parametrize("loop", ["att_roll", "rate_pitch", "rate_yaw"])
def test_pid_matches_firmware(loop):
    kp, ti, td = V.GAINS[loop]
    lim = V.LIMITS[loop]
    rng = np.random.default_rng(0)
    n = 400
    sps = np.repeat(rng.uniform(-1, 1, 8), n // 8) * (0.5 if loop == "att_roll" else 4.0)
    meas = np.cumsum(rng.normal(0, 0.02, n))
    ref = _pid_ref(sps, meas, 0.0025, kp, ti, td, lim)
    outs = np.asarray(_pid_scan(jnp.asarray(sps, jnp.float32), jnp.asarray(meas, jnp.float32), kp, ti, td, lim))
    np.testing.assert_allclose(outs, ref, rtol=2e-4, atol=1e-7)


@functools.partial(jax.jit, static_argnums=(4,))
def _spool_scan(p, d0, d1, v, n, dt=1 / 800):
    w0 = V.steady_omega(p, d0, v)

    def step(w, _):
        w = w + dt * V.omega_dot(p, w, d1, v)
        return w, w
    _, ws = jax.lax.scan(step, w0, None, length=n)
    return ws, w0, V.steady_omega(p, d1, v)


def _spool(p, d0, d1, v=3.87, dt=1 / 800, n=400):
    ws, w0, w1 = _spool_scan(p, d0, d1, v, n, dt)
    return np.asarray(ws), float(w0), float(w1)


def test_motor_lag_converges_and_scales_with_inertia(p37):
    ws, w0, w1 = _spool(p37, 0.55, 0.70)
    assert ws[-1] == pytest.approx(w1, rel=1e-3)
    tau = np.argmax(ws >= w0 + 0.632 * (w1 - w0)) / 800
    assert 0.005 < tau < 0.08            # tens of ms, as the plant's J and R_out give
    p_slow = p37.replace(j=p37.j * 1.3)
    ws2, *_ = _spool(p_slow, 0.55, 0.70)
    tau2 = np.argmax(ws2 >= w0 + 0.632 * (w1 - w0)) / 800
    assert tau2 / tau == pytest.approx(1.3, rel=0.1)


@functools.partial(jax.jit, static_argnums=(2,))
def _fly_jax(p, sticks, n_steps):
    v = V.hover_voltage(p)
    b = V.Body(jnp.array([0.0, 0, -1.0]), jnp.zeros(3), jnp.array([1.0, 0, 0, 0]), jnp.zeros(3),
               jnp.full(4, V.steady_omega(p, V.hover_duty(p), p.v_oc)))
    fw = V.fw_init()

    def tick(c, _):
        b, fw, v = c
        e = V.quat_to_euler(b.quat)
        fw, duty, _ = V.firmware_step(p, fw, sticks, e, b.omega, v, 0.0025)
        b, v = V.body_step(p, b, duty, 1 / 800, v)
        b, v = V.body_step(p, b, duty, 1 / 800, v)
        return (b, fw, v), (b.pos, V.quat_to_euler(b.quat))
    _, (pos, eul) = jax.lax.scan(tick, (b, fw, v), None, length=n_steps)
    return pos, eul


def _fly(p, sticks, seconds):
    pos, eul = _fly_jax(p, sticks, int(seconds * 400))
    return np.asarray(pos), np.asarray(eul)


def test_closed_loop_hover_is_level_and_slow(p37):
    thr = V.hover_throttle(p37)
    pos, eul = _fly(p37, jnp.array([thr, 0.0, 0.0, 0.0]), 2.0)
    assert np.abs(eul[:, :2]).max() < 1e-3
    assert abs(pos[-1, 2] - pos[0, 2]) < 0.15


@pytest.mark.parametrize("axis,sign", [(1, 1), (2, -1)])
def test_angle_mode_tracks_stick(p37, axis, sign):
    thr = V.hover_throttle(p37)
    s = [thr, 0.0, 0.0, 0.0]
    s[axis] = sign * 0.525                     # 0.5 after the deadband -> 15 deg
    pos, eul = _fly(p37, jnp.array(s), 1.0)
    assert eul[-1, axis - 1] == pytest.approx(sign * np.radians(15), abs=np.radians(1.5))
    # firmware convention: +roll stick -> right (+y body); +pitch stick -> nose up -> backwards (-x)
    if axis == 1:
        assert pos[-1, 1] > pos[0, 1] + 0.05
    else:
        assert pos[-1, 0] > pos[0, 0] + 0.05   # sign -1 (nose down) -> forwards


def test_yaw_stick_rate_and_heading_hold(p37):
    thr = V.hover_throttle(p37)
    _, eul = _fly(p37, jnp.array([thr, 0.0, 0.0, 0.2]), 1.0)   # (0.2-0.05)/0.95*5 = 0.79 rad/s
    rate = (eul[-1, 2] - eul[-200, 2]) / 0.5
    assert rate == pytest.approx(0.789, rel=0.1)
    _, eul0 = _fly(p37, jnp.array([thr, 0.0, 0.0, 0.0]), 1.0)
    assert abs(eul0[-1, 2]) < 1e-3


# The author's XIAO vehicle in position hold (12 flights, 2026-12-06 and 12-08): the hover throttle (commanded
# thrust / 0.672 N) averaged 0.66 to 0.74 per flight, and the motor duties split by diagonal, M1 and M3 (FR, RL)
# 0.05 to 0.24 above M2 and M4 in most flights (docs/sim/sim2real-gaps.md).
MEASURED_HOVER_THR = (0.66, 0.74)


@functools.partial(jax.jit, static_argnums=(2,))
def _fly_duties_jax(p, sticks, n_steps):
    v = V.hover_voltage(p)
    b = V.Body(jnp.array([0.0, 0, -1.0]), jnp.zeros(3), jnp.array([1.0, 0, 0, 0]), jnp.zeros(3),
               jnp.full(4, V.steady_omega(p, V.hover_duty(p), p.v_oc)))

    def tick(c, _):
        b, fw, v = c
        e = V.quat_to_euler(b.quat)
        fw, duty, _ = V.firmware_step(p, fw, sticks, e, b.omega, v, 0.0025)
        b, v = V.body_step(p, b, duty, 1 / 800, v)
        b, v = V.body_step(p, b, duty, 1 / 800, v)
        return (b, fw, v), (duty, V.quat_to_euler(b.quat), b.pos)
    _, (duty, eul, pos) = jax.lax.scan(tick, (b, V.fw_init(), v), None, length=n_steps)
    return duty, eul, pos


def _fly_duties(p, sticks, seconds):
    duty, eul, pos = _fly_duties_jax(p, sticks, int(seconds * 400))
    return np.asarray(duty), np.asarray(eul), np.asarray(pos)


def test_xiao_nominal_hover_throttle_is_the_measured_one(pxiao):
    assert MEASURED_HOVER_THR[0] <= float(V.hover_throttle(pxiao)) <= MEASURED_HOVER_THR[1]


def test_randomised_hover_throttle_contains_the_measured_range():
    from stampfly_fpv.env import Env
    env = Env(config.load(), randomize=True)
    doms = jax.jit(jax.vmap(env.sample_domain))(jax.random.split(jax.random.PRNGKey(0), 512))
    lo, hi = np.percentile(np.asarray(doms.hover_thr), [10, 90])
    assert lo < MEASURED_HOVER_THR[0] and hi > MEASURED_HOVER_THR[1]


def test_no_yaw_bias_by_default(pxiao):
    assert float(pxiao.yaw_bias) == 0.0


def test_yaw_torque_bias_splits_the_diagonals_and_heading_holds(pxiao):
    # a -z (anticlockwise seen from above) disturbance is countered by M1 and M3, whose reaction is +z
    p = pxiao.replace(yaw_bias=jnp.float32(-4e-4))
    duty, eul, pos = _fly_duties(p, jnp.array([V.hover_throttle(p), 0.0, 0.0, 0.0]), 3.0)
    late = duty[-400:].mean(0)
    split = (late[0] + late[2] - late[1] - late[3]) / 2
    assert 0.05 < split < 0.4
    assert abs(np.degrees(eul[-1, 2])) < 3.0
    assert np.abs(np.degrees(eul[-400:, :2])).max() < 2.0     # the XIAO's guessed CoM offset tilts it ~1 deg


def test_randomised_yaw_bias_is_sampled():
    from stampfly_fpv.env import Env
    env = Env(config.load(), randomize=True)
    doms = jax.jit(jax.vmap(env.sample_domain))(jax.random.split(jax.random.PRNGKey(1), 256))
    b = np.asarray(doms.vp.yaw_bias)
    r = config.load()["randomize"]["yaw_torque_bias"]
    assert b.min() < -0.5 * r and b.max() > 0.5 * r and np.abs(b).max() <= r
