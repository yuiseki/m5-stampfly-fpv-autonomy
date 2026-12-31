"""Vehicle model in JAX: StampFly Ecosystem's motor ODE and rigid body, and the vehicle firmware's STABILIZE
(angle mode) controller, written to match the C++ (cited per function).

Frames: world NED (z down, origin on the floor), body FRD. Motor order as in the firmware: M1 FR, M2 RR,
M3 RL, M4 FL; FR and RL spin CCW seen from above (their reaction torque is +z FRD, i.e. clockwise).
"""
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from .params_ecosystem import ROUT_D, ROUT_OHM

G = 9.80665
ROUT_D_ = jnp.asarray(ROUT_D)
ROUT_OHM_ = jnp.asarray(ROUT_OHM)
# firmware constants (pid_controller.hpp, params.cpp defaults, sf_command)
MAX_ANGLE = 0.5236          # [rad] max_angle_
MAX_YAW_RATE = 5.0          # [rad/s] max_yaw_rate_
MAX_ATT_RATE_SP = 3.0       # [rad/s] attitude-loop output limit
MAX_THRUST = 0.672          # [N] max_thrust_
MAX_RP_TORQUE = 5.2e-3      # [N m]
MAX_YAW_TORQUE = 1.226e-3   # [N m] rate.yaw.max_torque
DEADBAND = 0.05
YAW_HOLD_KP, YAW_HOLD_RATE_MAX, YAW_HOLD_THROTTLE_FLOOR = 3.0, 2.0, 0.25
PID_ETA = 0.125
AVIONICS_A = 0.1            # [A] plant.hpp avionics_current_a
# (kp, ti, td) per loop: params.cpp defaults
GAINS = dict(rate_roll=(1.0e-3, 0.7, 0.002), rate_pitch=(1.426432e-3, 0.7, 0.025),
             rate_yaw=(8.029796e-4, 0.8, 0.0), att_roll=(5.0, 2.0, 0.04), att_pitch=(5.0, 2.0, 0.04))
LOOPS = ("att_roll", "att_pitch", "rate_roll", "rate_pitch", "rate_yaw")
LIMITS = dict(att_roll=MAX_ATT_RATE_SP, att_pitch=MAX_ATT_RATE_SP, rate_roll=MAX_RP_TORQUE,
              rate_pitch=MAX_RP_TORQUE, rate_yaw=MAX_YAW_TORQUE)


@struct.dataclass
class VehicleParams:
    mass: jnp.ndarray
    inertia: jnp.ndarray          # (3,)
    com: jnp.ndarray              # (3,) FRD, relative to the motor plane centre
    arm: jnp.ndarray
    ke: jnp.ndarray
    kt: jnp.ndarray
    cq: jnp.ndarray
    ct: jnp.ndarray
    j: jnp.ndarray
    i0a: jnp.ndarray
    i0b: jnp.ndarray
    eta: jnp.ndarray
    fw_ct: jnp.ndarray            # firmware curve
    fw_kappa: jnp.ndarray
    fw_am: jnp.ndarray
    fw_bm: jnp.ndarray
    fw_cm: jnp.ndarray
    v_oc: jnp.ndarray             # battery open-circuit voltage
    r_int: jnp.ndarray
    drag_xy: jnp.ndarray
    drag_z: jnp.ndarray
    gyro_noise: jnp.ndarray
    att_bias: jnp.ndarray         # (2,) roll, pitch estimator bias [rad]
    yaw_bias: jnp.ndarray = 0.0   # [N m] constant yaw torque on the body (FRD z), e.g. tilted motors or props


def params_from_config(v, f32=jnp.float32):
    m = v["motor"]
    fc = v["firmware_curve"]
    a = lambda x: jnp.asarray(x, f32)  # noqa: E731
    return VehicleParams(
        mass=a(v["mass"]), inertia=a(v["inertia"]), com=a(v.get("com_offset", [0, 0, 0])), arm=a(v["arm"]),
        ke=a(m["ke"]), kt=a(m["kt"]), cq=a(m["cq"]), ct=a(m["ct"]), j=a(m["j"]), i0a=a(m["i0a"]),
        i0b=a(m["i0b"]), eta=a(m["thrust_efficiency"]), fw_ct=a(fc["ct_gauge"]), fw_kappa=a(fc["kappa"]),
        fw_am=a(fc["am"]), fw_bm=a(fc["bm"]), fw_cm=a(fc["cm"]), v_oc=a(v["battery"]["voltage"]),
        r_int=a(v["battery"]["internal_resistance"]), drag_xy=a(v["drag"]["kxy"]), drag_z=a(v["drag"]["kz"]),
        gyro_noise=a(0.0), att_bias=a([0.0, 0.0]), yaw_bias=a(v.get("yaw_torque_bias", 0.0)))


# ------------------------------------------------------------------------------------------- motor (SILS plant)
def rout(duty):
    """R_out(D) [ohm], linear in the table (plant.cpp routOhm: below D=0.01 the first entry)."""
    d = jnp.clip(duty, ROUT_D[1], 1.0)
    return jnp.interp(d, ROUT_D_, ROUT_OHM_)


def motor_current(p, omega, duty, v):
    """plant.cpp motorCurrent: (V - Ke w) / R_out(D); no drive below D = 0.01."""
    i = (v - p.ke * omega) / rout(duty)
    return jnp.where(duty < ROUT_D[1], 0.0, i)


def omega_dot(p, omega, duty, v):
    """plant.cpp omegaDot: J dw/dt = Kt I - Cq w^2 - Kt (I0a + I0b w^2)."""
    drag = p.cq * omega ** 2 + p.kt * (p.i0a + p.i0b * omega ** 2)
    return (p.kt * motor_current(p, omega, duty, v) - drag) / p.j


def steady_omega(p, duty, v):
    """plant.cpp steadyStateOmega (closed form of omega_dot = 0)."""
    r = rout(duty)
    a = p.cq + p.kt * p.i0b
    b = p.kt * p.ke / r
    c = p.kt * p.i0a - p.kt * v / r
    w = (-b + jnp.sqrt(jnp.maximum(b * b - 4 * a * c, 0.0))) / (2 * a)
    return jnp.where(duty < ROUT_D[1], 0.0, jnp.maximum(w, 0.0))


def rotor_thrust(p, omega):
    return p.eta * p.ct * omega ** 2


# --------------------------------------------------------------------------------- firmware (STABILIZE path)
def deadband(x):
    """sf_command applyDeadband: zero inside 0.05, rescaled outside so full deflection stays 1."""
    return jnp.where(jnp.abs(x) < DEADBAND, 0.0, jnp.sign(x) * (jnp.abs(x) - DEADBAND) / (1 - DEADBAND))


def thrust_to_duty(p, thrust, vbat):
    """actuator.cpp thrustToDuty: w = sqrt(T / Ct_gauge), V = Am w^2 + Bm w + Cm, duty = V / Vbat."""
    w = jnp.sqrt(jnp.maximum(thrust, 0.0) / p.fw_ct)
    d = (p.fw_am * w * w + p.fw_bm * w + p.fw_cm) / vbat
    return jnp.clip(jnp.where(thrust <= 0.0, 0.0, d), 0.0, 1.0)


def mixer(p, thrust, torque):
    """actuator.cpp mixerCompute (B^-1): per-motor thrust, rows M1 FR, M2 RR, M3 RL, M4 FL."""
    up, uq, ur = torque[0], torque[1], torque[2]
    i_d, i_k = 1.0 / p.arm, 1.0 / p.fw_kappa
    return 0.25 * jnp.stack([thrust - i_d * up + i_d * uq + i_k * ur,
                             thrust - i_d * up - i_d * uq - i_k * ur,
                             thrust + i_d * up - i_d * uq + i_k * ur,
                             thrust + i_d * up + i_d * uq - i_k * ur])


def duty_to_thrust(p, vbat, duty=1.0):
    """The motor thrust that thrust_to_duty turns into this duty."""
    a, b, c = p.fw_am, p.fw_bm, p.fw_cm - duty * vbat
    w = (-b + jnp.sqrt(jnp.maximum(b * b - 4.0 * a * c, 0.0))) / (2.0 * a)
    return p.fw_ct * w * w


def mixer_priority(p, thrust, torque, vbat, yaw_keep=0.5):
    """The mixer, but when a motor would need more than it has: the yaw torque gives way first (to yaw_keep of it), then the
    thrust, and roll and pitch stay whole. The stock one cuts the motor off at its limit, which tips the vehicle over."""
    top = duty_to_thrust(p, vbat)
    rp = mixer(p, 0.0, torque.at[2].set(0.0))
    yaw = mixer(p, 0.0, jnp.array([0.0, 0.0, 1.0]) * torque)
    room = jnp.where(yaw > 0, top - thrust / 4 - rp, thrust / 4 + rp)      # for the yaw part, per motor: up, or down to nothing
    k = jnp.min(jnp.where(yaw != 0, jnp.maximum(room, 0.0) / jnp.maximum(jnp.abs(yaw), 1e-9), 1.0))
    part = rp + jnp.clip(k, yaw_keep, 1.0) * yaw
    return jnp.maximum(jnp.minimum(thrust / 4, top - jnp.max(part)), -jnp.min(part)) + part


@struct.dataclass
class PidState:
    integral: jnp.ndarray
    deriv: jnp.ndarray
    prev_error: jnp.ndarray
    prev_meas: jnp.ndarray
    first: jnp.ndarray


def pid_init(n=5):
    z = jnp.zeros(n)
    return PidState(z, z, z, z, jnp.ones(n, bool))


def pid_compute(st, sp, meas, dt, kp, ti, td, limit):
    """pid.hpp PID::compute, vectorised over loops: D on measurement with a bilinear first-order filter, trapezoid
    integral with conditional integration and a backstop clamp, output clamp."""
    err = sp - meas
    p_term = kp * err
    alpha = 2.0 * PID_ETA * td / dt
    a = (alpha - 1.0) / (alpha + 1.0)
    b = 2.0 * td / ((alpha + 1.0) * dt)
    deriv = jnp.where(st.first | (td <= 0), jnp.where(td <= 0, 0.0, st.deriv), a * st.deriv - b * (meas - st.prev_meas))
    d_term = jnp.where(st.first | (td <= 0), 0.0, kp * deriv)
    i_next = st.integral + (kp / ti) * (err + st.prev_error) * (dt * 0.5)
    out_test = p_term + i_next + d_term
    push = ((out_test > limit) & (err > 0)) | ((out_test < -limit) & (err < 0))
    integral = jnp.clip(jnp.where(push, st.integral, i_next), -limit, limit)
    out = jnp.clip(p_term + integral + d_term, -limit, limit)
    return PidState(integral, deriv, err, meas, jnp.zeros_like(st.first)), out


_KP = jnp.array([GAINS[k][0] for k in LOOPS])
_TI = jnp.array([GAINS[k][1] for k in LOOPS])
_TD = jnp.array([GAINS[k][2] for k in LOOPS])
_LIM = jnp.array([LIMITS[k] for k in LOOPS])


@struct.dataclass
class FwState:
    pid: PidState
    yaw_hold: jnp.ndarray         # heading target [rad]
    yaw_hold_active: jnp.ndarray
    climb: PidState = None        # (1,) ALT_HOLD's climb-rate loop (climb_step)


def fw_init(yaw=0.0):
    return FwState(pid_init(), jnp.asarray(yaw, jnp.float32), jnp.asarray(False), pid_init(1))


CLIMB_MAX = 0.5             # [m/s] altitude.climb_rate and .descent_rate, protocol SFA_GUIDE_CLIMB_MAX
CLIMB_CORRECTION = 0.15     # [N] max_thrust_correction_


def climb_step(fw, stick, climb_rate, hover_thr, dt, kp, ti):
    """The vertical channel of ALT_HOLD in flight: stick 0..1 -> climb rate -0.5..0.5 m/s, PI on it around the hover thrust
    (pid_controller.cpp, altitude velocity loop). Returns fw and the throttle that gives this thrust."""
    sp = (jnp.clip(stick, 0.0, 1.0) * 2.0 - 1.0) * CLIMB_MAX
    st, out = pid_compute(fw.climb, jnp.array([sp]), jnp.array([climb_rate]), dt, kp, ti, 0.0, CLIMB_CORRECTION)
    return fw.replace(climb=st), jnp.clip(hover_thr + out[0] / MAX_THRUST, 0.0, 1.0)


def wrap(a):
    return jnp.arctan2(jnp.sin(a), jnp.cos(a))


def firmware_step(p, fw, sticks, euler, gyro, vbat, dt, priority=False):
    """One 400 Hz ControlTask cycle in STABILIZE: sticks (throttle [0,1], roll, pitch, yaw [-1,1]) -> duties.
    pid_controller.cpp: roll/pitch_sp = stick * max_angle; attitude PID -> rate setpoint; yaw stick -> rate
    (heading hold while the yaw stick is centred and the throttle above 0.25); rate PIDs -> torques;
    thrust = throttle * max_thrust; B^-1 mixer; thrustToDuty."""
    thr = jnp.clip(sticks[0], 0.0, 1.0)
    r, pi_, y = deadband(sticks[1]), deadband(sticks[2]), deadband(sticks[3])
    roll_sp, pitch_sp = r * MAX_ANGLE, pi_ * MAX_ANGLE
    stick_yaw = y != 0.0
    engage = (~stick_yaw) & (thr > YAW_HOLD_THROTTLE_FLOOR)
    hold_target = jnp.where(engage & ~fw.yaw_hold_active, euler[2], fw.yaw_hold)
    hold_rate = jnp.clip(YAW_HOLD_KP * wrap(hold_target - euler[2]), -YAW_HOLD_RATE_MAX, YAW_HOLD_RATE_MAX)
    rate_sp_yaw = jnp.where(engage, hold_rate, y * MAX_YAW_RATE)
    # attitude loops (indices 0, 1) first, then rate loops (2, 3, 4) on their output
    pid_a, out_a = pid_compute(fw.pid, jnp.array([roll_sp, pitch_sp, 0, 0, 0]),
                               jnp.array([euler[0], euler[1], 0, 0, 0]), dt, _KP, _TI, _TD, _LIM)
    rate_sp = jnp.array([0.0, 0.0, out_a[0], out_a[1], rate_sp_yaw])
    meas = jnp.array([0.0, 0.0, gyro[0], gyro[1], gyro[2]])
    pid_r, out_r = pid_compute(fw.pid, rate_sp, meas, dt, _KP, _TI, _TD, _LIM)
    sel = jnp.array([True, True, False, False, False])
    pid = jax.tree.map(lambda x, z: jnp.where(sel, x, z), pid_a, pid_r)
    torque = out_r[2:5]
    mixed = mixer_priority(p, thr * MAX_THRUST, torque, vbat) if priority else mixer(p, thr * MAX_THRUST, torque)
    duties = thrust_to_duty(p, mixed, vbat)
    return FwState(pid, hold_target, engage, fw.climb), duties, dict(rate_sp=rate_sp[2:5], torque=torque,
                                                          att_sp=jnp.array([roll_sp, pitch_sp]))


# --------------------------------------------------------------------------------------- rigid body
def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return jnp.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_to_rot(q):
    """Body -> world rotation matrix of a unit quaternion (w, x, y, z)."""
    w, x, y, z = q
    return jnp.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                      [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_to_euler(q):
    """ZYX Euler (roll, pitch, yaw), as math::Quaternion::to_euler."""
    w, x, y, z = q
    roll = jnp.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = jnp.arcsin(jnp.clip(2 * (w * y - z * x), -1.0, 1.0))
    yaw = jnp.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return jnp.array([roll, pitch, yaw])


def euler_to_quat(roll, pitch, yaw):
    cr, sr = jnp.cos(roll / 2), jnp.sin(roll / 2)
    cp, sp = jnp.cos(pitch / 2), jnp.sin(pitch / 2)
    cy, sy = jnp.cos(yaw / 2), jnp.sin(yaw / 2)
    return jnp.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                      cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def rotor_positions(p):
    a = p.arm
    return jnp.array([[a, a, 0.0], [-a, a, 0.0], [-a, -a, 0.0], [a, -a, 0.0]])


SPIN = jnp.array([1.0, -1.0, 1.0, -1.0])     # +1: reaction torque +z FRD (FR, RL), -1: (RR, FL)


@struct.dataclass
class Body:
    pos: jnp.ndarray     # world NED [m] (centre of mass)
    vel: jnp.ndarray     # world NED [m/s]
    quat: jnp.ndarray    # body -> world
    omega: jnp.ndarray   # body FRD [rad/s]
    rotor: jnp.ndarray   # (4,) rotor speeds [rad/s]


def body_step(p, b, duties, dt, v):
    """Semi-implicit Euler step of the rotors (SILS omegaDot at supply v) and the rigid body. Thrust acts at each
    rotor, relative to the centre of mass; yaw reaction = Cq w^2 + J dw/dt by spin direction (plant.cpp); linear
    drag in the body frame. Returns the new body and the terminal voltage after this step
    (plant.cpp updateBattery: v = v_oc - R_int * (sum max(I_m, 0) + avionics))."""
    w0 = b.rotor
    rotor = jnp.maximum(w0 + dt * omega_dot(p, w0, duties, v), 0.0)
    wdot_r = (rotor - w0) / dt
    i_tot = jnp.sum(jnp.maximum(motor_current(p, rotor, duties, v), 0.0)) + AVIONICS_A
    v_new = p.v_oc - p.r_int * i_tot
    t = rotor_thrust(p, rotor)
    r_rel = rotor_positions(p) - p.com
    f_rot = jnp.stack([jnp.zeros(4), jnp.zeros(4), -t], axis=1)          # (4, 3) body
    yaw = jnp.sum(SPIN * (p.cq * rotor ** 2 + p.j * wdot_r)) + p.yaw_bias
    torque = jnp.sum(jnp.cross(r_rel, f_rot), axis=0) + jnp.array([0.0, 0.0, yaw])
    R = quat_to_rot(b.quat)
    v_body = R.T @ b.vel
    f_body = jnp.sum(f_rot, axis=0) - jnp.array([p.drag_xy, p.drag_xy, p.drag_z]) * v_body
    acc = R @ f_body / p.mass + jnp.array([0.0, 0.0, G])
    vel = b.vel + dt * acc
    pos = b.pos + dt * vel
    I = p.inertia
    w = b.omega
    wdot = (torque - jnp.cross(w, I * w)) / I
    omega = w + dt * wdot
    dq = 0.5 * quat_mul(b.quat, jnp.concatenate([jnp.zeros(1), omega]))
    q = b.quat + dt * dq
    q = q / jnp.linalg.norm(q)
    return Body(pos, vel, q, omega, rotor), v_new


def hover_duty(p, v=None):
    """Duty giving mg/4 thrust per motor at steady state (plant.cpp hoverDuty), by bisection."""
    v = p.v_oc if v is None else v
    target = p.mass * G / 4

    def body(_, lohi):
        lo, hi = lohi
        mid = 0.5 * (lo + hi)
        ok = rotor_thrust(p, steady_omega(p, mid, v)) < target
        return jnp.where(ok, mid, lo), jnp.where(ok, hi, mid)
    lo, hi = jax.lax.fori_loop(0, 40, body, (jnp.asarray(0.0), jnp.asarray(1.0)))
    return 0.5 * (lo + hi)


def hover_voltage(p, iters=6):
    """Terminal voltage while hovering: v = v_oc - R_int (4 I_motor + avionics), by fixed-point iteration."""
    def body(_, v):
        d = hover_duty(p, v)
        w = steady_omega(p, d, v)
        return p.v_oc - p.r_int * (4 * motor_current(p, w, d, v) + AVIONICS_A)
    return jax.lax.fori_loop(0, iters, body, p.v_oc)


def hover_throttle(p, v=None):
    """Throttle stick at which the firmware's commanded thrust gives hover in this plant (level, steady), at
    terminal voltage v (default: the sagged hover voltage)."""
    v = hover_voltage(p) if v is None else v
    d = hover_duty(p, v)

    def body(_, lohi):
        lo, hi = lohi
        mid = 0.5 * (lo + hi)
        ok = thrust_to_duty(p, mid * MAX_THRUST / 4, v) < d
        return jnp.where(ok, mid, lo), jnp.where(ok, hi, mid)
    lo, hi = jax.lax.fori_loop(0, 40, body, (jnp.asarray(0.0), jnp.asarray(1.0)))
    return 0.5 * (lo + hi)


np_float = np.float32
