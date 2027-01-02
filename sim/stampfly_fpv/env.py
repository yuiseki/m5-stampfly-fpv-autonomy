"""Gate-flight environment in JAX (functional, vmap/jit friendly).

Time structure (all explicit, all tested in tests/test_timing.py):
  policy step   = action_period (20 ms, 50 Hz) = n_ctrl control ticks
  control tick  = 1 / control_hz (2.5 ms): one firmware ControlTask cycle (STABILIZE)
  physics step  = control tick / physics_substeps
  control delay : the firmware at tick k uses the sticks the host sent at tick k - control_delay_ticks
                  (a ring buffer of sent sticks; zero-order hold between 50 Hz packets, as the firmware does)
  motor delay   : extra duty -> motor transport delay (ring buffer of duties, SILS-style), then the rotor ODE
                  (the spool-up lag comes from the SILS motor model itself)
  camera        : frames captured at t_k = phase + k / fps; frame k arrives at t_k + latency + |N(0, jitter)|,
                  or never (probability frame_drop). The observation at time t is the latest-captured frame that
                  has arrived by t (latest-frame handoff, as the host forwarder delivers them). The env records the
                  pose at every control tick so the renderer can draw the scene as it was at t_k (and across the
                  exposure for motion blur).
Rendering is not done here (teacher training needs none); frame_info() gives which frame the policy sees
and the poses to draw.
"""
import warnings
from pathlib import Path
from typing import Optional

import cv2
import jax
import jax.numpy as jnp
import numpy as np
from flax import struct

from . import config
from . import course as C
from . import vehicle as V

STICK_RING = 16          # >= max control delay ticks + 1 (30 ms = 12 ticks)
DUTY_RING = 4            # motor transport delay up to 3 ticks (7.5 ms)
POSE_RING = 96           # 240 ms of poses at 400 Hz (latency + jitter + a few dropped frames + exposure)
FRAME_CANDIDATES = 8
VBAT_TICKS = 40          # firmware battery voltage refresh: PowerTask / INA3221 at 10 Hz (config.hpp)


@struct.dataclass
class Domain:
    vp: V.VehicleParams
    control_delay_ticks: jnp.ndarray
    motor_delay_ticks: jnp.ndarray
    cam_latency: jnp.ndarray
    cam_jitter: jnp.ndarray
    frame_drop: jnp.ndarray
    cam_phase: jnp.ndarray
    cam_pitch: jnp.ndarray       # [rad], negative = optical axis below the body x axis
    cam_roll: jnp.ndarray
    cam_pos: jnp.ndarray         # (3,) FRD
    fov_scale: jnp.ndarray
    exposure: jnp.ndarray
    brightness: jnp.ndarray
    contrast: jnp.ndarray
    noise_std: jnp.ndarray
    hover_thr: jnp.ndarray       # throttle stick that hovers this vehicle (privileged; reward reference)
    gate_rgb: jnp.ndarray        # (3,) surface colours (render.py), before the white balance
    post_rgb: jnp.ndarray        # (3,) post or table legs
    table_rgb: jnp.ndarray       # (3,) table top
    floor_rgb: jnp.ndarray       # (2, 3) the floor's two tones (checker squares or alternate planks)
    wall_rgb: jnp.ndarray        # (4, 3)
    ceil_rgb: jnp.ndarray        # (3,)
    floor_planks: jnp.ndarray    # 1: a plank floor, 0: a checker floor
    wb: jnp.ndarray              # (3,) per-channel gain of the camera's white balance
    use_bg: jnp.ndarray          # 1: draw the baked background (course.background) if there is one, 0: the plain room
    bg_index: jnp.ndarray        # which of the course.background list (int32; 0 for a single one)
    # wall panels (visual only; course.wall_panels P per wall, default 0 -> shape (4, 0, ...)); walls by render.py's
    # wall index (0: x = +X/2, 1: y = +Y/2, 2: x = -X/2, 3: y = -Y/2). A rectangle is [along0, along1, z0, z1]: along
    # the wall (world y on walls 0 and 2, world x on walls 1 and 3) and world z (NED, z0 < z1 <= 0).
    panel_rect: Optional[jnp.ndarray] = None    # (4, P, 4)
    panel_rgb: Optional[jnp.ndarray] = None     # (4, P, 3)
    panel_kind: Optional[jnp.ndarray] = None    # (4, P) 0 window, 1 curtain, 2 poster / TV
    # image decals (course.wall_images, N images; Env.wall_images holds the texels): wall index and rectangle as above
    decal_wall: Optional[jnp.ndarray] = None    # (N,)
    decal_rect: Optional[jnp.ndarray] = None    # (N, 4)


@struct.dataclass
class EnvState:
    body: V.Body
    fw: V.FwState
    tick: jnp.ndarray            # control ticks since reset
    stick_ring: jnp.ndarray      # (STICK_RING, 4) sticks sent at each tick (index tick % STICK_RING)
    duty_ring: jnp.ndarray       # (DUTY_RING, 4)
    pose_ring: jnp.ndarray       # (POSE_RING, 7) pos + quat after each tick
    gate: jnp.ndarray            # index of the next gate
    prev_action: jnp.ndarray     # (4,) last sticks
    act_hist: jnp.ndarray        # (H, 4) previous sticks, newest first
    prev_dist: jnp.ndarray
    done: jnp.ndarray
    outcome: jnp.ndarray         # 0 running, 1 success, 2 collision, 3 missed gate, 4 flip, 5 timeout
    gate_err: jnp.ndarray        # (MAX_GATES,) distance from the gate centre at each pass (nan if not passed)
    pass_time: jnp.ndarray
    vbat: jnp.ndarray            # terminal voltage now (plant)
    blind: jnp.ndarray           # [s] for how long the gate has been out of the camera's view (next_blind)
    est: jnp.ndarray             # (10,) error of the estimated state, gate frame: bias (3), wander (3), velocity (3), yaw
    vbat_fw: jnp.ndarray         # what the firmware divides by: INA3221 sample held for 100 ms (PowerTask 10 Hz)
    key: jnp.ndarray
    domain: Domain
    course: C.Course


PANEL_KIND_P = (0.3, 0.35, 0.35)       # window, curtain, poster / TV
_WARNED = set()


def load_wall_images(entries, max_side=128):
    """course.wall_images [{path, width_m}] -> ((N, H, W, 3) float texels in [0, 1] (RGB, zero padded), (N, 2) int
    sizes (h, w), (N,) widths [m]), or None when there are none. A path is relative to sim/ unless absolute; a
    missing file is skipped with a warning (once per path), so a checkout without the local textures still runs."""
    imgs, widths = [], []
    for e in entries or ():
        path = Path(e["path"])
        path = path if path.is_absolute() else config.ROOT / path
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            if str(path) not in _WARNED:
                _WARNED.add(str(path))
                warnings.warn(f"wall image {path} not found; left out", UserWarning, stacklevel=2)
            continue
        f = min(1.0, max_side / max(bgr.shape[:2]))
        if f < 1.0:
            bgr = cv2.resize(bgr, (max(1, round(bgr.shape[1] * f)), max(1, round(bgr.shape[0] * f))), interpolation=cv2.INTER_AREA)
        imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)
        widths.append(float(e["width_m"]))
    if not imgs:
        return None
    H, W = max(i.shape[0] for i in imgs), max(i.shape[1] for i in imgs)
    tex = np.zeros((len(imgs), H, W, 3), np.float32)
    for j, i in enumerate(imgs):
        tex[j, :i.shape[0], :i.shape[1]] = i
    hw = np.array([i.shape[:2] for i in imgs], np.int32)
    return jnp.asarray(tex), jnp.asarray(hw), np.array(widths, np.float32)


OUTCOMES = ["running", "success", "collision", "missed_gate", "flip", "timeout"]


class _JitMethod:
    """Cache a per-instance jax.jit wrapper lazily so eager calls do not recompile inner scans/vmaps."""

    def __init__(self, fn):
        self.fn = fn
        self.attr = f"_jit_{fn.__name__}"

    def __get__(self, obj, objtype=None):
        if obj is None:
            return self.fn
        j = obj.__dict__.get(self.attr)
        if j is None:
            fn = self.fn
            j = jax.jit(lambda *a, **kw: fn(obj, *a, **kw))
            obj.__dict__[self.attr] = j
        return j


class Env:
    STATE_HOVER = 0.6            # the hover throttle as a state policy sees it, whatever the vehicle's really is

    def __init__(self, cfg, randomize=False):
        self.cfg = cfg
        self.randomize = randomize
        t = cfg["timing"]
        self.ctrl_dt = 1.0 / t["control_hz"]
        self.n_sub = int(t["physics_substeps"])
        self.n_ctrl = int(round(t["action_period"] / self.ctrl_dt))
        assert abs(self.n_ctrl * self.ctrl_dt - t["action_period"]) < 1e-9, "action period must be whole ticks"
        self.fps = float(t["camera_fps"])
        self.vp0 = V.params_from_config(cfg["vehicle"])
        self.cc = cfg["course"]
        if self.cc.get("track"):            # a course file (FPVTrackside track): its gates, flown as a circuit
            tp = Path(self.cc["track"])
            tp = tp if tp.is_absolute() else Path(__file__).resolve().parents[1] / tp
            tpos, tyaw = C.load_track(tp, scale=float(self.cc.get("track_scale", 1.0)))
            self.cc.update(circuit=True, num_gates=len(tpos), _track_pos=tpos.tolist(), _track_yaw=tyaw.tolist())
        self.rc = cfg["randomize"]
        self.rw = cfg["reward"]
        self.radius = float(cfg["vehicle_radius"])
        self.H = int(cfg["action"]["history"])
        self.guide = bool(cfg["action"].get("guide", False))   # sticks[0] is a climb rate that the firmware holds
        self.push_rate = float(self.rc.get("push_rate", 0.0)) if randomize else 0.0
        self.rough = bool(self.rc.get("rough", False)) and randomize
        self.boxes = C.gate_boxes(self.cc)
        self.room = jnp.asarray(self.cc["room"], jnp.float32)
        self.half = self.cc["gate_inner"] / 2
        _h, _o = self.cc["gate_inner"] / 2, self.cc["gate_inner"] / 2 + self.cc["gate_border"]
        _sq = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float32)
        self._corners = jnp.asarray(np.c_[np.zeros(8), np.concatenate([_sq * _h, _sq * _o])], jnp.float32)   # gate frame
        self.circuit = bool(self.cc.get("circuit", False))     # gates in a closed loop, flown for `laps` laps
        # loop: one gate flown round and round for `laps` passes, on the way back past a point loop_radius beside it
        self.loop = bool(self.cc.get("loop", False)) and not self.circuit
        # pair: two gates side by side, flown out through one and back through the other (course.sample_pair)
        self.pair = bool(self.cc.get("pair")) and self.circuit
        if self.cc.get("pair") and (not self.circuit or self.cc["num_gates"] != 2):
            raise ValueError("course.pair is a circuit of two: course.circuit=true, course.num_gates=2")
        self.loop_radius = float(self.cc.get("loop_radius", 0.75))
        self.loop_side = float(self.cc.get("loop_side", 1))
        if self.loop and (self.cc["num_gates"] != 1 or self.cc.get("random_num_gates", False)):
            raise ValueError("course.loop is flown round one gate: course.num_gates=1, course.random_num_gates=false")
        self.laps = int(self.cc.get("laps", 1)) if self.circuit or self.loop else 1
        # keep: what stands round a loop as measured from the gate's centre, in its frame [front, back, left, right]: beyond it is a collision
        k = self.cc.get("keep")
        self.keep = None if not k or not (self.loop or self.pair) else jnp.array([[-k[0], -k[2]], [k[1], k[3]]], jnp.float32)
        # height_law (kz, kvz): the climb-rate stick comes from the estimated height as in flight (deploy.height_stick)
        self.height_law = cfg["action"].get("height_law") if self.guide else None
        self.lane = cfg["action"].get("lane") if self.loop else None       # as runner.GatePhase flies: the roll keeps the middle in the opening
        # stop_time > 0: after the last gate the episode goes on for this long; the vehicle has to stop (reward.stop
        # on |v|^2) without hitting anything, and only then is it a success (not on circuits)
        self.stop_time = 0.0 if self.circuit else float(self.cc.get("stop_time", 0.0))
        # hand_over > 0: the policy's job ends this far behind the last gate, where the flight tool gives the vehicle
        # back to its own position hold; there is no stopping phase then
        self.hand_over = float(self.cc.get("hand_over", 0.0))
        self.stop_beyond = float(self.cc.get("stop_beyond", 0.0))
        self.max_hover_duty = float(self.rc.get("max_hover_duty") or 0.0)
        self.n_panels = int(self.cc.get("wall_panels", 0))
        imgs = load_wall_images(self.cc.get("wall_images", []))
        # (texels, sizes) for render.render_rays(images=...), or None; the widths [m] for the domain
        self.wall_images = None if imgs is None else imgs[:2]
        self._decal_width = None if imgs is None else imgs[2]
        # course.background: a baked background (background.py, .npz; relative paths from sim/) that replaces the
        # room's walls, floor and ceiling in the images; the room box still bounds the flight
        bgp = self.cc.get("background")
        self.background = None
        self.n_bg = 1
        if bgp:
            from . import background as BG
            paths = [bgp] if isinstance(bgp, str) else list(bgp)      # a list: one drawn per episode (bg_index)
            paths = [Path(q) if Path(q).is_absolute() else Path(__file__).resolve().parents[1] / q for q in paths]
            bgs = [BG.load(q)[0] for q in paths]
            self.background = bgs[0] if len(bgs) == 1 else BG.stack(bgs)
            self.n_bg = len(bgs)
        self.max_steps = int(round((self.cc["episode_time"] * self.cc["num_gates"] * self.laps + self.stop_time)
                                   / t["action_period"]))

    def neutral(self, dom):
        """The first stick that keeps the height: the hover throttle, or level flight in guidance."""
        return jnp.full_like(dom.hover_thr, 0.5) if self.guide else dom.hover_thr

    # ------------------------------------------------------------------------------------------ domain
    def nominal_domain(self):
        t, cam = self.cfg["timing"], self.cfg["camera"]
        vp = self.vp0
        return Domain(
            vp=vp, control_delay_ticks=jnp.asarray(int(round(t["control_delay"] / self.ctrl_dt))),
            motor_delay_ticks=jnp.asarray(int(round(self.cfg["vehicle"]["motor"]["transport_delay"] / self.ctrl_dt))),
            cam_latency=jnp.asarray(t["camera_latency"], jnp.float32),
            cam_jitter=jnp.asarray(t["camera_latency_jitter"], jnp.float32),
            frame_drop=jnp.asarray(t["frame_drop"], jnp.float32), cam_phase=jnp.asarray(0.0, jnp.float32),
            cam_pitch=jnp.asarray(np.radians(cam["pitch_deg"]), jnp.float32), cam_roll=jnp.asarray(0.0, jnp.float32),
            cam_pos=jnp.asarray(self.cfg["vehicle"]["camera"]["position"], jnp.float32),
            fov_scale=jnp.asarray(1.0, jnp.float32), exposure=jnp.asarray(t["exposure"], jnp.float32),
            brightness=jnp.asarray(1.0, jnp.float32), contrast=jnp.asarray(1.0, jnp.float32),
            noise_std=jnp.asarray(0.01, jnp.float32), hover_thr=V.hover_throttle(vp), **self._nominal_colours(),
            **self._sample_walls(jax.random.PRNGKey(0)))

    def _sample_walls(self, key):
        """Wall panels and image decals (Domain.panel_*, decal_*), from fold_in(key, 4321) and fold_in(key, 4322)
        so that the other domain draws do not depend on them. Without panels or images the arrays are empty."""
        X, Y, Z = (float(v) for v in self.cc["room"])
        L = jnp.array([Y, X, Y, X])                       # wall lengths by wall index
        P = self.n_panels
        out = dict(panel_rect=jnp.zeros((4, P, 4), jnp.float32), panel_rgb=jnp.zeros((4, P, 3), jnp.float32),
                   panel_kind=jnp.zeros((4, P), jnp.int32), decal_wall=jnp.zeros((0,), jnp.int32),
                   decal_rect=jnp.zeros((0, 4), jnp.float32))
        if P > 0:
            def panel(k, length):
                k = jax.random.split(k, 12)
                u = lambda i, lo, hi, shape=(): jax.random.uniform(k[i], shape, minval=lo, maxval=hi)  # noqa: E731
                kind = jax.random.choice(k[0], 3, p=jnp.asarray(PANEL_KIND_P))
                # window: large, from near the floor or a sill to near the ceiling
                win = (u(1, 0.6, 1.6), u(2, 0.05, 0.9), u(3, 1.7, 2.2))
                # curtain: floor length
                cur = (u(1, 0.4, 1.4), u(2, 0.0, 0.25), u(3, 1.8, 2.3))
                # poster / TV
                pb = u(2, 0.4, 1.3)
                pos = (u(1, 0.3, 1.1), pb, pb + u(3, 0.3, 0.9))
                w, bot, top = (jnp.select([kind == 0, kind == 1], [a, b], c) for a, b, c in zip(win, cur, pos))
                top = jnp.minimum(top, Z - 0.02)
                bot = jnp.minimum(bot, top - 0.1)
                w = jnp.minimum(w, length - 0.1)
                c = u(4, -1.0, 1.0) * (length - w) / 2
                rect = jnp.stack([c - w / 2, c + w / 2, -top, -bot])
                wrgb = u(5, 0.15, 0.35) * jnp.array([0.92, 1.0, 0.95])            # dark grey-green glass at night
                crgb = u(6, 0.75, 0.9) * jnp.array([1.0, 0.96, 0.88])              # light warm fabric
                plain = u(7, 0.05, 0.95, (3,))
                sat = u(8, 0.0, 0.25, (3,)).at[jax.random.randint(k[9], (), 0, 3)].set(u(10, 0.75, 1.0))
                prgb = jnp.where(jax.random.bernoulli(k[11], 0.4), sat, plain)
                rgb = jnp.select([kind == 0, kind == 1], [wrgb, crgb], prgb)
                return rect, rgb, kind.astype(jnp.int32)
            keys = jax.random.split(jax.random.fold_in(key, 4321), 4 * P).reshape(4, P, -1)
            rect, rgb, kind = jax.vmap(jax.vmap(panel, (0, None)))(keys, L)
            out.update(panel_rect=rect, panel_rgb=rgb, panel_kind=kind)
        if self.wall_images is not None:
            hw = np.asarray(self.wall_images[1])
            N = hw.shape[0]
            k = jax.random.split(jax.random.fold_in(key, 4322), 3)
            wall = jax.random.randint(k[0], (N,), 0, 4)
            w = jnp.asarray(self._decal_width)
            h = w * hw[:, 0] / hw[:, 1]
            c = jax.random.uniform(k[1], (N,), minval=-1.0, maxval=1.0) * jnp.maximum(L[wall] - w, 0.0) / 2
            zc = -jax.random.uniform(k[2], (N,), minval=1.2, maxval=1.7)
            out.update(decal_wall=wall.astype(jnp.int32),
                       decal_rect=jnp.stack([c - w / 2, c + w / 2, zc - h / 2, zc + h / 2], 1).astype(jnp.float32))
        return out

    def _nominal_colours(self):
        cc = self.cc
        f = lambda key, default: jnp.asarray(cc.get(key, default), jnp.float32)  # noqa: E731
        return dict(gate_rgb=f("gate_rgb", [1.0, 0.42, 0.08]), post_rgb=f("post_rgb", [0.25, 0.25, 0.27]),
                    table_rgb=f("table_rgb", [0.30, 0.20, 0.14]),
                    floor_rgb=f("floor_rgb", [[0.52, 0.40, 0.28], [0.40, 0.30, 0.21]]),
                    wall_rgb=f("wall_rgb", [[0.70, 0.74, 0.80], [0.80, 0.76, 0.66], [0.66, 0.78, 0.70], [0.82, 0.72, 0.74]]),
                    ceil_rgb=f("ceil_rgb", [0.86, 0.86, 0.84]),
                    floor_planks=jnp.asarray(1.0 if cc.get("floor_pattern", "checker") == "planks" else 0.0, jnp.float32),
                    wb=jnp.ones(3, jnp.float32), use_bg=jnp.asarray(1.0, jnp.float32),
                    bg_index=jnp.asarray(0, jnp.int32))

    def _sample_colours(self, key, nd):
        """Surface colours and white balance (randomize: colour_jitter, colour_tint, white_balance, floor_planks_prob, background_prob;
        all 0 by default). Drawn from their own key so that the other domain values are the same as without them."""
        r = self.rc
        k = iter(jax.random.split(key, 12))
        c = r.get("colour_jitter", 0.0)     # brightness of a surface, +- (all channels together)
        t = r.get("colour_tint", 0.0)       # tint of a surface, +- per channel
        w = r.get("white_balance", 0.0)

        def g(shape):          # shape (..., 3) or (..., 1); one brightness for the channels of a surface
            kb, kt = jax.random.split(next(k))
            lum = jax.random.uniform(kb, shape[:-1] + (1,), minval=1 - c, maxval=1 + c)
            return lum * jax.random.uniform(kt, shape, minval=1 - t, maxval=1 + t)
        p = r.get("floor_planks_prob", None)
        planks = nd.floor_planks if p is None else jax.random.bernoulli(next(k), p).astype(jnp.float32)
        wbk, bgk = next(k), next(k)
        pb = r.get("background_prob", None)     # chance that an episode has the baked background (else the plain room)
        use_bg = nd.use_bg if pb is None else jax.random.bernoulli(bgk, pb).astype(jnp.float32)
        top = nd.table_rgb
        pp = (r.get("stand") or {}).get("palette_prob", 0.0)       # any furniture's colour for the stand's top
        if pp > 0:
            kp = jax.random.split(jax.random.fold_in(key, 557), 2)
            pal = jnp.asarray(C.CLUTTER_PALETTE)
            top = jnp.where(jax.random.bernoulli(kp[0], pp), pal[jax.random.randint(kp[1], (), 0, pal.shape[0])], top)
        return dict(gate_rgb=nd.gate_rgb * g((3,)), post_rgb=nd.post_rgb * g((3,)), table_rgb=top * g((3,)),
                    floor_rgb=nd.floor_rgb * g((1, 3)) * (1 + 0.3 * (g((2, 1)) - 1)), wall_rgb=nd.wall_rgb * g((4, 3)),
                    ceil_rgb=nd.ceil_rgb * g((3,)), floor_planks=planks,
                    wb=jax.random.uniform(wbk, (3,), minval=1 - w, maxval=1 + w), use_bg=use_bg,
                    bg_index=jax.random.randint(jax.random.fold_in(bgk, 1), (), 0, self.n_bg).astype(jnp.int32))

    @_JitMethod
    def sample_domain(self, key):
        r = self.rc
        k = iter(jax.random.split(key, 32))
        u = lambda lo, hi, shape=(): jax.random.uniform(next(k), shape, minval=lo, maxval=hi)  # noqa: E731
        vp = self.vp0
        com0 = vp.com
        vp = vp.replace(
            mass=u(*r["mass"]),
            com=com0 + jnp.concatenate([u(-r["com_xy"], r["com_xy"], (2,)), u(-r["com_z"], r["com_z"], (1,))]),
            inertia=vp.inertia * u(*r["inertia_scale"], (3,)),
            eta=u(*r["thrust_efficiency"]),
            v_oc=u(*r["battery_voltage"]), r_int=u(*r["battery_resistance"]),
            j=vp.j * u(*r["motor_tau_scale"]),
            drag_xy=u(*r["drag_kxy"]), drag_z=u(*r["drag_kxy"]) * 0.5,
            gyro_noise=u(0.0, r["gyro_noise"]),
            att_bias=jnp.radians(u(-r["attitude_bias_deg"], r["attitude_bias_deg"], (2,))),
            # its own key, so that the draws above and below stay what they were before it was added
            yaw_bias=jax.random.uniform(jax.random.fold_in(key, 777), (), minval=-r["yaw_torque_bias"],
                                        maxval=r["yaw_torque_bias"]))
        nd = self.nominal_domain()
        return nd.replace(
            vp=vp,
            control_delay_ticks=jnp.round(u(*r["control_delay"]) / self.ctrl_dt).astype(jnp.int32),
            motor_delay_ticks=jnp.round(u(*r["motor_transport_delay"]) / self.ctrl_dt).astype(jnp.int32),
            cam_latency=u(*r["camera_latency"]), frame_drop=u(*r["frame_drop"]),
            cam_phase=u(0.0, 1.0 / self.fps),
            cam_pitch=jnp.radians(u(*r["camera_pitch_deg"])),
            cam_roll=jnp.radians(u(-r["camera_roll_deg"], r["camera_roll_deg"])),
            cam_pos=nd.cam_pos + u(-0.005, 0.005, (3,)),
            fov_scale=u(*r["fov_scale"]), exposure=u(*r["exposure"]), brightness=u(*r["brightness"]),
            contrast=u(*r["contrast"]), noise_std=u(*r["noise_std"]),
            hover_thr=V.hover_throttle(vp), **self._sample_colours(jax.random.fold_in(key, 1234), nd),
            **self._sample_walls(key))

    def _flyable_domain(self, key):
        """sample_domain, drawn again (up to 7 times) while the vehicle would need more than randomize.max_hover_duty
        just to hover."""
        if self.max_hover_duty <= 0:
            return self.sample_domain(key)
        doms = jax.vmap(self.sample_domain)(jnp.concatenate([key[None], jax.random.split(key, 7)]))
        duty = jax.vmap(lambda p: V.hover_duty(p, V.hover_voltage(p)))(doms.vp)
        ok = duty <= self.max_hover_duty
        i = jnp.where(ok.any(), jnp.argmax(ok), jnp.argmin(duty))
        return jax.tree.map(lambda x: x[i], doms)

    # ------------------------------------------------------------------------------------------ reset
    @_JitMethod
    def reset(self, key):
        kd, kc, ks = jax.random.split(key, 3)
        dom = self._flyable_domain(kd) if self.randomize else self.nominal_domain()
        crs = C.sample(kc, self.cc, self.randomize, self.rc)
        vp = dom.vp
        q = V.euler_to_quat(0.0, 0.0, crs.start_yaw)
        v_h = V.hover_voltage(vp)
        d_h = V.hover_duty(vp, v_h)
        w_h = V.steady_omega(vp, d_h, v_h)
        body = V.Body(crs.start_pos, jnp.zeros(3), q, jnp.zeros(3), jnp.full(4, w_h))
        hover = jnp.array([self.neutral(dom), 0.0, 0.0, 0.0])
        pose = jnp.concatenate([crs.start_pos, q])
        d0 = jnp.linalg.norm(crs.pos[0] - crs.start_pos) if not self.pair else self.pair_dist(C.gate_rot(crs.yaw[0]).T @ (crs.start_pos - crs.pos[0]))
        # the vehicle was hovering before the episode: the rate loops' integrators already hold the torque that
        # the centre-of-mass offset needs (thrust mg/4 at each rotor, about the CoM), and the yaw rate loop's the
        # torque that cancels the constant yaw torque
        f = jnp.array([0.0, 0.0, -vp.mass * V.G / 4])
        tau = jnp.sum(jnp.cross(V.rotor_positions(vp) - vp.com, jnp.tile(f, (4, 1))), axis=0)
        fw = V.fw_init(crs.start_yaw)
        fw = fw.replace(pid=fw.pid.replace(integral=fw.pid.integral.at[2:4].set(-tau[:2]).at[4].set(-vp.yaw_bias)))
        return EnvState(
            body=body, fw=fw, tick=jnp.asarray(0), stick_ring=jnp.tile(hover, (STICK_RING, 1)),
            duty_ring=jnp.full((DUTY_RING, 4), d_h), pose_ring=jnp.tile(pose, (POSE_RING, 1)),
            gate=jnp.asarray(0), prev_action=hover, act_hist=jnp.tile(hover, (self.H, 1)), prev_dist=d0,
            done=jnp.asarray(False), outcome=jnp.asarray(0), gate_err=jnp.full(crs.pos.shape[0], jnp.nan),
            pass_time=jnp.asarray(jnp.nan), vbat=v_h, vbat_fw=v_h, key=ks, domain=dom, course=crs,
            blind=jnp.zeros(()), est=self._first_estimate_error(jax.random.fold_in(ks, 888)))

    # ------------------------------------------------------------------------------------------ estimated state
    def _first_estimate_error(self, key):
        """Errors of the position estimate (gate_filter.py) at the start of an episode (cfg['estimator']; zero when
        not randomised): a constant bias, a slow wander, and errors of the velocity and the heading."""
        ec = self.cfg.get("estimator", {})
        if not self.randomize or not ec:
            return jnp.zeros(10)
        k = jax.random.split(key, 4)
        return jnp.concatenate([jax.random.uniform(k[0], (3,), minval=-1.0, maxval=1.0) * ec["bias"],
                                jax.random.normal(k[1], (3,)) * ec["wander"], jax.random.normal(k[2], (3,)) * ec["velocity"],
                                jax.random.normal(k[3], (1,)) * jnp.radians(ec["yaw_deg"])])

    def _out_of_view(self, s):
        """True while the gate's corners give no position: too near in front of it, or (in a loop) the camera looks
        elsewhere, or it is seen edge-on."""
        ec = self.cfg.get("estimator", {})
        if self.pair:                                 # the filter knows both gates: four corners of one of them, not edge-on
            return ~jnp.any(jax.vmap(lambda g: self._places(s, g))(jnp.arange(2)))
        g = self._gate_index(s.gate, s.course)
        Rg = C.gate_rot(s.course.yaw[g])
        x = (Rg.T @ (s.body.pos - s.course.pos[g]))[0]
        coast = x > -ec["coast_from"]
        if self.loop and ec.get("min_corners"):       # counted in the picture itself: near, far, behind or beside alike
            coast = self.corners_in_view(s) < ec["min_corners"]
            if ec.get("edge_deg"):
                to = (s.course.pos[g] - s.body.pos)[:2]
                coast = coast | (jnp.abs(to @ Rg[:2, 0]) < jnp.cos(jnp.radians(ec["edge_deg"])) * jnp.linalg.norm(to))
            if ec.get("background"):                  # a map of the room places it too, but for stretches that fail
                n = max(1, round(ec.get("background_gap", 0.3) / (self.n_ctrl * self.ctrl_dt)))
                u = jax.random.uniform(jax.random.fold_in(jax.random.fold_in(s.key, 4242), s.tick // n))
                coast = coast & (u < ec.get("background_miss", 0.1))
            return coast
        if self.loop:                                 # nor is there a position while the camera looks elsewhere
            to = s.course.pos[g] - s.body.pos
            axis = V.quat_to_rot(s.body.quat) @ self.cam_axis_body(s.domain)
            if ec.get("rear_from"):                   # from this far behind the gate its corners can be seen again
                coast = coast & (x < ec["rear_from"])
            coast = coast | (axis @ to < jnp.cos(jnp.radians(ec["see_deg"])) * jnp.linalg.norm(to))
            if ec.get("edge_deg"):                    # nearly edge-on the frame hides its own corners and the rest are a few pixels apart
                normal = C.gate_rot(s.course.yaw[g])[:2, 0]
                coast = coast | (jnp.abs(to[:2] @ normal) < jnp.cos(jnp.radians(ec["edge_deg"])) * jnp.linalg.norm(to[:2]))
        return coast

    def _places(self, s, g):
        """Whether gate g alone gives the vehicle's place: enough of its corners in the picture, and not edge-on."""
        ec = self.cfg["estimator"]
        to = (s.course.pos[g] - s.body.pos)[:2]
        face = jnp.abs(to @ C.gate_rot(s.course.yaw[g])[:2, 0]) >= jnp.cos(jnp.radians(ec["edge_deg"])) * jnp.linalg.norm(to)
        return face & (self.corners_in_view(s, g=g) >= ec["min_corners"])

    def corners_in_view(self, s, margin=8.0, g=None):
        """How many of the eight corners of the gate to fly to (or of gate g) are inside the camera's picture (pinhole, `margin` pixels from its
        edge, at least 5 cm in front of the lens)."""
        cam, g = self.cfg["camera"], self._gate_index(s.gate, s.course) if g is None else g
        P = s.course.pos[g] + self._corners @ C.gate_rot(s.course.yaw[g]).T
        Rc = V.quat_to_rot(s.body.quat) @ self.cam_rot_body(s.domain)
        c = (P - s.body.pos) @ Rc
        z = jnp.maximum(c[:, 2], 1e-3)
        u, v = cam["fx"] * c[:, 0] / z + cam["cx"], cam["fy"] * c[:, 1] / z + cam["cy"]
        ok = (c[:, 2] > 0.05) & (u > margin) & (u < cam["width"] - margin) & (v > margin) & (v < cam["height"] - margin)
        return jnp.sum(ok)

    def next_blind(self, s):
        """One policy step on: for how long the gate has been out of view [s]; 0 while it is seen."""
        if not self.cfg.get("estimator"):
            return s.blind
        return jnp.where(self._out_of_view(s), s.blind + self.n_ctrl * self.ctrl_dt, 0.0)

    @_JitMethod
    def next_estimate_error(self, s, salt=0):
        """One policy step on. Far from the gate its corners hold the error at its usual size. Nearer than
        coast_from they are out of view, and the position error grows with the velocity error."""
        ec = self.cfg.get("estimator", {})
        if not self.randomize or not ec:
            return s.est
        dt = self.n_ctrl * self.ctrl_dt
        k = jax.random.split(jax.random.fold_in(jax.random.fold_in(s.key, 889 + salt), s.tick), 3)
        g = self._gate_index(s.gate, s.course)
        Rg = C.gate_rot(s.course.yaw[g])
        coast = self._out_of_view(s)
        f = jnp.exp(-dt / ec["wander_time"])
        q = jnp.sqrt(1 - f * f)
        e = s.est
        wander = jnp.where(coast, e[3:6] + e[6:9] * dt, f * e[3:6] + q * ec["wander"] * jax.random.normal(k[0], (3,)))
        if self.loop and ec.get("ahead"):             # close to the gate the few corners left are found badly, and it thinks itself through early
            r = Rg.T @ (s.body.pos - s.course.pos[g])
            way = jax.random.uniform(jax.random.fold_in(jax.random.fold_in(s.key, 977), s.gate), (2,), minval=-1.0, maxval=1.0)
            lo, hi, side = ec["ahead"]
            rate = jnp.array([lo + (hi - lo) * 0.5 * (way[0] + 1.0), side * way[1], 0.0]) / 0.5
            there = (r[0] > -ec["coast_from"]) & (r[0] < 0.1) & (jnp.abs(r[1]) < 0.35) & ((Rg.T @ s.body.vel)[0] > 0)
            wander = wander + jnp.where(there, rate * dt, 0.0)
        # without the corners the velocity is the optical flow's alone, whose errors last: the position runs away
        fv = jnp.where(coast, jnp.exp(-dt / ec.get("coast_time", ec["wander_time"])), f)
        vel = fv * e[6:9] + jnp.sqrt(1 - fv * fv) * jnp.where(coast, ec.get("coast_velocity", 1.5 * ec["velocity"]), ec["velocity"]) * jax.random.normal(k[1], (3,))
        yaw = f * e[9:] + q * jnp.radians(ec["yaw_deg"]) * jax.random.normal(k[2], (1,))
        return jnp.concatenate([e[:3], wander, vel, yaw])

    @_JitMethod
    def state_obs(self, s):
        """What a policy can know in flight: the estimated position and velocity in the gate frame, the vehicle's
        attitude (roll and pitch its own, with their bias; heading estimated) and rates, and its last sticks with the
        throttle relative to the hover throttle measured before the policy starts. The same layout and size as
        privileged_obs, so that a teacher's weights can start it; what is not known holds a fixed value."""
        crs = s.course
        g = self._gate_index(s.gate, crs)
        g2 = self._gate_index(jnp.minimum(s.gate + 1, crs.num * self.laps - 1), crs)
        Rg = C.gate_rot(crs.yaw[g])
        rel = Rg.T @ (s.body.pos - crs.pos[g]) + s.est[:3] + s.est[3:6]
        vel = Rg.T @ s.body.vel + s.est[6:9]
        e = V.quat_to_euler(s.body.quat)
        q = V.euler_to_quat(e[0] + s.domain.vp.att_bias[0], e[1] + s.domain.vp.att_bias[1], e[2] - crs.yaw[g] + s.est[9])
        nxt = Rg.T @ (crs.pos[g2] - crs.pos[g])
        dyaw = crs.yaw[g2] - crs.yaw[g]
        last = (s.gate >= crs.num * self.laps - 1).astype(jnp.float32)
        last = jnp.ones(()) if self.loop or self.pair else last          # every lap of a loop is flown alike, as a single gate
        if self.pair:                                                    # and turned about, one leg of a pair is the other
            nxt, dyaw = jnp.zeros(3), 0.0
        o = self.assemble_state_obs(rel, vel, V.quat_to_rot(q), s.body.omega, crs.pos[g][2],
                                    s.act_hist.at[:, 0].add(self.STATE_HOVER - self.neutral(s.domain)), nxt, dyaw, last)
        if self.cfg.get("estimator", {}).get("tell_blind"):          # in a slot that held a constant 0
            o = o.at[-2].set(jnp.minimum(s.blind, 2.0) * 0.5)
        if self.cfg.get("estimator", {}).get("tell_hover"):          # measured before the policy starts
            o = o.at[-4].set(s.domain.hover_thr - 0.55)
        return o

    @staticmethod
    def assemble_state_obs(rel, vel, R, omega, gate_z, act_hist, nxt=(0.0, 0.0, 0.0), dyaw=0.0, last=1.0):
        """Shared with the flight tool. rel, vel (3,) and R (body -> gate) in the gate frame; gate_z: world z of the
        gate's centre (negative); act_hist (H, 4) sticks, newest first, the throttle as STATE_HOVER + offset."""
        acts = jnp.concatenate([jnp.asarray(act_hist)[:, :1] * 2.0 - 1.0, jnp.asarray(act_hist)[:, 1:]], 1)
        known = jnp.array([Env.STATE_HOVER - 0.55, 0.15, 0.0, -0.1])        # privileged_obs: hover, delay, mass, thrust
        return jnp.concatenate([rel, vel, R[:, :2].reshape(-1), jnp.asarray(omega) * 0.2, jnp.asarray(nxt) * 0.5,
                                jnp.array([jnp.sin(dyaw), jnp.cos(dyaw), last, gate_z + rel[2]]), acts.reshape(-1), known])

    def state_action(self, a, s):
        """A state policy's action (its throttle around STATE_HOVER) -> the env's (absolute throttle)."""
        return a.at[..., 0].add(2.0 * (self.neutral(s.domain) - self.STATE_HOVER))

    # ------------------------------------------------------------------------------------------ actions
    @staticmethod
    def action_to_sticks(a):
        """Policy output in [-1, 1]^4 -> sticks as the firmware reads them: throttle [0, 1] = (a0 + 1) / 2,
        roll / pitch / yaw = a1..a3 in [-1, 1] (pitch +: nose up, firmware convention)."""
        a = jnp.clip(a, -1.0, 1.0)
        return jnp.concatenate([(a[:1] + 1.0) * 0.5, a[1:]])

    @staticmethod
    def sticks_to_action(s):
        return jnp.concatenate([s[:1] * 2.0 - 1.0, s[1:]])

    # ------------------------------------------------------------------------------------------ dynamics
    def _rough(self, s):
        """[rad/s2] body, [m/s2] world: what no model explains, at this tick (randomize.rough)."""
        key = lambda n, seconds: jax.random.fold_in(jax.random.fold_in(s.key, n), s.tick // max(int(round(seconds / self.ctrl_dt)), 1))  # noqa: E731
        turn = jax.random.normal(key(781, 0.01), (3,)) * jnp.asarray(self.rc["rough_turn"])
        lo, hi = self.rc["rough_lift"]
        down = jax.random.uniform(jax.random.fold_in(s.key, 783), (), minval=lo, maxval=hi) + self.rc["rough_climb"] * jax.random.normal(key(782, 0.1), ())
        return turn, jnp.array([0.0, 0.0, 1.0]) * down

    @_JitMethod
    def _tick(self, s, sticks):
        dom, vp = s.domain, s.domain.vp
        i = s.tick
        ring = s.stick_ring.at[i % STICK_RING].set(sticks)
        used = ring[(i - dom.control_delay_ticks) % STICK_RING]
        k = jax.random.fold_in(s.key, i)
        e = V.quat_to_euler(s.body.quat) + jnp.concatenate([vp.att_bias, jnp.zeros(1)])
        gyro = s.body.omega + vp.gyro_noise * jax.random.normal(k, (3,))
        vbat_fw = jnp.where(i % VBAT_TICKS == 0, s.vbat, s.vbat_fw)
        fw0, flown = s.fw, used
        if self.guide:
            ac, on = self.cfg["action"], float(self.randomize)
            wrong = jax.random.uniform(jax.random.fold_in(s.key, 777), (), minval=-1.0, maxval=1.0) * self.rc["hover_error"] * on
            slow = jax.random.normal(jax.random.fold_in(jax.random.fold_in(s.key, 778), i // 40), ()) * self.rc["climb_noise"] * on
            fw0, thr = V.climb_step(fw0, used[0], -s.body.vel[2] + slow, dom.hover_thr * (1.0 + wrong), self.ctrl_dt, ac["climb_kp"], ac["climb_ti"])
            flown = used.at[0].set(thr)
        fw, duty, _ = V.firmware_step(vp, fw0, flown, e, gyro, vbat_fw, self.ctrl_dt,
                                      priority=bool(self.cfg["action"].get("mixer_priority", False)))
        dring = s.duty_ring.at[i % DUTY_RING].set(duty)
        duty_m = dring[(i - dom.motor_delay_ticks) % DUTY_RING]
        b = s.body
        v = s.vbat
        for _ in range(self.n_sub):
            b, v = V.body_step(vp, b, duty_m, self.ctrl_dt / self.n_sub, v)
        if self.rough:
            turn, go = self._rough(s)
            b = b.replace(omega=b.omega + self.ctrl_dt * turn, vel=b.vel + self.ctrl_dt * go)
        pring = s.pose_ring.at[(i + 1) % POSE_RING].set(jnp.concatenate([b.pos, b.quat]))
        return s.replace(body=b, fw=fw, tick=i + 1, stick_ring=ring, duty_ring=dring, pose_ring=pring, vbat=v, vbat_fw=vbat_fw), used

    @_JitMethod
    def _collides(self, pos, crs):
        r = self.radius
        lo = jnp.array([-self.room[0] / 2, -self.room[1] / 2, -self.room[2]])
        hi = jnp.array([self.room[0] / 2, self.room[1] / 2, 0.0])
        wall = jnp.any(pos - r < lo) | jnp.any(pos + r > hi)

        def gate_hit(gp, gy):
            pl = C.gate_rot(gy).T @ (pos - gp)
            bx = C.boxes_for(C.episode_boxes(self.boxes, self.cc, crs.stand), gp[2])
            q = jnp.clip(pl, bx[:, 0], bx[:, 1])
            if crs.stand is not None:                         # the nearest point of a round top
                rho = jnp.linalg.norm(pl[:2])
                disc = jnp.concatenate([pl[:2] * jnp.minimum(1.0, crs.stand[1] / jnp.maximum(rho, 1e-6)), q[4, 2:]])
                q = q.at[4].set(jnp.where(crs.stand[0] > 0.5, disc, q[4]))
            return jnp.any(jnp.linalg.norm(pl - q, axis=1) < r)
        used = jnp.arange(crs.pos.shape[0]) < crs.num
        hits = jax.vmap(gate_hit)(crs.pos, crs.yaw) & used
        if crs.clutter is not None and crs.clutter.shape[0] > 0:      # boxes standing in the room
            q = jnp.clip(pos, crs.clutter[:, 0], crs.clutter[:, 1])
            wall = wall | jnp.any(jnp.linalg.norm(pos - q, axis=1) < r)
        if self.keep is not None:
            pl = (C.gate_rot(crs.yaw[0]).T @ (pos - crs.pos[0]))[:2]
            wall = wall | jnp.any(pl - r < self.keep[0]) | jnp.any(pl + r > self.keep[1])
        return wall | jnp.any(hits)

    def _gate_index(self, gate, crs):
        """Index of the gate that the pass counter `gate` aims at: on a circuit the counter runs on over the laps."""
        if self.circuit:
            return jnp.minimum(gate, crs.num * self.laps - 1) % crs.num
        return jnp.minimum(gate, crs.num - 1)

    def wrong_turn(self, p, yaw):
        """How far the vehicle looks away from the side it goes round, 0..1, in the opening and behind it: turning about by that side
        costs a whole turn a lap instead of none, but what lies on the other side is a wall 25 cm away. A vehicle that turned to it
        drifted there (the author's flights, 2026-12-28)."""
        here = (p[0] > -0.3) & (self.loop_side * p[1] < 0.6 * self.loop_radius)
        return here * jnp.clip((-self.loop_side * jnp.sin(yaw) - 0.25) / 0.5, 0.0, 1.0)

    def loop_dist(self, p, behind):
        """Distance still to fly to the gate's centre from p (gate frame) in a loop round one gate: straight on in front
        of the gate, past the point beside it from behind."""
        beside = jnp.array([0.0, self.loop_side * self.loop_radius, 0.0])
        return jnp.where(behind, jnp.linalg.norm(p - beside) + self.loop_radius, jnp.linalg.norm(p))

    PAIR_BY = (-0.5, 0.0, 0.0)          # [m] before a gate of a pair: the way to it from the other one leads past here

    def pair_dist(self, p):
        """Distance still to fly to the centre of a pair's next gate from p (its frame): straight on from in front of it, else round by
        PAIR_BY. Straight through the posts the way out of the other gate would lead away from it."""
        by = jnp.array(self.PAIR_BY)
        ahead = (p[0] < 0) & (jnp.abs(p[1]) < 0.1 - 0.6 * p[0])
        return jnp.where(ahead, jnp.linalg.norm(p), jnp.linalg.norm(p - by) + jnp.linalg.norm(by))

    def gate_index(self, s):
        return self._gate_index(s.gate, s.course)

    @_JitMethod
    def step(self, s, action):
        """One policy step. action in [-1, 1]^4. Returns (state, reward, done, info). Once done, the state is
        frozen (reward 0)."""
        sticks = self.action_to_sticks(action)
        if self.height_law:
            g = self._gate_index(s.gate, s.course)
            w, vw = s.body.pos[2] - s.course.pos[g][2] + s.est[2] + s.est[5], s.body.vel[2] + s.est[8]
            sticks = sticks.at[0].set(jnp.clip(0.5 + self.height_law[0] * w + self.height_law[1] * vw, 0.0, 1.0))
        if self.lane:
            Rg = C.gate_rot(s.course.yaw[self._gate_index(s.gate, s.course)])
            p = Rg.T @ (s.body.pos - s.course.pos[self._gate_index(s.gate, s.course)]) + s.est[:3] + s.est[3:6]
            v = Rg.T @ s.body.vel + s.est[6:9]
            inside = (p[0] > self.lane[0]) & (p[0] < self.lane[1]) & (v[0] > 0) & (jnp.max(jnp.abs(p[1:3])) < 0.35)
            sticks = sticks.at[1].set(jnp.where(inside, jnp.clip(jnp.arctan2(-7.0 * p[1] - 5.0 * v[1], 9.81), -0.30, 0.30) / jnp.radians(30.0), sticks[1]))
        if self.push_rate > 0:
            k = jax.random.split(jax.random.fold_in(jax.random.fold_in(s.key, 779), s.tick), 2)
            now = jax.random.uniform(k[0], ()) < self.push_rate * self.n_ctrl * self.ctrl_dt
            dv = jax.random.normal(k[1], (3,)) * jnp.asarray(self.rc["push"])
            s = s.replace(body=s.body.replace(vel=s.body.vel + jnp.where(now & ~s.done, dv, 0.0)))
        s0 = s

        def body(c, _):
            c, used = self._tick(c, sticks)
            return c, used
        s1, used_seq = jax.lax.scan(body, s, None, length=self.n_ctrl)
        crs = s1.course
        g = self._gate_index(s1.gate, crs)
        gp, gy = crs.pos[g], crs.yaw[g]
        Rg = C.gate_rot(gy)
        p0 = Rg.T @ (s0.body.pos - gp)
        p1 = Rg.T @ (s1.body.pos - gp)
        crossed_fwd = (p0[0] < 0) & (p1[0] >= 0)
        crossed_back = (p0[0] >= 0) & (p1[0] < 0)
        f = jnp.clip(-p0[0] / jnp.maximum(p1[0] - p0[0], 1e-6), 0.0, 1.0)
        pc = p0 + f * (p1 - p0)
        inside = (jnp.abs(pc[1]) < self.half) & (jnp.abs(pc[2]) < self.half)
        passed = crossed_fwd & inside
        missed = (crossed_fwd & ~inside & (jnp.abs(pc[1]) < 1.5) & (jnp.abs(pc[2]) < 1.5)) | \
                 (crossed_back & inside)
        if self.loop:                                 # the way back in front of the gate: beside it, on the asked side
            missed = missed | (crossed_back & (self.loop_side * pc[1] < self.half))
        err = jnp.sqrt(pc[1] ** 2 + pc[2] ** 2)
        gate_err = jnp.where(passed, s1.gate_err.at[g].set(err), s1.gate_err)
        gate = s1.gate + passed.astype(jnp.int32)
        through = gate >= crs.num * self.laps          # all gates passed
        t_now = s1.tick * self.ctrl_dt
        pass_time = jnp.where(through & (s1.gate < crs.num * self.laps) & ~s0.done, t_now, s1.pass_time)
        collided = self._collides(s1.body.pos, crs)
        e = V.quat_to_euler(s1.body.quat)
        flipped = (jnp.abs(e[0]) > 1.4) | (jnp.abs(e[1]) > 1.4)
        if self.hand_over > 0:
            success = through & (p1[0] >= self.hand_over) & ~collided & ~flipped
        elif self.stop_time > 0:
            success = through & (t_now >= pass_time + self.stop_time - 1e-6) & ~collided & ~flipped
        else:
            success = through
        stopping = through & ~success & (self.hand_over <= 0)                  # after the last gate, before the stop time is up
        timeout = t_now >= self.cc["episode_time"] * crs.num * self.laps + self.stop_time - 1e-6
        outcome = jnp.select([success, collided, missed, flipped, timeout], [1, 2, 3, 4, 5], 0)
        done = outcome > 0
        # reward
        gn = self._gate_index(gate, crs)
        # through the last gate the goal moves on to a point behind it (course.stop_beyond): with the gate itself as
        # the goal the best place to stop is inside the opening, where the frame is one drift away
        goal = crs.pos[gn] + jnp.where(through, self.stop_beyond, 0.0) * C.gate_rot(crs.yaw[gn])[:, 0]
        dist = jnp.linalg.norm(goal - s1.body.pos)
        prev_d = jnp.where(passed, jnp.linalg.norm(goal - s0.body.pos), s0.prev_dist)
        if self.loop:                                 # between two passes the goal is the gate again, by the way round
            dist = jnp.where(through, dist, self.loop_dist(p1, (p1[0] >= 0) | missed))
            prev_d = jnp.where(passed & ~through, self.loop_dist(p0, True), prev_d)
        if self.pair:
            Rn = C.gate_rot(crs.yaw[gn])
            dist = jnp.where(through, dist, self.pair_dist(Rn.T @ (s1.body.pos - crs.pos[gn])))
            prev_d = jnp.where(passed & ~through, self.pair_dist(Rn.T @ (s0.body.pos - crs.pos[gn])), prev_d)
        rw = self.rw
        R = V.quat_to_rot(s1.body.quat)
        axis = R @ self.cam_axis_body(s1.domain)
        to_gate = crs.pos[gn] - s1.body.pos
        cosang = axis @ to_gate / (jnp.linalg.norm(to_gate) + 1e-6)
        hover = jnp.array([self.neutral(s1.domain), 0.0, 0.0, 0.0])
        lat = jnp.linalg.norm(p1[1:])                 # off the gate's axis, close in front of it: a path along the frame
        cone = (jnp.where((p1[0] < 0) & (p1[0] > -rw.get("cone_len", 0.6)) & (lat < rw.get("cone_wide", 0.5)) & ~through,
                          jnp.clip((lat / (0.15 - p1[0])) ** 2, 0.0, 1.0), 0.0) if rw.get("cone", 0.0) else 0.0)
        r = (rw["progress"] * (prev_d - dist)
             + rw["gate_pass"] * passed * (1.0 - err / self.half)
             - rw["crash"] * ((outcome >= 2) & (outcome <= 4))
             + rw["perception"] * cosang
             - rw["action"] * jnp.sum((sticks - hover) ** 2)
             - rw["action_rate"] * jnp.sum((sticks - s0.prev_action) ** 2)
             - rw["body_rate"] * jnp.sum(s1.body.omega ** 2)
             - rw["speed"] * jnp.maximum(jnp.linalg.norm(s1.body.vel) - rw["speed_limit"], 0.0) ** 2
             - rw.get("stop", 0.0) * stopping * jnp.sum(s1.body.vel ** 2)
             - rw.get("time", 0.0) * ~through
             - rw.get("cone", 0.0) * cone
             - rw.get("sink", 0.0) * jnp.maximum(s1.body.vel[2] - rw.get("sink_from", 0.25), 0.0)
             - (rw.get("wrong_turn", 0.0) * self.wrong_turn(p1, e[2] - gy) if self.loop else 0.0)
             - (rw.get("swing", 0.0) * ~through * jnp.maximum(self.loop_side * p1[1] - rw.get("swing_from", 0.6), 0.0) if self.loop else 0.0)
             - (rw.get("reach", 0.0) * ~through * jnp.maximum(jnp.abs(p1[0]) - rw.get("reach_from", 0.6), 0.0) if self.pair else 0.0)      # how deep it turns
             + rw.get("pass_speed", 0.0) * passed * jnp.clip((Rg.T @ s1.body.vel)[0], 0.0, rw.get("pass_speed_cap", 0.4)))
        new = s1.replace(gate=gate, prev_action=sticks,
                         act_hist=jnp.concatenate([sticks[None], s1.act_hist[:-1]]), prev_dist=dist,
                         done=done, outcome=outcome, gate_err=gate_err, pass_time=pass_time)
        if self.pair:                                 # the next gate's frame is turned about: what the place is wrong by is not
            turn = jnp.where(passed, -1.0, 1.0)
            new = new.replace(est=new.est * jnp.array([turn, turn, 1.0, turn, turn, 1.0, turn, turn, 1.0, 1.0]))
        new = new.replace(est=self.next_estimate_error(new), blind=self.next_blind(new))
        new = jax.tree.map(lambda a, b: jnp.where(s0.done, a, b), s0, new)
        r = jnp.where(s0.done, 0.0, r)
        info = dict(passed=passed & ~s0.done, sticks_used=used_seq, outcome=new.outcome, cosang=cosang)
        return new, r, new.done, info

    # ------------------------------------------------------------------------------------------ camera
    @staticmethod
    def cam_axis_body(dom):
        """Optical axis in the body frame: body x tilted by cam_pitch (negative = down, i.e. +z FRD)."""
        return jnp.array([jnp.cos(dom.cam_pitch), 0.0, -jnp.sin(dom.cam_pitch)])

    @staticmethod
    def cam_rot_body(dom):
        """Camera (x right, y down, z forward) -> body FRD."""
        cp, sp = jnp.cos(dom.cam_pitch), jnp.sin(dom.cam_pitch)
        fwd = jnp.array([cp, 0.0, -sp])
        right0 = jnp.array([0.0, 1.0, 0.0])
        down0 = jnp.cross(fwd, right0)
        cr, sr = jnp.cos(dom.cam_roll), jnp.sin(dom.cam_roll)
        right = cr * right0 + sr * down0
        down = jnp.cross(fwd, right)
        return jnp.stack([right, down, fwd], axis=1)

    def frame_latency(self, s, k):
        kk = jax.random.fold_in(jax.random.fold_in(s.key, 7919), k)
        k1, k2 = jax.random.split(kk)
        lat = s.domain.cam_latency + s.domain.cam_jitter * jnp.abs(jax.random.normal(k1))
        dropped = jax.random.uniform(k2) < s.domain.frame_drop
        return lat, dropped

    @_JitMethod
    def frame_info(self, s):
        """The frame the policy sees now: latest-captured frame that has arrived. Returns dict with the frame
        index (-1 if none yet), capture time, arrival time, age at the policy (now - capture) and the
        pose ring offsets (ticks back from now) of the capture instant and of the exposure start."""
        dom = s.domain
        t = s.tick * self.ctrl_dt
        k_last = jnp.floor((t - dom.cam_phase) * self.fps).astype(jnp.int32)
        ks = k_last - jnp.arange(FRAME_CANDIDATES)
        tk = dom.cam_phase + ks / self.fps
        lat, dropped = jax.vmap(lambda k: self.frame_latency(s, k))(ks)
        ok = (ks >= 0) & ~dropped & (tk + lat <= t + 1e-9)
        j = jnp.argmax(ok)                 # first True = latest captured
        have = jnp.any(ok)
        k = jnp.where(have, ks[j], -1)
        cap = jnp.where(have, tk[j], 0.0)
        back = jnp.clip(jnp.round((t - cap) / self.ctrl_dt).astype(jnp.int32), 0, POSE_RING - 1)
        back_e = jnp.clip(back + jnp.round(dom.exposure / self.ctrl_dt).astype(jnp.int32), 0, POSE_RING - 1)
        return dict(k=k, capture=cap, arrival=jnp.where(have, tk[j] + lat[j], 0.0), age=t - cap,
                    back=back, back_exposure=back_e, have=have)

    def pose_back(self, s, back):
        """Pose (pos, quat) `back` ticks before now, from the ring (clipped to the episode start)."""
        b = jnp.minimum(back, s.tick)
        p = s.pose_ring[(s.tick - b) % POSE_RING]
        return p[:3], p[3:]

    # ------------------------------------------------------------------------------------------ observations
    @_JitMethod
    def privileged_obs(self, s):
        """Teacher observation: true state relative to the current gate (no delay), the next gate, the previous
        sticks, and the domain parameters a teacher may use (it is privileged)."""
        crs = s.course
        g = self._gate_index(s.gate, crs)
        g2 = self._gate_index(jnp.minimum(s.gate + 1, crs.num * self.laps - 1), crs)
        Rg = C.gate_rot(crs.yaw[g])
        rel = Rg.T @ (s.body.pos - crs.pos[g])
        vel = Rg.T @ s.body.vel
        Rb = V.quat_to_rot(s.body.quat)
        rot = (Rg.T @ Rb)[:, :2].reshape(-1)       # first two columns of the relative rotation
        nxt = Rg.T @ (crs.pos[g2] - crs.pos[g])
        dyaw = crs.yaw[g2] - crs.yaw[g]
        last = (s.gate >= crs.num * self.laps - 1).astype(jnp.float32)
        dom = s.domain
        priv = jnp.array([dom.hover_thr - 0.55, dom.control_delay_ticks * self.ctrl_dt * 10,
                          (dom.vp.mass - 0.04) * 50, dom.vp.eta - 1.0])
        h = s.body.pos[2]
        return jnp.concatenate([rel, vel, rot, s.body.omega * 0.2, nxt * 0.5, jnp.array([jnp.sin(dyaw),
                                jnp.cos(dyaw), last, h]),
                                self.sticks_to_action(s.act_hist.T).T.reshape(-1), priv])

    def priv_dim(self):
        return 3 + 3 + 6 + 3 + 3 + 4 + 4 * self.H + 4
