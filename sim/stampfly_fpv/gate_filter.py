"""Position and velocity of the vehicle relative to the gate: a Kalman filter on the gate's corners and the
vehicle's own telemetry. Nothing here is learned.

State (12): position of the vehicle's centre and velocity in the gate frame (gate_corners.py: u through the gate, v
right, w down), the heading of the take-off frame relative to the gate, the camera's mounting pitch and roll, the
scale of the vehicle's optical-flow velocity, and that velocity's slow error (2).

The last three are states because they were found to move: registered flight frames put the camera 16 deg below the
body axis on 2026-12-08 and 8 deg on 2026-12-25, and the flow velocity was about 0.7 of the real one.

Prediction uses the measured attitude (a tilted hovering vehicle accelerates by g tan(tilt)), so the filter coasts
when the corners are out of view, which they are close to the gate. A frame is applied at its capture time: the
filter lives at the newest frame's time, and state(t) carries it forward to t through the buffered telemetry.
"""
from collections import deque
import math
from typing import NamedTuple

import cv2
import numpy as np

from . import gate_corners as GC

G = 9.80665
PU, PV, PW, VU, VV, VW, PSI, MP, MR, K, BX, BY, AX, AY = range(14)
N = 14                       # AX, AY: [m/s2] forward, right: what its tilt is wrong by and the like. Learned with positions from a map only
_IDXN = np.arange(N)
_EYEN = np.eye(N)
_IDX6 = np.arange(6)
_EYE6_EPS = 1e-5 * np.eye(6)
_JCOLS = np.array([PU, PV, PW, PSI, MP, MR])
_J_EPS = np.zeros((7, 6))
_J_EPS[1:, :] = _EYE6_EPS
_RING_UNIT = ((0.0, 0.0),) + tuple((f * math.cos(a), f * math.sin(a)) for f in (0.5, 1.0) for a in (i * math.pi / 4 for i in range(8)))


def body_rot(roll, pitch, yaw):
    """Body FRD -> level frame (NED-like, w down)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


_AXES = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])     # camera (right, down, forward) -> FRD


def camera_rot(pitch, roll):
    """Camera (x right, y down, z forward) -> body FRD for a camera mounted at these angles (pitch < 0: down)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    return np.array([[sp * sr, sp * cr, cp],
                     [cr, -sr, 0.0],
                     [cp * sr, cp * cr, -sp]])


class State(NamedTuple):
    p: np.ndarray        # (3,) vehicle centre in the gate frame [m]
    v: np.ndarray        # (3,) [m/s]
    yaw: float           # heading relative to the gate's normal [rad]
    std: np.ndarray      # (12,) of the filter's states
    age: float           # [s] since the last frame that corrected the position
    pull: tuple = (0.0, 0.0)     # [m/s2] gate frame: what carries it beside what its tilt says


STEP = 0.07                  # [m] a range to the floor that changes by this much within STEP_WINDOW s: the floor changed
STEP_WINDOW, STEP_OVER, CLIMB_WRONG = 0.10, 0.08, 0.6     # [s] ... the change takes, the vehicle's climb rate is wrong for
SAME = 0.20                  # [m] near the gate's stand: a range that fits neither the floor nor its top this well is an edge
SAME_STEADY = 0.08           # [m] ... for a vehicle whose climb rate can be believed over edges
LIFTS = 0.04                # [s] the motors follow a new throttle
MAP_MOVED = 0.3             # [m] ... and has moved so far: from one place a wrong heading and a moved gate look the same
MAP_CHI2 = 16.0             # a position this unlikely (3 components: 0.1 %) is refused; what an accepted one leaves is < sqrt(this) sd
MOVED = 0.15                # [m] a gate farther than this from its place in the map has not been moved: the filter is wrong
MAP_SAME = 0.5              # [m] farther than this in front of the gate its corners say where the gate is in the map
MAP_FRESH = 3.0             # [s] ... nor moves for the stand's edge below or for a gate seen from its side:
BESIDE = 0.5                # ... |u| below so many |v|
MAP_KNOWS = 0.6             # [s] so long after a position from the map the filter does not doubt itself over corners
MAP_STRIDE = 0.08           # [m] ... nor lets one picture's corners take it farther than this at once
MAP_HEIGHT = 0.8            # [s] after a position from a map of the room the range to the floor does not correct the height: what lies
                            #   under the vehicle is not known everywhere, the camera's height is
TALL = 0.4                  # [m] over the edge of something this high (a bed) the range tells height and place across together:
SPOT, EDGE_NEAR = 0.10, 0.30     # [m] the sensor sees a spot, so the edge is a slope this wide (standard deviation); [m] and it is dealt with so near to it
EDGE_PLACE = 0.12           # [m] the place is no better known than this there, whatever the filter thinks
EDGE_CLIMB = 1.0            # [m/s] nor is the vehicle's own climb rate: it takes the slope for its own movement, or its movement for the slope
KNOWN = 0.08                 # [m] ... and a step that ends this near to a height known there ends on it
EDGE = 8.0                   # [px] nearer than this to the picture's edge a corner is as often a bar that the edge cuts off
NEW, NEW_TIME = 3.0, 0.3     # so many times the usual pixel error for so long [s] after such a spell: the first image may be wrong
REFUSED = 5                   # after so many images of which it could use next to nothing it doubts itself
AGAIN, AGAIN_N, AGAIN_SHARE, SHARE = 0.4, 3, 0.6, 0.35      # after this long [s] without a corner believe only an image of which so many, and this share, fit
EDGE_ON = 0.22                # and none at all while the gate is seen this much from the side (distance to its plane over distance beside it):
                             # three corners "found" there after 3 s without any put the vehicle 0.8 m wrong
CAREFUL_MOST = 0.60          # [m] corners of one picture do not move a careful filter farther at once
SURELY = 7                   # so many corners that fit one place, picture after picture, are the gate, however far from where it thinks it is
CAREFUL_JUMP = 0.15          # [m] ... for one that reckons well (careful): 2 to 3 cm off after 3 s without corners, in the simulator
CAREFUL_TURN = np.radians(15)     # ... or heading: the heading is the gyro's, and does not jump either
JUMP = 0.25                  # [m] more than this from one picture to the next, with the gate in view: that picture is wrong
K_RANGE = (0.75, 1.3)        # the flow's scale: a sensor that reads a third wrong is no sensor, and 1.7 was what one bad pass left behind
MARGIN = 40.0                # [px] a corner expected farther than this outside the 640x480 picture is not looked for
BLIND, DRIFT = 0.6, 0.15     # after so many seconds without a corner the position is worse by this much [m/sqrt(s)]: 0.7 m in the 8.4 s
                             # of a real flight that turned right round with the gate out of sight (2026-12-27 18:52)
# [m/s] how far one row of the vehicle's velocity is off, [m/s per root s] and what the tilt does not explain. Chosen on eleven real flights: the
# corners taken away for 0.5, 0.8, 1.2, 1.6 s, the place is then off by 7.5, 11, 11, 12 cm (median), with (0.15, 0.6) and no drag by 12, 15, 17, 21.
# On simulated paths (1.2, 0.2) looked best; without the drag that was off by 0.4 to 2.4 m on the real ones
FLOW_WITH_MAP = 0.8, 0.35
DRAG = 1.1                   # [1/s] of a real flight (2026-12-29 09:21), its path by camera and room map: acceleration = 1.14 tilt - 1.14 speed
PULL_SD, PULL_WALK = 0.35, 0.05    # [m/s2] a tilt wrong by 2 deg; [m/s2 per root s]
FLOW_SD, FLOW_TAU = 0.10, 3.0  # [m/s], [s] the slow error of the flow velocity: seen while the gate is in view, it is taken off after
MOUNT, MOUNT_SD = np.radians([-12.0, 0.0]), np.radians([6.0, 3.0])     # the camera's pitch and roll in the body, as six flights had them:
                             # -8 to -18 deg and -4 to +2 deg
# The stand under the gate, seen by the range sensor on the way through: the one thing in the last metre that says where the vehicle is.
# From 13 real passes over a stool 0.58 m high (2026-12-28): the range was 0.41 to 0.61 m over what lies in front, 0.08 to 0.38 m over the stool
# for 0.24 to 0.52 s, and nothing or 3 to 7 cm behind it in 8 of them. The vehicle's own height is no help: 0.3 m wrong after a bed's edge, it
# made the treadmill's hood a stool, and the vehicle turned into the post in front of the gate.
TOP_UNDER, TOP_RANGE = 0.14, 0.15   # [m] over the stand's top: what lies below is higher than its top less this, by the filter's height, and the
                             # range no longer than from the gate's middle to the top plus this
TOP_LATE = 0.06              # [m] behind the top's front edge the range first says so (cone, tilt, one telemetry row)
TOP_END = 0.02               # [m] and behind its back edge it stops saying so
SURE = 0.06                  # [m] within this of the filter's place everything is of one height: it is on it
TOP_END_SD = 0.10            # [m] ... how well its end tells it
TOP_SD, TOP_DOUBT = 0.04, 0.30      # [m] how well that tells the place, and how wrong the filter may be there, whatever it thinks
TOP_BELIEVE = 0.15           # [m/s] ... unless it is this near to what its tilt says: in a turn there the tilt alone was 0.2 m wrong in 0.5 s
TOP_AFTER, TOP_LONGEST = 0.30, 1.2  # [s] over it and this long after, the vehicle's own velocity is not believed (its tilt is): it read 1.3 m/s at 0.6 m/s
                             # over the gate's lower bar 12 cm below, and too little over what the stand stands on. At most so long in all
STRAY = 0.065                # [m] a range up to this, in flight, is no range
FLAT_MORE = 0.10             # [m] farther in front of the gate than what the stand stands on, the floor is the floor it started from
TROUBLE, RATE_OVER, RATE_ROWS, RATE_STEP = 3.0, 0.16, 6, 0.03   # so long [s] after a step or a gap in the ranges a careful filter takes the climb rate
                             # from the range itself, where it has changed evenly over so long [s]: so many rows, none by more than so much [m]
BARE = -1.2, 0.85, 0.85      # [m] a careful filter: u from, to, |v| up to. Beside the gate too the floor is bare: laps lead there. Not farther: a bed
LOCK_AFTER = 15              # pictures with seven corners or more: the camera's mounting angles are known, and they do not change in a flight
BEHIND, WAIT = 0.03, 0.6     # [s] telemetry older than this is late: until it comes the vehicle is where its orders take it. A picture waits for the
                             # telemetry of its time, but no longer than WAIT
HELD_UP = 0.15               # [s] the newest picture is older than this: what the vehicle has measured since counts without waiting for the next
OBEYS, TILTS = 0.03, 0.07    # [s] an order takes this long to work, and the attitude follows it with this time constant
REAR_FROM = 0.35       # [m] behind the gate its corners can be in view again


class GateFilter:
    def __init__(self, cfg, gate_height=None, pixel_std=4.0, gate_sigma=4.0, rear=True):
        cc = cfg["course"]
        self.cam, self.P = cfg["camera"], GC.corner_points(cc)
        # from behind the gate looks as from in front, so the network names its corners as seen from there; which side the vehicle is on
        # only the filter knows
        self.P_rear = self.P * np.array([-1.0, -1.0, 1.0])
        self.rear = rear
        self.off = np.asarray(cfg["vehicle"]["camera"]["position"], float)
        t = cc.get("table") or {}
        self.hgate = gate_height if gate_height is not None else (
            t["height"] + cc["gate_inner"] / 2 + cc["gate_border"] if cc.get("gate_stand") == "table" else cc["gate_height"])
        self.pixel_std, self.gate_sigma = pixel_std, gate_sigma
        self.beside = BESIDE
        # over a table that carries the gate the vehicle's downward sensor measures the table, and its height and
        # climb rate go wrong with it: within this distance of the gate's plane [m] the climb rate is not used, and the
        # range is either to the floor or to the table's top, whichever agrees with the height so far
        self.stand, self.top_height = None, float(t.get("height", 0.0))
        # what may lie under the vehicle near the gate: the floor, the stand's top, and what the stand itself stands on (a treadmill)
        self.known = (0.0, self.top_height) + ((float(t["stands_on"]),) if t.get("stands_on") else ())
        if cc.get("gate_stand") == "table":
            self.stand = tuple(t[k] + 0.12 if "shape" in t else t["top"] / 2 + 0.12 for k in ("front", "back", "side"))
        # its opening's lower edge, over which it flies too: 7 cm above the stool
        self.known += (self.hgate - cc["gate_inner"] / 2,) if self.stand is not None else ()
        # the vehicle tells a floor that changes from a movement of its own (firmware/app/floor_step.hpp from 2026-12-28 on): its climb
        # rate holds everywhere, so a range has to fit what the filter knows much better before it counts
        self.steady_climb = bool((cfg.get("estimator") or {}).get("steady_climb", False))
        # its velocity and its tilt believed as far as measured on real flights, and what the tilt is wrong by learned: with a map always, with
        # the gate's corners alone if asked for (it has not flown so). It is then to be told the orders with their lift
        self.careful = bool(cfg["estimator"].get("careful", False))
        self.heading_sure = np.radians(cfg["estimator"].get("heading_sure", 0.0))
        self.same = SAME_STEADY if self.steady_climb else SAME
        self.edges = (t["front"], t["back"], t["side"]) if self.stand is not None and "shape" in t and self.steady_climb else None
        # course.floor_boxes: what else lies on the floor, and where: [from, to (behind the gate's plane), from, to (to its right), height] each.
        # Over a treadmill's end the range is 0.2 m short; taken for the floor's, the vehicle was 0.2 m too low as the filter thought,
        # and was sent up into the gate's upper bar (the firmware in the simulator, 2026-12-28)
        self.boxes = [tuple(float(x) for x in b) for b in cc.get("floor_boxes") or ()]
        if not self.boxes and t.get("stands_on") and self.stand is not None:      # only its height is told: as far as the stand reaches
            self.boxes = [(-self.stand[0], self.stand[1], -self.stand[2], self.stand[2], float(t["stands_on"]))]
        self.bar = (cc["gate_depth"] / 2, cc["gate_inner"] / 2 + cc["gate_border"], self.hgate - cc["gate_inner"] / 2)      # the gate's lower one
        # in front of this the floor is flat and the one it started from: there the range is the height (stands_on_front: how far what the
        # stand stands on reaches in front of the gate)
        self.flat_from = None if self.stand is None else -(float(t.get("stands_on_front", self.stand[0])) + FLAT_MORE)
        self.mount_known = None          # the camera's mounting angles, once they are (kept when the filter starts again)
        self.go_on = False               # when lost: False: know nothing until it has started again; True (laps, already past the gate once):
                                         # keep the position, but hold it for so uncertain that the next images decide
        self.use_velocity = True         # False while the vehicle does not estimate it (in the hand, on the floor)
        self.reset()

    def top_at(self, u, v):
        """[m] of what the filter knows to lie at (u, v): the highest of the stand's top, the gate's lower bar and the boxes there."""
        top = 0.0
        for u0, u1, v0, v1, h in self.boxes:
            if u0 < u < u1 and v0 < v < v1 and h > top:
                top = h
        if self.stand is not None:
            on = math.hypot(u, v) < self.edges[0] if self.edges else self.over_stand(u, -0.12, v)
            if on and self.top_height > top:
                top = self.top_height
            if abs(u) < self.bar[0] and abs(v) < self.bar[1] and self.bar[2] > top:
                top = self.bar[2]
        return top

    def known_at(self, u, v, more=0.12):
        """The heights of what may be under a vehicle that the filter has at (u, v), give or take `more` m. Empty: nothing but the
        floor, anywhere near."""
        out = tuple(dict.fromkeys(self.top_at(u + a * more, v + b * more) for a, b in _RING_UNIT))
        return () if out == (0.0,) else out

    def over_stand(self, u, more=0.0, v=0.0):
        """Is the vehicle, u [m] behind the gate's plane and v to its right, over the gate's stand (or within `more`)?"""
        return self.stand is not None and -self.stand[0] - more < u < self.stand[1] + more and abs(v) < self.stand[2] + more

    def reset(self):
        self.x = self.C = self.t = None
        self.restarts = self.moved = self.doubts = 0
        self.tel = deque(maxlen=200)
        self.ranges = deque(maxlen=20)   # (t, range to the floor straight down, height, climbed) of the last telemetry rows
        self.downs, self.trouble = deque(maxlen=12), -np.inf     # (t, range straight down or None) of the last rows; when they last made no sense
        self.climbed = 0.0           # [m] since the start by its climb rate, where that is believed over edges
        self.floor = 0.0             # [m] height of what is under the vehicle above the floor it started from
        self.edge_t = -np.inf        # when the stand's front edge last told the position
        self.flat = None             # (when, height, climbed) last over the flat floor in front: there the range is the height
        self.wanted = []             # (when, corners, by how much) of them: only pictures that agree on where to are followed
        self.jumps = 0               # pictures in a row that would move it by a stride
        self.armed = True            # for the next pass: once in front of the stand, until its front edge has been seen
        self.top = dict(since=None, last=None, first=None, misses=0, ahead=0.0)      # over the stand's top by the range
        self.events = deque(maxlen=50)   # ("on" | "off", when, by how much [m] the stand's top moved the position)
        self.hold = None             # (from, to): the vehicle's own velocity is not believed; its tilt says how it flies on
        self.sharp, self.mounts = 0, []      # pictures with seven corners or more, and the mounting angles then
        self.locked = False          # the mounting angles
        self.stepped = -np.inf       # when the floor last changed its height
        self.ahead = None                # (x, C, t, the x it began from): since the last picture with what the vehicle measured, if none comes
        self.waiting = []                # pictures newer than the newest telemetry
        self.orders = deque(maxlen=150)  # (t, roll, pitch [rad], yaw rate [rad/s]) as sent
        self.starts = []
        self.elsewhere = 0           # images in a row that disagree with the filter
        self.last_fix = self.found_again = -np.inf
        self.map_until = -np.inf
        self.map_off, self.map_n, self.last_corners = np.zeros(3), 0, -np.inf
        self.apart, self.began, self.map_at, self.askew = -np.inf, None, None, 0
        self.map_times = deque(maxlen=50)   # when the pictures were taken that it had a position of
        self.last_map, self.no_map = -np.inf, []        # no_map: the differences refused since the last one taken
        self.went = deque(maxlen=100)       # (from, to, change of velocity by tilt and throttle): the way back to a late position
        self.fixes = deque(maxlen=400)      # (t, chi2, taken) of every position from the map, for the log
        self.refused = 0             # images in a row with four corners or more of which it could use less than half
        self.used = 0                # corners used in the last frame
        self.agree = deque(maxlen=20)    # share of the detected corners the filter could use, frame by frame

    @property
    def ready(self):
        return self.x is not None and bool(np.isfinite(self.x).all())

    @property
    def mount(self):
        return tuple(self.x[[MP, MR]])

    # ---------------------------------------------------------------------------------- inputs
    def telemetry(self, t, att, vel, height, tof=None):
        """att: roll, pitch, yaw [rad]; vel (3,): velocity in the take-off frame, z down [m/s] (the scale of its
        horizontal part, from optical flow, is estimated); height above the floor [m]. t: when the values were true,
        on the same clock as the frames. tof: the downward sensor's range [m]. With it the height is the range and what
        lies under the vehicle: a sudden change of the range is a step of the floor (a treadmill, a mattress), which the
        vehicle's own height and climb rate take for a movement."""
        if not np.isfinite([t, *att, *vel, height, 0.0 if tof is None else tof]).all():
            return                                                    # (no comparison further down would refuse it)
        trust_h, trust_climb, down = True, True, None
        if tof is not None:
            down = float(tof) * np.cos(att[0]) * np.cos(att[1])
            if self.steady_climb and self.tel:                        # its own movement is no step of the floor
                self.climbed -= float(vel[2]) * min(t - self.tel[-1][0], 0.1)
            before = [q for q in self.ranges if t - STEP_WINDOW - 1e-6 <= q[0]]
            if tof <= 0.0:
                trust_h = False                                       # no reading
            elif t < self.stepped + STEP_OVER:
                trust_h = False                                       # crossing the edge
            else:
                # its own height as the filter has it: the last ranges before an edge may be of the edge
                own = None if self.x is None or not self.steady_climb or not self.ranges else self.hgate - self.state(t).p[2]
                # no range for a while, and now one that does not fit: the floor changed meanwhile
                gap = own is not None and not before and abs(down + self.floor - own) > STEP
                if self.ranges and (self.ranges[-1][0] < self.stepped or gap):    # across it: the height has not jumped
                    # never below the floor it started from: off the stool in two steps once made a floor 43 cm deep, and the
                    # vehicle, too low by that much as it thought, climbed to 1.1 m behind the gate
                    was = self.ranges[-1][2] if own is None else own
                    self.floor = max(was - down, 0.0)
                    here = () if self.x is None else self.known_at(self.x[PU], self.x[PV], 0.15)      # known heights here
                    if here:
                        self.floor = min((*here, self.floor), key=lambda f: abs(f - self.floor) + KNOWN * (f not in here))
                    before = []
                if before and abs(down - before[0][1] - (self.climbed - before[0][3])) > STEP and self.x is not None:
                    self.stepped, trust_h = t, False
                    while len(self.ranges) > 1 and self.ranges[-1][0] > before[0][0]:         # rows of the edge itself
                        self.ranges.pop()
                else:
                    self.ranges.append((t, down, down + self.floor, self.climbed))
            if self._on_flat_floor() and tof > STRAY and trust_h:     # nothing lies there: no step it has counted wrongly lasts
                # unless the place is wrong: a height 12 cm from the one of a moment ago is not over the floor (one wild picture put
                # the vehicle 0.3 m back, over the hood it was flying over, 2026-12-28 22:16)
                was = None if self.flat is None or t - self.flat[0] > 1.0 else self.flat[1] + self.climbed - self.flat[2]
                if was is None or abs(down - was) < 0.12:
                    self.floor = 0.0
                    self.flat = (t, down, self.climbed)
            self.downs.append((t, down if tof > STRAY else None))
            if tof <= STRAY or t < self.stepped + STEP_OVER:
                self.trouble = t
            rate = self._range_rate(t) if self.careful and t < self.trouble + TROUBLE else None
            if rate is not None:
                vel = np.r_[np.asarray(vel, float)[:2], -rate]
            height = down + self.floor
            trust_climb = self.steady_climb or t > self.stepped + CLIMB_WRONG
        self.tel.append((t, np.asarray(att, float), np.asarray(vel, float), float(height), trust_h, trust_climb,
                         down if tof is not None and tof > 0.0 else None, self.floor))
        while self.waiting and (self.waiting[0][0] <= t + BEHIND):
            self._frame(*self.waiting.pop(0))
        if self.x is not None and t - HELD_UP > self.t:
            self._without_pictures(t - HELD_UP)
        if tof is not None and self.edges and self.x is not None:
            self._stand_top(t, down if tof > STRAY else None)

    def _without_pictures(self, t):
        """On to t with the height, climb rate and velocity the vehicle has measured. Beside the filter's own state, which stays at the last
        picture: those held up on the way come later, all at once, and count as of when they were taken. Before, the filter went by the
        throttle alone until the next picture, and did not see a climb of 0.6 m in 1.3 s that the range showed all the time. Its horizontal
        velocity only where its errors are reckoned with (careful): for half a second without a corner the tilt tells more."""
        x, C, since = self._latest()
        if t > since:
            self.ahead = (*self._advance(x, C, since, t, correct=True, sideways=self.careful), t, self.x)

    def _latest(self):
        """(x, C, t) with everything measured so far."""
        if self.ahead is not None and self.ahead[3] is self.x and self.ahead[2] > self.t:
            return self.ahead[:3]
        return self.x, self.C, self.t

    def _tall_edge(self, u, v):
        """Near the edge of something tall: the height of what the range sensor sees at (u, v), and how it changes along u and v. Else None."""
        if not (self.careful and self.go_on) or math.hypot(u, v) < 0.45:                        # (the gate's own stand is dealt with elsewhere)
            return None

        def side(x):
            return 0.5 * (1.0 + math.erf(x / SPOT / math.sqrt(2.0))), math.exp(-0.5 * (x / SPOT) ** 2) / SPOT / math.sqrt(2.0 * math.pi)
        best = None
        for u0, u1, v0, v1, h in self.boxes:
            if h < TALL or not (u0 - EDGE_NEAR < u < u1 + EDGE_NEAR and v0 - EDGE_NEAR < v < v1 + EDGE_NEAR) \
                    or min(abs(u - u0), abs(u - u1), abs(v - v0), abs(v - v1)) >= EDGE_NEAR:
                continue
            (a, da), (b, db), (c, dc), (d, dd) = side(u - u0), side(u1 - u), side(v - v0), side(v1 - v)
            here = h * a * b * c * d, h * c * d * (da * b - a * db), h * a * b * (dc * d - c * dd)
            best = here if best is None or here[0] > best[0] else best
        return best

    def _range_rate(self, t):
        """[m/s] by which the range to whatever lies below grows, if it does so evenly: then it is the vehicle that climbs. Over the stand the
        vehicle's own climb rate goes wrong (by up to 0.5 m/s on the firmware in the simulator, 0.2 m in 3 of 10 real passes)."""
        q = [r for r in self.downs if r[0] > t - RATE_OVER]
        if len(q) < RATE_ROWS or any(r[1] is None for r in q):
            return None
        a = np.array(q, float)
        return None if np.abs(np.diff(a[:, 1])).max() > RATE_STEP else float(np.polyfit(a[:, 0] - t, a[:, 1], 1)[0])

    def _on_flat_floor(self):
        if self.x is None or self.flat_from is None:
            return False
        if self.careful and BARE[0] < self.x[PU] < BARE[1] and abs(self.x[PV]) < BARE[2] and not self.known_at(self.x[PU], self.x[PV], 0.15):
            return True                                       # beside the gate as well: what lies there it has been told of
        return self.x[PU] < self.flat_from and abs(self.x[PV]) < 0.8

    def _stand_top(self, t, down):
        """The stand's top passes below on the way through the gate. down: the range straight down [m], or None without one."""
        now = max(t, self.t)
        s = self.state(now)
        front, back, side = self.edges
        if s.p[0] < -front - 0.35:
            self.armed = True                                                # in front of it (again)
        top = self.top
        # its height: as last measured over the flat floor in front, if that is not long ago. Not with what the vehicle says it has climbed
        # since: 0.2 m/s wrong before the gate, that made the stool too low to be one (the firmware in the simulator)
        high = self.hgate - s.p[2]
        if self.flat is not None and t - self.flat[0] < 3.0:
            high = self.flat[1]
        over = down is not None and down < self.hgate - self.top_height + TOP_RANGE and high - down > self.top_height - TOP_UNDER
        if top["since"] is None:
            # (far behind by the filter's reckoning too: it is only armed in front, and then most wrong where it matters most)
            coming = self.armed and -front - 0.45 < s.p[0] < back + 0.75 and abs(s.p[1]) < side + 0.14 and s.v[0] > 0.15
            if not (over and coming):
                top["first"] = None
                return
            if top["first"] is None:                                         # one such range can be anything
                top["first"] = t
                return
            top.update(since=top["first"], last=t, first=None, misses=0, ahead=self._looks_ahead(t, down))
            self.armed, self.edge_t = False, now
            self.hold = (top["since"], top["since"] + TOP_LONGEST)
            # (Putting back the speed it had 0.15 s before the top was seen, since its own velocity reads high coming onto it: no
            # better, 44 of 60 against 43, and the turn's depth spread more.)
            self._put(now, -(front - TOP_LATE) * self._chord(s.p[1], side) - top["ahead"] + s.v[0] * (now - top["since"]) - s.p[0], "on")
            return
        if over:
            top.update(last=t, misses=0, ahead=self._looks_ahead(t, down))
        else:
            top["misses"] += 1
        if top["misses"] >= 2 or t - top["since"] > TOP_LONGEST - TOP_AFTER:
            if t - top["since"] <= TOP_LONGEST - TOP_AFTER and top["last"] - top["since"] >= 0.08:
                self._put(now, (back + TOP_END) * self._chord(s.p[1], side) - top["ahead"] + s.v[0] * (now - top["last"]) - s.p[0], "off")
            self.hold = (self.hold[0], min(self.hold[1], t + TOP_AFTER))
            top.update(since=None, last=None, first=None, misses=0)

    def _looks_ahead(self, t, down):
        """[m] towards the gate's far side of the vehicle the range sensor looks at the stand's top, `down` m below: tilted, it does not look
        straight down. Banking into the half circle it saw the stool's far edge 0.1 m before it was there, and the filter was that much
        ahead all the way round (the firmware in the simulator)."""
        _, att, *_ = self._at(t)
        R = body_rot(att[0], att[1], att[2] + self.x[PSI])
        return float(down * R[0, 2] / max(R[2, 2], 0.5))

    @staticmethod
    def _chord(v, side):
        return np.sqrt(max(1.0 - (v / side) ** 2, 0.25))                      # a round top is shorter beside its middle

    def _put(self, now, r, what=""):
        """The vehicle is r [m] farther behind the gate's plane at `now` than the filter has it."""
        self.events.append((what, now, float(r)))
        if self.careful or now - self.last_map < MAP_FRESH:    # the map (or its own reckoning, by then) knows better than an edge below, that may be another's
            return
        H = np.zeros(N)
        H[PU], H[VU] = 1.0, max(now - self.t, 0.0)
        if what == "on":
            self.C[PU, PU] += TOP_DOUBT ** 2
        # where the top ends is told by ranges that fail, a little sooner or later: it says less, and only to a filter that is unsure
        self.x, self.C = self._scalar(self.x, self.C, H, r, TOP_SD if what == "on" else TOP_END_SD)

    def order(self, t, roll, pitch, yaw_rate, lift=None):
        """What the vehicle was told at t: attitude [rad] and yaw rate [rad/s]; lift: the thrust it was told over its weight
        (throttle over hover throttle), for a vehicle whose throttle a policy works: its height then changes faster than
        positions arrive."""
        self.orders.append((t, roll, pitch, yaw_rate, lift))

    def _lift(self, t):
        """Thrust over weight at t as ordered (obeyed OBEYS later, followed in LIFTS), or None."""
        got, at = None, None
        for q in reversed(self.orders):
            if q[0] + OBEYS <= t:
                got, at = q[4], q[0] + OBEYS
                break
        if got is None:
            return None
        before = next((q[4] for q in reversed(self.orders) if q[0] + OBEYS <= at - 1e-6 and q[4] is not None), got)
        return before + (got - before) * (1.0 - np.exp(-(t - at + 0.01) / LIFTS))

    def frame(self, t, uv, use):
        """Corners of the image captured at t: pixels (8, 2) and which of them were detected."""
        self.waiting.append((t, uv, use))
        while self.waiting and (not self.tel or not self.orders or self.waiting[0][0] <= self.tel[-1][0] + BEHIND
                                or self.waiting[0][0] < t - WAIT):
            self._frame(*self.waiting.pop(0))

    def _frame(self, t, uv, use):
        uv = np.asarray(uv, float)
        use = np.asarray(use, bool) & (uv > EDGE).all(1) & (uv < np.array([639.0, 479.0]) - EDGE).all(1)
        self.used = 0
        if len(self.tel) < 2:
            return
        if self.x is None:
            self._start(t, uv, use)
            return
        if t <= self.t:
            return
        self._on_to(t)
        if self.x[PU] > 0 and not (self.rear and self.x[PU] > REAR_FROM):    # in the opening there is nothing to see
            return
        self._corners(t, uv, use)
        if self.used >= 4 and np.isfinite(self.stepped):       # the height of a step is only roughly known: the corners tell
            self.floor += 0.05 * (self.hgate - self.x[PW] - self.ranges[-1][1] - self.floor) if self.tel[-1][4] else 0.0
        self._check(t, uv, use)

    def _on_to(self, t):
        gain = self._advance(self.x, self.C, self.t, t, correct=False)[0][3:6] - self.x[3:6]     # by tilt and throttle, not by corrections
        self.went.append((self.t, t, gain))
        self.x, self.C = self._advance(self.x, self.C, self.t, t, correct=True)
        self.t = t

    def position(self, t, cam, sd=0.03):
        """Where the camera was at t in the gate frame, from something other than the gate (pictures matched against a
        map of the room). It may be older than the filter's time: the filter's velocity carries the difference."""
        cam = np.asarray(cam, float)
        if not np.isfinite([t, *cam]).all() or t in self.map_times:    # one picture is one piece of evidence, however often it is heard
            return False
        self.map_times.append(t)
        self.map_at = t, cam                                       # for the start
        if self.x is None or len(self.tel) < 2:
            return False
        if self.C[AX, AX] == 0.0:
            self.C[AX, AX] = self.C[AY, AY] = PULL_SD ** 2           # from here on there is something to learn it from
        if t > self.t:                                             # newer than the last picture: on to then first, by what was measured since.
            self._on_to(t)                                         # Held against the place and speed of then, right ones were refused
        att = self._at(t)[1]
        p = cam - body_rot(att[0], att[1], att[2] + self.x[PSI]) @ self.off
        back = self.t - t
        r = p - (self.x[:3] - self._way_since(t))
        if np.linalg.norm(r) > MOVED:
            self.apart = t                                     # and what is left of it on the way there is no offset either
        self.began = self.x[:2].copy() if self.began is None else self.began
        if self.used >= 6 and self.last_corners > t - 0.1 and self.x[PU] < -MAP_SAME and t > self.apart + 1.0:
            # the gate's corners are in view and well in front: where they put the vehicle is where the gate is. What the map says
            # differently is the gate's place in the map (it was moved, or measured wrongly there), and is remembered
            if np.linalg.norm(self.x[:2] - self.began) > MAP_MOVED:
                self.map_off += (r - self.map_off) * max(1.0 / (self.map_n + 1), 0.05)
                self.map_n += 1
            self.map_until, self.last_map = t + MAP_HEIGHT, t
            return True
        r = r - self.map_off
        H = np.zeros((3, N))                                   # where it was then: its place now less the way since
        H[range(3), range(3)], H[range(3), range(3, 6)] = 1.0, -back
        S = H @ self.C @ H.T + sd ** 2 * np.eye(3)
        chi2 = float(r @ np.linalg.solve(S, r))
        self.fixes.append((t, chi2, chi2 <= MAP_CHI2))
        if chi2 > MAP_CHI2:                    # a wrong one, or the filter is (both rules: tAInyPilot, 2026-12-30)
            self.no_map = [*(q for q in self.no_map if q[0] > t - 0.6), (t, r)][-3:]
            if len(self.no_map) == 3 and np.linalg.norm(r) < 0.5 and max(np.linalg.norm(q[1] - r) for q in self.no_map) < 0.10:
                self.x = self.x.copy()                           # three that say the same: over to there. What is learned slowly stays
                self.x[:3] += r
                self.C[:6, :], self.C[:, :6] = 0.0, 0.0
                self.C[range(6), range(6)] = np.r_[np.full(3, 0.03), np.full(3, 0.5)] ** 2
                self.no_map, self.last_fix = [], max(self.last_fix, t)
                self.map_until, self.last_map = t + MAP_HEIGHT, t
                return True
            if len(self.no_map) >= 2:                           # refused in a row: less sure of itself every time
                D = np.r_[np.full(6, np.sqrt(3.0)), np.ones(N - 6)]
                self.C = D[:, None] * self.C * D
            return False
        self.no_map = []
        K = np.linalg.solve(S, H @ self.C).T                   # all three at once: accepted together, used together
        self.x = self.x + K @ r
        C = self.C - K @ H @ self.C
        self.C = 0.5 * (C + C.T)
        self.last_fix = max(self.last_fix, t)
        self.map_until, self.last_map = t + MAP_HEIGHT, t              # meanwhile the height is the camera's
        return True

    def _way_since(self, t):
        """[m] how far it has come since t: back from its velocity now along what tilt and throttle did to it since. What was corrected
        since was wrong before as well, as the correction with a late position takes it (its H; Lean: way_error_of_constant)."""
        way = (self.t - t) * self.x[3:6]
        for a, b, gain in reversed(self.went):
            if b <= t:
                break
            way = way - gain * ((a + b) / 2 - t if a >= t else (b - t) ** 2 / (2 * (b - a)))
        return way

    def attitude(self, t):
        """Roll, pitch, yaw at t, as measured or, while the telemetry is late, as ordered."""
        return self._at(t)[1]

    def state(self, t):
        x, C, since = self._latest() if t > self.t + HELD_UP else (self.x, self.C, self.t)
        x, C = self._advance(x, C, since, max(t, since), correct=False)
        return State(x[:3], x[3:6], (yaw := float(x[PSI] + self._at(t)[1][2])), np.sqrt(np.diag(C)), t - self.last_fix,
                     (np.cos(yaw) * x[AX] - np.sin(yaw) * x[AY], np.sin(yaw) * x[AX] + np.cos(yaw) * x[AY]))

    # ---------------------------------------------------------------------------------- filter
    def _at(self, t):
        """Telemetry interpolated at t (held at the ends)."""
        T = self.tel
        if t > T[-1][0] + BEHIND and self.orders:                       # not heard of yet: as ordered since the last that was
            t0, att, *rest = T[-1]
            r, p, y = att
            at = t0
            while at < t - 1e-6:
                dt = min(0.02, t - at)
                o = next((q for q in reversed(self.orders) if q[0] + OBEYS <= at + dt + 1e-9), None)
                if o is not None:
                    f = 1.0 - np.exp(-dt / TILTS)
                    r, p, y = r + f * (o[1] - r), p + f * (o[2] - p), y + dt * o[3]
                at += dt
            return (t, np.array([r, p, y]), *rest)
        if t >= T[-1][0]:
            return T[-1]
        for i in range(len(T) - 1, 0, -1):
            a, b = T[i - 1], T[i]
            if a[0] <= t:
                f = (t - a[0]) / max(b[0] - a[0], 1e-9)
                d = (b[1] - a[1] + np.pi) % (2 * np.pi) - np.pi
                return t, a[1] + f * d, a[2] + f * (b[2] - a[2]), a[3] + f * (b[3] - a[3]), a[4] and b[4], a[5] and b[5], b[6], b[7]
        return T[0]

    def _advance(self, x, C, t0, t1, correct, sideways=True):
        """Predict from t0 to t1 in steps of at most 20 ms, with the velocity (the horizontal one if `sideways`) and height corrections if
        asked."""
        x, C = x.copy(), C.copy()
        n = max(1, int(np.ceil((t1 - t0) / 0.02))) if t1 > t0 else 0
        flow, push = FLOW_WITH_MAP if self.careful or t0 - self.last_map < MAP_FRESH else (0.15, 0.6)
        for i in range(n):
            dt = (t1 - t0) / n
            _, att, vel, h, trust_h, trust_climb, down_range, floor = self._at(t0 + (i + 0.5) * dt)
            R = body_rot(att[0], att[1], att[2] + x[PSI])
            down = max(R[2, 2], 0.3)
            a = -G / down * R[:2, 2]                                    # level flight: the thrust carries the weight
            cy, sy = np.cos(att[2] + x[PSI]), np.sin(att[2] + x[PSI])
            a = a + np.array([cy * x[AX] - sy * x[AY], sy * x[AX] + cy * x[AY]])
            if self.careful or self.last_map > -np.inf:
                a = a - DRAG * x[3:5]
            F = _EYEN.copy()
            F[PU, VU] = F[PV, VV] = F[PW, VW] = dt
            F[VU, PSI], F[VV, PSI] = -a[1] * dt, a[0] * dt
            F[VU, AX], F[VU, AY], F[VV, AX], F[VV, AY] = cy * dt, -sy * dt, sy * dt, cy * dt
            tm = t0 + (i + 0.5) * dt
            held = self.hold is not None and self.hold[0] <= tm <= self.hold[1]
            x[:3] += x[3:6] * dt                                     # held (over the stand): by its tilt alone, whatever its velocity says
            x[3:5] += a * dt
            lift = self._lift(tm)
            if lift is not None:                                     # no level flight: the throttle is a policy's
                x[VW] += G * (1.0 - lift * R[2, 2]) * dt
            if self.careful or self.last_map > -np.inf:
                F[VU, VU] = F[VV, VV] = 1.0 - DRAG * dt
            q = np.zeros(N)
            if self.careful or self.last_map > -np.inf:
                q[AX] = q[AY] = PULL_WALK ** 2 * dt
            q[VU] = q[VV] = push ** 2 * dt
            q[VW] = 1.0 ** 2 * dt
            if t0 + i * dt > self.last_fix + BLIND:              # the errors of the optical flow do not average out
                q[PU] = q[PV] = DRIFT ** 2 * dt
            # the flow's scale is the vehicle's and its floor's: with 0.05 a second it wandered from 0.8 to 1.2 within one real flight, and
            # the velocity with it (0.3 m/s slow at the gate on the firmware in the simulator)
            q[PSI], q[MP], q[MR], q[K] = 0.004 ** 2 * dt, 0.002 ** 2 * dt, 0.002 ** 2 * dt, 0.01 ** 2 * dt
            if self.locked:
                q[MP] = q[MR] = 0.0
            keep = math.exp(-dt / FLOW_TAU)
            F[BX, BX] = F[BY, BY] = keep
            x[BX] *= keep
            x[BY] *= keep
            q[BX] = q[BY] = FLOW_SD ** 2 * (1 - keep ** 2)
            C = F @ C @ F.T
            C[_IDXN, _IDXN] += q
            if correct and not (self.orders and t0 + (i + 0.5) * dt > self.tel[-1][0] + BEHIND):         # nothing was measured then
                c, s = math.cos(x[PSI]), math.sin(x[PSI])
                vt = np.array([c * x[VU] + s * x[VV], -s * x[VU] + c * x[VV]])
                H = np.zeros((4, N))
                H[0, [VU, VV, PSI, K]] = x[K] * c, x[K] * s, x[K] * vt[1], vt[0]
                H[1, [VU, VV, PSI, K]] = -x[K] * s, x[K] * c, -x[K] * vt[0], vt[1]
                H[0, BX] = H[1, BY] = 1.0
                H[2, PW], H[3, VW] = -1.0, 1.0
                here = self.known_at(x[PU], x[PV])
                near = bool(here)
                edge = self._tall_edge(x[PU], x[PV]) if down_range is not None and down_range > STRAY else None
                sd_h, sd_climb = 0.08, 0.2
                if edge is not None:
                    h, trust_h = down_range + edge[0], True
                    sd_h, sd_climb = math.hypot(sd_h, EDGE_PLACE * math.hypot(edge[1], edge[2])), EDGE_CLIMB
                    H[2, PU], H[2, PV] = -edge[1], -edge[2]
                elif near and down_range is not None:
                    own = self.hgate - x[PW]
                    # floor: what it found on the way, as it was then, is none of these (a treadmill's motor hood, 15 cm higher than its belt)
                    h = min((down_range + f for f in (*here, floor)), key=lambda z: abs(z - own))
                    one = self.known_at(x[PU], x[PV], SURE)
                    box = len(one) == 1 and any(one[0] == q[4] for q in self.boxes) and np.hypot(x[PU], x[PV]) > 0.45   # not the stand's
                    if box and down_range > STRAY and abs(down_range + one[0] - own) < 2 * self.same:
                        h = down_range + one[0]                                   # well on one thing: no choice to get wrong
                    else:
                        trust_h = trust_h and abs(h - own) < self.same            # trust_h: not on the edge itself
                r = np.r_[vel[:2] - x[K] * vt - x[[BX, BY]], h - (self.hgate - x[PW]), vel[2] - x[VW]]
                # rows come at 50 Hz and their errors last longer than one row, hence the wide noise
                x0 = x
                for j, sd in enumerate((flow, flow, sd_h, sd_climb)):
                    if j < 2 and not sideways:
                        continue
                    if j < 2 and held and abs(r[j]) > TOP_BELIEVE:           # over the stand: only if it fits how the tilt says it flies
                        continue
                    if j != 2 and not self.use_velocity or near and (j == 3 and not self.steady_climb or j == 2 and down_range is None):
                        continue
                    if j == 2 and (not trust_h or t0 + i * dt < self.map_until) or j == 3 and not trust_climb:
                        continue
                    x, C = self._scalar(x, C, H[j], r[j] - H[j] @ (x - x0), sd)      # what the row before has told is known
                x[K] = min(max(float(x[K]), K_RANGE[0]), K_RANGE[1])
        return x, C

    def _scalar(self, x, C, h, r, sd):
        S = h @ C @ h + sd ** 2
        if r * r > self.gate_sigma ** 2 * S:
            return x, C
        k = C @ h / S
        C = C - np.outer(k, h @ C)
        return x + k * r, 0.5 * (C + C.T)

    def _predict_uv(self, x, att):
        Rb = body_rot(att[0], att[1], att[2] + x[PSI])
        return GC.project(self._points(x), x[:3] + Rb @ self.off, Rb @ camera_rot(x[MP], x[MR]), self.cam)

    def _points(self, x):
        """(8, 3) what the corners found in a picture are corners of, in the gate's frame, seen from x."""
        return self.P if x[PU] <= 0 else self.P_rear

    def _edge_on(self, ratio):
        """(8,) is what each corner belongs to seen this much from its side?"""
        return np.full(8, abs(self.x[PU]) < ratio * abs(self.x[PV]))

    def _whose(self, uv, use, att):
        """Called with every picture's corners before they are used."""

    def _nearest(self, r):
        """The place that an image alone gives (_alone), as near as it can mean to where the filter is."""
        return r

    def _first(self, r):
        """The place that an image alone gives, before the filter has one."""
        return r

    def _predict_uv_jac(self, x, att):
        """Project corners at x and 6 finite-difference perturbations in one vectorised pass."""
        if abs(x[PU]) <= 1e-5:
            z, depth = self._predict_uv(x, att)
            J = np.zeros((8, 2, N))
            for j in (PU, PV, PW, PSI, MP, MR):
                d = x.copy()
                d[j] += 1e-5
                J[:, :, j] = (self._predict_uv(d, att)[0] - z) / 1e-5
            return z, depth, J
        P = self._points(x)
        tilt = body_rot(att[0], att[1], 0.0)
        off = tilt @ self.off
        q = np.array([x[PU], x[PV], x[PW], att[2] + x[PSI], x[MP], x[MR]]) + _J_EPS
        ang = q[:, 3:6]
        ca, sa = np.cos(ang), np.sin(ang)
        cy, cp, cr = ca[:, 0:1], ca[:, 1:2], ca[:, 2:3]
        sy, sp, sr = sa[:, 0:1], sa[:, 1:2], sa[:, 2:3]
        d0 = P[None, :, 0] - q[:, 0:1]
        d1 = P[None, :, 1] - q[:, 1:2]
        d2 = P[None, :, 2] - q[:, 2:3]
        dx = cy * d0 + sy * d1 - off[0]
        dy = -sy * d0 + cy * d1 - off[1]
        dz = d2 - off[2]
        b0 = dx * tilt[0, 0] + dy * tilt[1, 0] + dz * tilt[2, 0]
        b1 = dx * tilt[0, 1] + dy * tilt[1, 1] + dz * tilt[2, 1]
        b2 = dx * tilt[0, 2] + dy * tilt[1, 2] + dz * tilt[2, 2]
        c0 = b0 * (sp * sr) + b1 * cr + b2 * (cp * sr)
        c1 = b0 * (sp * cr) - b1 * sr + b2 * (cp * cr)
        c2 = b0 * cp - b2 * sp
        vis = c2 > 1e-3
        zz = np.where(vis, c2, 1e-3)
        xn, yn = c0 / zz, c1 / zz
        r2 = np.minimum(xn * xn + yn * yn, 4.0)
        cam = self.cam
        f = 1.0 + (cam["k1"] + cam["k2"] * r2) * r2
        u = np.where(vis, cam["fx"] * xn * f + cam["cx"], -1e4)
        v = np.where(vis, cam["fy"] * yn * f + cam["cy"], -1e4)
        z = np.empty((8, 2))
        z[:, 0], z[:, 1] = u[0], v[0]
        J = np.zeros((8, 2, N))
        J[:, 0, _JCOLS] = ((u[1:] - u[0]) / 1e-5).T
        J[:, 1, _JCOLS] = ((v[1:] - v[0]) / 1e-5).T
        return z, c2[0], J

    def _corners(self, t, uv, use):
        """Correct with the corners that lie where the filter expects them, linearising twice (iterated EKF)."""
        if self.heading_sure and self.careful and self.go_on and (sd := np.sqrt(self.C[PSI, PSI])) > self.heading_sure:
            self.C[PSI, :] *= self.heading_sure / sd
            self.C[:, PSI] *= self.heading_sure / sd
        att = self._at(t)[1]
        x = self.x
        if t - self.last_fix > AGAIN:
            self.found_again = t
        self._whose(uv, use, att)
        px = self.pixel_std * (NEW if t < self.found_again + NEW_TIME else 1.0)
        for _ in range(2):
            z, depth, J = self._predict_uv_jac(x, att)
            r = uv - z + J @ (x - self.x)                                # residual against the prior
            # only corners that should be in the picture: near the gate they are not, and what is found then lies behind it
            seen = ((z > -MARGIN) & (z < np.array([640.0, 480.0]) + MARGIN)).all(1)
            ok = use & seen & (depth > 0.03) & np.isfinite(r).all(1)
            px2 = px * px
            g2 = self.gate_sigma * self.gate_sigma
            for i in np.flatnonzero(ok):
                Ji = J[i]
                S = Ji @ self.C @ Ji.T
                s00, s01, s11 = S[0, 0] + px2, S[0, 1], S[1, 1] + px2
                r0, r1 = r[i, 0], r[i, 1]
                ok[i] = (s11 * r0 * r0 - 2.0 * s01 * r0 * r1 + s00 * r1 * r1) < g2 * (s00 * s11 - s01 * s01)
            if t - self.last_fix > AGAIN:
                ok &= ~self._edge_on(EDGE_ON)
            if self.careful or t - self.last_map < MAP_FRESH:             # its corners lie on two lines there
                ok &= ~self._edge_on(self.beside)
            if ok.sum() < 2:                                             # one corner alone can be anything
                return
            # two of the four things it takes for corners fit by chance, and after a second without any the position jumped by 0.4 m
            if t - self.last_fix > AGAIN and (ok.sum() < AGAIN_N or ok.sum() < AGAIN_SHARE * use.sum()) or ok.sum() < SHARE * use.sum():
                return
            if self.careful and self.go_on and ok.sum() < 4 and (self.x[PU] > 0 or t - self.last_fix > 0.5):
                return                                       # two or three may be anything there
            H, res = J[ok].reshape(-1, N), r[ok].reshape(-1)
            Kg = np.linalg.solve(H @ self.C @ H.T + np.eye(len(res)) * px ** 2, H @ self.C).T
            x = self.x + Kg @ res
        # one picture does not move a filter that has just been seeing the gate by a stride: two corners of one did, by a metre, in the
        # last half metre before the gate (flight 9 of 2026-12-28, replayed)
        # ... unless the next ones say the same: then it was the filter that was wrong
        steady = t - self.last_fix < AGAIN and t > self.found_again + NEW_TIME          # not just found again: then the first may be the wrong one
        stride = np.hypot(*(x - self.x)[:2])
        if t - self.last_map < MAP_FRESH and stride > MAP_STRIDE:                       # with a map: if the filter is wrong, that will tell
            return
        if self.careful and self.go_on and stride > CAREFUL_MOST:          # so far off it cannot be: these are not the gate's corners
            return
        far = stride > (CAREFUL_JUMP if self.careful else JUMP) or self.careful and self.go_on and abs(x[PSI] - self.x[PSI]) > CAREFUL_TURN
        self.jumps = self.jumps + 1 if (steady or self.careful) and far else 0
        if self.careful and self.go_on:                                                 # and all to the same place
            self.wanted = [*(q for q in self.wanted if q[0] > t - 0.3), (t, int(ok.sum()), (x - self.x)[[PU, PV, PSI]])][-3:] if far else []
            same = [q for q in self.wanted if np.hypot(*(q[2] - self.wanted[-1][2])[:2]) < 0.10 and abs(q[2][2] - self.wanted[-1][2][2]) < np.radians(12)]
            if far and len(same) < (2 if min(q[1] for q in same) >= 5 and t - self.last_fix < AGAIN else 3):
                return
        elif 0 < self.jumps < 3:
            return
        self.jumps, self.wanted = 0, []
        x[K] = np.clip(x[K], *K_RANGE)
        L = np.eye(N) - Kg @ H
        self.x, self.C = x, L @ self.C @ L.T + px ** 2 * Kg @ Kg.T
        self.used, self.last_fix, self.last_corners = int(ok.sum()), t, t
        if self.used >= 7 and not self.locked:
            self.sharp += 1
            self.mounts.append((float(self.x[MP]), float(self.x[MR])))
        if self.sharp >= LOCK_AFTER and not self.locked:             # they are what they are for the rest of the flight
            self.locked, self.mount_known = True, tuple(np.median(np.array(self.mounts), 0))
        if self.locked:
            self.x[[MP, MR]] = self.mount_known
            for j in (MP, MR):
                self.C[j, :] = self.C[:, j] = 0.0
                self.C[j, j] = np.radians(0.3) ** 2

    def _alone(self, t, uv, use, min_corners=5):
        """Position, heading offset and mounting angles from one image alone, whatever the heading. The pose of the flat gate
        (two candidates, IPPE) is only where the search begins: left free, a few pixels of error tilt it by 20 deg, and good
        images of the author's flights were thrown away for a camera that seemed to look 35 deg down. The vehicle knows its
        roll and pitch, and the camera's mounting angles lie in a known range (MOUNT, MOUNT_SD), so the position, the heading and
        the two angles are fitted with that. Corners that do not fit are dropped one by one; their number comes last. None if
        fewer than min_corners agree."""
        att = self._at(t)[1]
        idx = np.flatnonzero(use & (uv[:, 0] > 2) & (uv[:, 0] < 637) & (uv[:, 1] > 2) & (uv[:, 1] < 477))
        flat = np.c_[self.P[:, 1], -self.P[:, 2], np.zeros(8)]              # the front face: right, up
        F = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # its axes in the gate frame
        uv = np.asarray(uv, float)
        n = GC._rays(uv, self.cam)[:, :2]
        known = self.mount_known is not None
        prior = np.r_[0.0, 0.0, 0.0, 0.0, self.mount_known if known else MOUNT]
        w = np.r_[0.0, 0.0, 0.0, 0.0, 1 / (np.radians([1.5, 1.5]) if known else MOUNT_SD)]

        tilt, sd = body_rot(att[0], att[1], 0.0), self.pixel_std
        t00, t01, t02 = tilt[0, 0], tilt[0, 1], tilt[0, 2]
        t10, t11, t12 = tilt[1, 0], tilt[1, 1], tilt[1, 2]
        t20, t21, t22 = tilt[2, 0], tilt[2, 1], tilt[2, 2]
        off = tilt @ self.off
        off0, off1, off2 = off[0], off[1], off[2]
        cam = self.cam
        fx, fy, cx, cy_cam, k1, k2 = cam["fx"], cam["fy"], cam["cx"], cam["cy"], cam["k1"], cam["k2"]
        # where the map has the camera: without it a few corners from the side give place and heading wrong together
        there = self.map_at[1] if self.map_at is not None and abs(t - self.map_at[0]) < 1.0 and not self.go_on else None
        prior45, w45 = prior[4:], w[4:]

        def misfit(q, P, uv):
            """In standard deviations, for each of the rows of q (M, 6): the corners (2 each), then the mounting angles."""
            M = len(q)
            ang = q[:, 3:6]
            ca, sa = np.cos(ang), np.sin(ang)
            cy, cp, cr = ca[:, 0:1], ca[:, 1:2], ca[:, 2:3]
            sy, sp, sr = sa[:, 0:1], sa[:, 1:2], sa[:, 2:3]
            d0 = P[None, :, 0] - q[:, 0:1]
            d1 = P[None, :, 1] - q[:, 1:2]
            d2 = P[None, :, 2] - q[:, 2:3]
            dx = cy * d0 + sy * d1 - off0
            dy = -sy * d0 + cy * d1 - off1
            dz = d2 - off2
            b0 = dx * t00 + dy * t10 + dz * t20
            b1 = dx * t01 + dy * t11 + dz * t21
            b2 = dx * t02 + dy * t12 + dz * t22
            c0 = b0 * (sp * sr) + b1 * cr + b2 * (cp * sr)
            c1 = b0 * (sp * cr) - b1 * sr + b2 * (cp * cr)
            c2 = b0 * cp - b2 * sp
            vis = c2 > 1e-3
            z = np.where(vis, c2, 1e-3)
            xn, yn = c0 / z, c1 / z
            r2 = np.minimum(xn * xn + yn * yn, 4.0)
            f = 1.0 + (k1 + k2 * r2) * r2
            eu = np.where(vis, fx * xn * f + cx, -1e4) - uv[:, 0]
            ev = np.where(vis, fy * yn * f + cy_cam, -1e4) - uv[:, 1]
            n2 = 2 * P.shape[0]
            out = np.empty((M, n2 + (3 if there is not None else 0) + 2))
            out[:, 0:n2:2] = np.clip(eu, -400.0, 400.0) / sd
            out[:, 1:n2:2] = np.clip(ev, -400.0, 400.0) / sd
            if there is not None:
                cy1, sy1 = ca[:, 0], sa[:, 0]
                out[:, n2] = (q[:, 0] + cy1 * off0 - sy1 * off1 - there[0]) / 0.05
                out[:, n2 + 1] = (q[:, 1] + sy1 * off0 + cy1 * off1 - there[1]) / 0.05
                out[:, n2 + 2] = (q[:, 2] + off2 - there[2]) / 0.05
            out[:, -2:] = (q[:, 4:] - prior45) * w45
            return out

        def fit(q, idx):
            P, seen = self.P[idx], uv[idx]
            e, damp = misfit(q[None], P, seen)[0], 1e-3
            e2 = float(e @ e)
            for _ in range(8):
                J = (misfit(q + _EYE6_EPS, P, seen) - e).T / 1e-5
                H = J.T @ J
                Hd = H.copy()
                Hd[_IDX6, _IDX6] += damp * (H[_IDX6, _IDX6] + 1e-6)
                step = -np.linalg.solve(Hd, J.T @ e)
                e1 = misfit((q + step)[None], P, seen)[0]
                e1_2 = float(e1 @ e1)
                if e1_2 < e2:
                    done = e2 - e1_2 < 1e-2
                    q, e, e2, damp = q + step, e1, e1_2, damp * 0.2
                    if done:
                        break
                else:
                    damp *= 10.0
                    if damp > 1e3:
                        break
            return e2, q, e

        q = None
        while len(idx) >= min_corners:
            begin = [np.r_[-0.9, 0.0, 0.0, 0.0, prior[4:]] if q is None else q]          # without a corner: on from where the last fit ended
            for r, tr in () if q is not None and len(idx) % 2 else zip(*cv2.solvePnPGeneric(flat[idx].reshape(-1, 1, 3).copy(), n[idx].reshape(-1, 1, 2).copy(), np.eye(3),
                                                  np.zeros(4), flags=cv2.SOLVEPNP_IPPE)[1:3]):
                C = cv2.Rodrigues(r)[0]
                p, B = F @ (-C.T @ tr).ravel() + np.array([self.P[0, 0], 0.0, 0.0]), F @ C.T @ _AXES.T
                if np.isfinite(p).all() and -4.0 < p[0] < -0.1:
                    begin.append(np.r_[p, np.arctan2(B[1, 0], B[0, 0]), prior[4:]])
            if there is not None and q is None:                                             # and any heading may be the one
                begin += [np.r_[there, a, prior[4:]] for a in np.radians([-50.0, -25.0, 0.0, 25.0, 50.0])]
            cost, q, e = min((fit(b, idx) for b in begin), key=lambda c: c[0])
            px = np.linalg.norm(e[:2 * len(idx)].reshape(-1, 2), axis=1) * self.pixel_std
            fits = np.sqrt((px ** 2).mean()) < 6.0 and np.abs(e[-2:]).max() < 3.0
            if fits and (px.max() < 3 * self.pixel_std or len(idx) == min_corners):
                if q[0] > -0.15 - self.off[0]:
                    return None
                return q[:3], q[3] - att[2], q[4], q[5], len(idx)
            idx = np.delete(idx, np.argmax(px))
        return None

    def _start(self, t, uv, use):
        """Start when the last images that give a pose agree. Four corners will do here (low in front of the gate its top
        is out of view): the vehicle's roll and pitch and the agreement between images stand in for the fifth."""
        r = self._alone(t, uv, use, min_corners=4)
        if r is None:
            return
        r = self._first(r)
        if not (use[:4].any() and use[4:].any()):                    # one square alone may be the other one: it fits as well, 0.3 m off
            if self.map_at is None or t - self.map_at[0] > 1.0 or np.linalg.norm(r[0] - self.map_at[1] + self.off * [0, 0, 1]) > MOVED:
                return                                                # unless the map has the vehicle there too
        self._start_from(t, r)

    def _start_from(self, t, r):
        """Start from the last six single-image poses, r the newest, if they agree."""
        self.starts.append((t, np.r_[r[0], r[1], r[2], r[3]], r[4]))
        self.starts = [q for q in self.starts[-6:] if q[0] > t - 1.0]
        if len(self.starts) < 6:
            return
        s = np.array([q[1] for q in self.starts])
        s[:, 3] = s[0, 3] + _wrap(s[:, 3] - s[0, 3])
        if np.ptp(s[:, :3], 0).max() > 0.35 or np.ptp(s[:, 3]) > np.radians(25):
            return
        m = np.median(s, 0)
        x = np.zeros(N)
        x[:3], x[PSI], x[MP], x[MR], x[K] = m[:3], m[3], m[4], m[5], 0.8
        sd = np.array([0.1, 0.1, 0.1, 0.3, 0.3, 0.3, np.radians(6), np.radians(3), np.radians(2), 0.25, FLOW_SD, FLOW_SD, 0.0, 0.0])
        if min(q[2] for q in self.starts) < 5:                      # sideways and heading are hard to tell apart then
            sd[[PU, PV, PSI]] = 0.2, 0.4, np.radians(25)
        if self.mount_known is not None:
            x[[MP, MR]], sd[[MP, MR]], self.locked, self.sharp = self.mount_known, np.radians(0.3), True, LOCK_AFTER
        if self.careful:
            sd[[AX, AY]] = PULL_SD
        self.x, self.C, self.t, self.last_fix = x, np.diag(sd ** 2), t, t
        self.starts = []

    def _doubt(self):
        mount = 0.0 if self.locked else np.radians(1)
        self.C = self.C + np.diag(np.array([0.3, 0.3, 0.05, 0.2, 0.2, 0.0, np.radians(5), mount, mount, 0.1, 0.0, 0.0, 0.0, 0.0]) ** 2)

    def _check(self, t, uv, use):
        """Is it lost? Compared with what the image alone says: ten images in a row that put the vehicle elsewhere, or,
        far from the gate, most corners refused for half a second. Then it forgets everything and starts again (ready is
        False until it has). Near the gate few corners are in view, and coasting on beats having no position."""
        r = self._alone(t, uv, use) if self.used < 0.7 * use.sum() else None      # one that explains the image needs no second opinion
        if self.used >= 0.7 * use.sum() and self.used >= 4:
            self.elsewhere, self.starts = 0, []
        if r is not None and self.x[PU] > 0:                   # half a turn round the vertical through the gate's centre
            r = (r[0] * np.array([-1.0, -1.0, 1.0]), _wrap(r[1] + np.pi), *r[2:])
        if r is not None:
            r = self._nearest(r)
            far = np.linalg.norm(r[0] - self.x[:3]) > 0.3 or abs(_wrap(r[1] - self.x[PSI])) > np.radians(25)
            # one image alone has a mirror twin: it does not count against a filter that explains most of the corners
            self.elsewhere = self.elsewhere + 1 if far and self.used < 0.7 * use.sum() else 0
            if self.careful and self.go_on and r[4] < SURELY and (np.linalg.norm(r[0][:2] - self.x[:2]) > 0.6 or abs(self.x[PU]) < self.beside * abs(self.x[PV])):
                self.elsewhere = 0                     # it reckons better than that: those are not this gate's corners, or its other side's
            if self.elsewhere and t - self.last_fix > 1.0 and t - self.last_map > MAP_KNOWS:         # it had not seen the gate for a while and drifted: over to where the
                self._start_from(t, r)                             # images put it, without a moment of knowing nothing in between
                if self.last_fix == t:
                    self.elsewhere, self.moved = 0, self.moved + 1
                    self.agree.clear()
                    return
            elif not self.elsewhere:
                self.starts = []
        if t - self.last_map < MAP_KNOWS:
            # the map says where it is: corners that do not fit are not corners (beside the gate, looking along it, the network
            # found some image after image, and the filter went 88 cm over to them)
            self.elsewhere, self.refused, self.starts = 0, 0, []
            self.agree.clear()
            # ... but from straight in front, with (nearly) all of them there and none that fits, what is wrong is where it thinks the
            # camera looks: learned from the first images together with a wrong height
            front = self.x[PU] < -0.5 and abs(self.x[PV]) < 0.5 * abs(self.x[PU])
            self.askew = self.askew + 1 if front and use.sum() >= (7 if self.go_on else 4) and self.used <= 2 else 0
            if self.askew >= REFUSED and not self.go_on:       # before the policy flies: begin again, now that the map says from where
                tel, n, m, at = self.tel, self.restarts + 1, self.moved, self.map_at
                self.reset()
                self.tel, self.restarts, self.moved, self.map_at, self.mount_known = tel, n, m, at, None
                return
            if self.askew >= REFUSED:
                self.askew, self.sharp, self.mounts, self.locked, self.mount_known = 0, 0, [], False, None
                j = [MP, MR]
                self.C[j, :], self.C[:, j] = 0.0, 0.0
                self.C[j, j] = np.radians([12.0, 3.0]) ** 2
            return
        self.refused = self.refused + 1 if use.sum() >= 4 and self.used < 0.5 * use.sum() else 0
        if self.go_on and self.refused >= REFUSED:
            self.refused, self.doubts = 0, self.doubts + 1
            self._doubt()
            return
        # looking elsewhere, as in every lap, what the network takes for corners is something else: nothing to disagree with
        z, depth = self._predict_uv(self.x, self._at(t)[1])
        there = ((z > 0) & (z < np.array([640.0, 480.0]))).all(1) & (depth > 0.1)
        if there.sum() < 4:
            self.agree.clear()                   # half a second of disagreement counts from when it came back into view
        if use.sum() >= 4 and there.sum() >= 4 and self.x[PU] < -0.5:
            self.agree.append(self.used / use.sum())
        if self.elsewhere >= 10 or (len(self.agree) == self.agree.maxlen and np.mean(self.agree) < 0.4):
            if self.go_on:
                self.elsewhere, self.doubts = 0, self.doubts + 1
                self.agree.clear()
                self._doubt()
                return
            tel, n, m = self.tel, self.restarts + 1, self.moved
            self.reset()
            self.tel, self.restarts, self.moved = tel, n, m
