"""sfa frames in Python. Must stay byte-identical to protocol/sfa_link.h (checked against C golden frames)."""
import math
import struct
from dataclasses import dataclass, field

MAGIC = b"SA"
VERSION = 1
T_VEL, T_ACTION, T_TEXT, T_PING, T_BENCH, T_STICK, T_GUIDE = 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07
T_TELEM, T_ACK, T_PONG, T_BRIDGE = 0x81, 0x82, 0x84, 0x41
ACT_TAKEOFF, ACT_LAND, ACT_HOVER, ACT_EMERGENCY = 1, 2, 3, 4
BENCH_ALL = 0xFF  # bench motor: 1..4 = M1..M4, 0 = stop
ACK_RESULTS = {0: "ok", 1: "rejected_state", 2: "bad_arg", 3: "busy"}
TF_ARMED, TF_FLYING, TF_LINK_HOVER, TF_LINK_LAND, TF_VEL_ACTIVE = 0x01, 0x02, 0x04, 0x08, 0x10
TF_BENCH, TF_STICK_ACTIVE, TF_STICK_INHIBIT = 0x20, 0x40, 0x80
TEXT_MAX = 64
FLIGHT_STATES = ["INIT", "IDLE_GROUND", "IDLE_HELD", "ARMED_GROUND", "TAKEOFF", "FLYING", "LANDING", "FLIP"]
FLIGHT_MODES = ["ACRO", "STABILIZE", "ALT_HOLD", "POS_HOLD"]

_TELEM = struct.Struct("<HIBBBBHHH15fH4HbBBB4fhhBB2fB4fBf4fH")  # after the 4-byte header, crc included
_BRIDGE = struct.Struct("<HB6s4IH")


def crc16(data: bytes) -> int:
    c = 0xFFFF
    for b in data:
        c ^= b << 8
        for _ in range(8):
            c = ((c << 1) ^ 0x1021) & 0xFFFF if c & 0x8000 else (c << 1) & 0xFFFF
    return c


def _seal(body: bytes) -> bytes:
    return body + struct.pack("<H", crc16(body))


def _hdr(t: int) -> bytes:
    return MAGIC + bytes([VERSION, t])


def vel(seq, vx, vy, vz, yaw_rate) -> bytes:
    """Body frame: forward, right, up [m/s]; yaw rate clockwise [rad/s]."""
    return _seal(_hdr(T_VEL) + struct.pack("<H4f", seq & 0xFFFF, vx, vy, vz, yaw_rate))


GUIDE_CLIMB_MAX = 0.5       # [m/s]


def guide(seq, climb, roll, pitch, yaw) -> bytes:
    """Tilt and yaw as in stick(), and a climb rate [m/s] (up positive) that the vehicle holds by itself."""
    return _seal(_hdr(T_GUIDE) + struct.pack("<H4f", seq & 0xFFFF, climb, roll, pitch, yaw))


def stick(seq, throttle, roll, pitch, yaw) -> bytes:
    """Angle-mode sticks: throttle [0, 1] (direct thrust), roll right / pitch nose up / yaw clockwise in [-1, 1]."""
    return _seal(_hdr(T_STICK) + struct.pack("<H4f", seq & 0xFFFF, throttle, roll, pitch, yaw))


def action(seq, act) -> bytes:
    return _seal(_hdr(T_ACTION) + struct.pack("<HB", seq & 0xFFFF, act))


def text(seq, line: str) -> bytes:
    b = line.encode("ascii")
    if not 0 < len(b) <= TEXT_MAX or any(c < 0x20 or c > 0x7E for c in b):
        raise ValueError("one printable ASCII line of 1..64 characters")
    return _seal(_hdr(T_TEXT) + struct.pack("<HB", seq & 0xFFFF, len(b)) + b)


def bench(seq, motor, duty_pct, duration_ms) -> bytes:
    """Bench motor test (props off). The vehicle accepts it only disarmed on the ground and stops it on link silence."""
    return _seal(_hdr(T_BENCH) + struct.pack("<HBBH", seq & 0xFFFF, motor, duty_pct, min(duration_ms, 0xFFFF)))


def ping(seq, host_us) -> bytes:
    return _seal(_hdr(T_PING) + struct.pack("<HI", seq & 0xFFFF, host_us & 0xFFFFFFFF))


@dataclass
class Frame:
    type: str
    seq: int
    raw: bytes = field(repr=False, default=b"")
    fields: dict = field(default_factory=dict)

    def __getattr__(self, k):
        try:
            return self.__dict__["fields"][k]
        except KeyError:
            raise AttributeError(k) from None


def parse(f: bytes):
    """Validate and decode one frame; None if malformed."""
    if len(f) < 6 or f[:2] != MAGIC or f[2] != VERSION:
        return None
    if struct.unpack_from("<H", f, len(f) - 2)[0] != crc16(f[:-2]):
        return None
    t, body = f[3], f[4:]
    try:
        if t == T_TELEM:
            if len(body) != _TELEM.size:
                return None
            v = _TELEM.unpack(body)
            seq, t_us, state, mode, flags, pct, mv, last_seq, age = v[:9]
            fl = v[9:24]
            tof, motor, rssi = v[24], tuple(v[25:29]), v[29]
            arm_block, guid_mode, cbits, guid_alt, thr_axis, thrust, cvz = v[30:37]
            fdx, fdy, fn, fsq, gax, gay, gn = v[37:44]
            az_avg, az_std, az_min, az_max, an, abz = v[44:50]
            axy_avg, axy_std = list(v[50:52]), list(v[52:54])
            return Frame("telem", seq, f, dict(
                t_us=t_us, state=state, mode=mode, flags=flags, battery_pct=pct, battery_mv=mv,
                last_cmd_seq=last_seq, cmd_age_ms=age, pos=list(fl[0:3]), vel=list(fl[3:6]), att=list(fl[6:9]),
                gyro=list(fl[9:12]), accel=list(fl[12:15]), tof_bottom_mm=tof, motor=motor, rssi=rssi,
                arm_block=arm_block, guid_mode=guid_mode, guidance_active=bool(cbits & 1),
                takeoff_reached=bool(cbits & 2), guid_alt_m=guid_alt, throttle_axis=thr_axis, thrust_n=thrust,
                ctrl_vz_up=cvz, flow_dx=fdx, flow_dy=fdy, flow_n=fn, flow_squal=fsq, gyro_avg=[gax, gay], gyro_n=gn,
                accel_z_avg=az_avg, accel_z_std=az_std, accel_z_min=az_min, accel_z_max=az_max, accel_n=an,
                accel_bias_z=abz, accel_xy_avg=axy_avg, accel_xy_std=axy_std,
                armed=bool(flags & TF_ARMED), flying=bool(flags & TF_FLYING),
                stick_active=bool(flags & TF_STICK_ACTIVE), stick_inhibit=bool(flags & TF_STICK_INHIBIT),
                state_name=FLIGHT_STATES[state] if state < len(FLIGHT_STATES) else str(state),
                mode_name=FLIGHT_MODES[mode] if mode < len(FLIGHT_MODES) else str(mode)))
        if t == T_ACK and len(body) == 8:
            seq, ref_type, ref_seq, result, _ = struct.unpack("<HBHBH", body)
            return Frame("ack", seq, f, dict(ref_type=ref_type, ref_seq=ref_seq, result=result,
                                             result_name=ACK_RESULTS.get(result, str(result))))
        if t == T_PONG and len(body) == 16:
            seq, host_us, rx, tx, _ = struct.unpack("<HIIIH", body)
            return Frame("pong", seq, f, dict(host_us=host_us, dev_rx_us=rx, dev_tx_us=tx))
        if t == T_BRIDGE and len(body) == _BRIDGE.size:
            seq, ch, mac, tx_ok, tx_fail, rx_frames, rx_bad, _ = _BRIDGE.unpack(body)
            return Frame("bridge", seq, f, dict(channel=ch, peer=":".join(f"{b:02x}" for b in mac),
                                                tx_ok=tx_ok, tx_fail=tx_fail, rx_frames=rx_frames, rx_bad=rx_bad))
        if t == T_VEL and len(body) == 20:
            seq, *v = struct.unpack("<H4fH", body)[:5]
            return Frame("vel", seq, f, dict(vx=v[0], vy=v[1], vz=v[2], yaw_rate=v[3]))
        if t == T_STICK and len(body) == 20:
            seq, *v = struct.unpack("<H4fH", body)[:5]
            return Frame("stick", seq, f, dict(throttle=v[0], roll=v[1], pitch=v[2], yaw=v[3]))
        if t == T_GUIDE and len(body) == 20:
            seq, *v = struct.unpack("<H4fH", body)[:5]
            return Frame("guide", seq, f, dict(climb=v[0], roll=v[1], pitch=v[2], yaw=v[3]))
        if t == T_ACTION and len(body) == 5:
            seq, act, _ = struct.unpack("<HBH", body)
            return Frame("action", seq, f, dict(action=act))
        if t == T_TEXT and len(body) >= 5:
            seq, n = struct.unpack_from("<HB", body)
            if len(body) != 3 + n + 2:
                return None
            return Frame("text", seq, f, dict(text=body[3:3 + n].decode("ascii")))
        if t == T_BENCH and len(body) == 8:
            seq, motor, duty, ms, _ = struct.unpack("<HBBHH", body)
            return Frame("bench", seq, f, dict(motor=motor, duty_pct=duty, duration_ms=ms))
        if t == T_PING and len(body) == 8:
            seq, host_us, _ = struct.unpack("<HIH", body)
            return Frame("ping", seq, f, dict(host_us=host_us))
    except (struct.error, UnicodeDecodeError):
        return None
    return None


def cobs_encode(data: bytes) -> bytes:
    out, block = bytearray(), bytearray()
    for b in data:
        if b == 0:
            out += bytes([len(block) + 1]) + block
            block = bytearray()
        else:
            block.append(b)
            if len(block) == 254:
                out += b"\xff" + block
                block = bytearray()
    out += bytes([len(block) + 1]) + block
    return bytes(out)


def cobs_decode(enc: bytes):
    out, i = bytearray(), 0
    while i < len(enc):
        code = enc[i]
        if code == 0 or i + code > len(enc):
            return None
        out += enc[i + 1:i + code]
        i += code
        if code != 0xFF and i < len(enc):
            out.append(0)
    return bytes(out)


class Deframer:
    """Byte stream from the bridge -> list of complete raw frames (COBS, 0x00-terminated). Garbage is skipped."""

    def __init__(self):
        self.buf = bytearray()

    def feed(self, data: bytes):
        frames = []
        for b in data:
            if b:
                if len(self.buf) < 1024:
                    self.buf.append(b)
                continue
            dec = cobs_decode(bytes(self.buf)) if self.buf else None
            self.buf.clear()
            if dec and parse(dec) is not None:
                frames.append(dec)
        return frames


def finite(*xs):
    return all(math.isfinite(x) for x in xs)
