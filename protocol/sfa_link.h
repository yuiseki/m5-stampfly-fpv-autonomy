/*
 * sfa_link.h — wire format of the autonomy link (host <-> bridge <-> StampFly).
 *
 * One definition shared by the vehicle app (firmware/app), the bridge firmware (firmware/bridge) and the host tests
 * (host/, via a small C program that prints golden frames). All fields little-endian, structs packed.
 *
 * Over the air every ESP-NOW payload is exactly one frame. Between host and bridge (USB serial) each frame is
 * COBS-encoded and terminated by 0x00 (see sfa_cobs_*), so a frame boundary is never ambiguous.
 *
 * Frame = header (4 bytes) + body + crc16 (2 bytes, CRC-16/CCITT-FALSE over header+body).
 * The magic 'S','A' keeps these frames apart from the stock 14-byte ControlPacket and 11-byte pairing packet.
 */
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SFA_MAGIC0 0x53 /* 'S' */
#define SFA_MAGIC1 0x41 /* 'A' */
#define SFA_VERSION 1
#define SFA_MAX_FRAME 250 /* ESP-NOW v1 payload limit */

/* frame types: host -> vehicle 0x0x, vehicle -> host 0x8x, bridge-local 0x4x */
enum {
    SFA_T_VEL = 0x01,      /* velocity setpoint, stream at ~50 Hz while flying */
    SFA_T_ACTION = 0x02,   /* takeoff / land / hover / emergency */
    SFA_T_TEXT = 0x03,     /* any Tello-style API line (e.g. "go 50 0 0 30"), executed by the stock ApiTask */
    SFA_T_PING = 0x04,     /* clock sync: vehicle answers with PONG */
    SFA_T_BENCH = 0x05,    /* bench motor test (props off): disarmed on the ground only, stops on link silence */
    SFA_T_STICK = 0x06,    /* Angle-mode sticks (what a transmitter sends), stream at ~50 Hz while FLYING */
    SFA_T_GUIDE = 0x07,    /* tilt and yaw as STICK, but a climb rate the vehicle holds by itself; ~50 Hz while FLYING */
    SFA_T_TELEM = 0x81,    /* telemetry, ~50 Hz */
    SFA_T_ACK = 0x82,      /* receipt of VEL/ACTION/TEXT (whether the app accepted it, not the flight outcome) */
    SFA_T_PONG = 0x84,
    SFA_T_BRIDGE = 0x41,   /* bridge status to the host (never on air) */
};

enum {
    SFA_ACT_TAKEOFF = 1,
    SFA_ACT_LAND = 2,
    SFA_ACT_HOVER = 3,     /* zero velocity now */
    SFA_ACT_EMERGENCY = 4, /* motors off immediately: the only action that stops the motors in the air */
};

enum { /* SfaAck.result */
    SFA_ACK_OK = 0,
    SFA_ACK_REJECTED_STATE = 1, /* e.g. VEL while not FLYING */
    SFA_ACK_BAD_ARG = 2,
    SFA_ACK_BUSY = 3,           /* API injection ring full */
};

/* SfaTelem.flags */
#define SFA_TF_ARMED 0x01
#define SFA_TF_FLYING 0x02
#define SFA_TF_LINK_HOVER 0x04 /* failsafe stage 1 active: no command for >= hover timeout, holding */
#define SFA_TF_LINK_LAND 0x08  /* failsafe stage 2 issued: no command for >= land timeout, landing */
#define SFA_TF_VEL_ACTIVE 0x10 /* a velocity setpoint from the link is currently driving the guidance */
#define SFA_TF_BENCH 0x20      /* a bench motor test started over the link is running */
#define SFA_TF_STICK_ACTIVE 0x40  /* sticks from the link are flying the vehicle (STABILIZE) */
#define SFA_TF_STICK_INHIBIT 0x80 /* stick mode was left by a guard (height limits); STICK is ignored until a
                                     HOVER action */

#define SFA_BENCH_ALL 0xFF        /* SfaBench.motor: all four; 1..4 = M1..M4; 0 = stop */
#define SFA_BENCH_MAX_MS 30000u   /* longer requests are cut to this */
#define SFA_BENCH_MIN_MS 100u

typedef struct __attribute__((packed)) {
    uint8_t magic0, magic1, version, type;
} SfaHeader;

typedef struct __attribute__((packed)) {
    SfaHeader h;
    uint16_t seq;
    float vx, vy, vz; /* body frame: forward, right, up [m/s] */
    float yaw_rate;   /* clockwise positive [rad/s] */
    uint16_t crc;
} SfaVel;

typedef struct __attribute__((packed)) {
    SfaHeader h;
    uint16_t seq;
    uint8_t action;
    uint16_t crc;
} SfaAction;

/* Sticks as the stock transmitter path reads them after normalisation and before the deadband (sf_command):
   STABILIZE, tilt = stick * 30 deg, yaw rate = stick * 5 rad/s, thrust = throttle * full thrust. */
typedef struct __attribute__((packed)) {
    SfaHeader h;
    uint16_t seq;
    float throttle;         /* [0, 1] direct thrust */
    float roll, pitch, yaw; /* [-1, 1]: roll right, pitch nose up, yaw clockwise positive */
    uint16_t crc;
} SfaStick;

/* What an autonomous pilot commands: the tilt and the yaw rate as in STICK, and instead of the thrust a climb rate that the
   vehicle's own 400 Hz loop holds (the stock ALT_HOLD), so that a late or wrong command cannot let it drop. */
typedef struct __attribute__((packed)) {
    SfaHeader h;
    uint16_t seq;
    float climb; /* [m/s], up positive, limited to SFA_GUIDE_CLIMB_MAX */
    float roll;
    float pitch;
    float yaw;
    uint16_t crc;
} SfaGuide;
#define SFA_GUIDE_CLIMB_MAX 0.5f /* [m/s] the stock altitude.climb_rate and altitude.descent_rate */

typedef struct __attribute__((packed)) {
    SfaHeader h;
    uint16_t seq;
    uint8_t motor;        /* 1..4, SFA_BENCH_ALL, or 0 = stop */
    uint8_t duty_pct;     /* 0..100 */
    uint16_t duration_ms; /* clamped to SFA_BENCH_MIN_MS..SFA_BENCH_MAX_MS */
    uint16_t crc;
} SfaBench;

#define SFA_TEXT_MAX 64
typedef struct __attribute__((packed)) {
    SfaHeader h;
    uint16_t seq;
    uint8_t len;
    char text[SFA_TEXT_MAX]; /* only len bytes are sent; crc follows the text directly */
} SfaTextHead;

typedef struct __attribute__((packed)) {
    SfaHeader h;
    uint16_t seq;
    uint32_t host_us; /* opaque to the vehicle, echoed back */
    uint16_t crc;
} SfaPing;

typedef struct __attribute__((packed)) {
    SfaHeader h;
    uint16_t seq;
    uint32_t host_us;
    uint32_t dev_rx_us; /* vehicle esp_timer when the PING arrived */
    uint32_t dev_tx_us; /* vehicle esp_timer when the PONG was sent */
    uint16_t crc;
} SfaPong;

typedef struct __attribute__((packed)) {
    SfaHeader h;
    uint16_t seq;
    uint8_t ref_type; /* type of the acknowledged frame */
    uint16_t ref_seq;
    uint8_t result;
    uint16_t crc;
} SfaAck;

typedef struct __attribute__((packed)) {
    SfaHeader h;
    uint16_t seq;
    uint32_t t_us;          /* vehicle esp_timer at the estimate used below */
    uint8_t state;          /* sf::FlightState */
    uint8_t mode;           /* sf::FlightMode */
    uint8_t flags;          /* SFA_TF_* */
    uint8_t battery_pct;
    uint16_t battery_mv;
    uint16_t last_cmd_seq;  /* seq of the newest VEL/ACTION/TEXT received */
    uint16_t cmd_age_ms;    /* time since that command (saturates at 65535) */
    float pos[3];           /* estimated position NED [m] */
    float vel[3];           /* estimated velocity NED [m/s] */
    float att[3];           /* roll, pitch, yaw [rad] */
    float gyro[3];          /* body rates [rad/s] */
    float accel[3];         /* body acceleration [m/s^2] */
    uint16_t tof_bottom_mm; /* 0 = no valid range */
    uint16_t motor[4];      /* duty 0..1000 */
    int8_t rssi;            /* of the last frame received from the bridge [dBm], 0 = none yet */
    /* controller internals, to explain the vertical behaviour seen on the first flight (2026-12-04) */
    uint8_t arm_block;      /* sf::ArmBlock: why ARM is refused now (0 = none) */
    uint8_t guid_mode;      /* sf::command_target mode: 0 none, 1 position, 2 velocity */
    uint8_t ctrl_bits;      /* bit0 controller guidance_active, bit1 takeoff_reached */
    float guid_alt_m;       /* guidance target altitude (-NED z) [m], mode 1 */
    float throttle_axis;    /* sf::command_setpoint.throttle_axis [-1..1] (pilot vertical; 0 = hold) */
    float thrust_n;         /* sf::control_output.thrust [N] */
    float ctrl_vz_up;       /* sf::controller_status.vertical_velocity_up [m/s] */
    /* raw optical flow and gyro since the previous TELEM, to split where the flow velocity is lost (2026-12-04) */
    int16_t flow_dx, flow_dy; /* PMW3901 counts summed over every 100 Hz sample (saturating) */
    uint8_t flow_n;           /* flow samples summed (0 = none: dx, dy, squal are 0) */
    uint8_t flow_squal;       /* lowest surface quality among them */
    float gyro_avg[2];        /* raw gyro x, y averaged over the same interval [rad/s], body FRD */
    uint8_t gyro_n;           /* gyro samples averaged (0 = none) */
    /* raw vertical accel over the same interval and the ESKF's accel bias, to see the vibration behind the vz spikes
       that began with the XIAO on board (2026-12-05) */
    float accel_z_avg, accel_z_std; /* raw accel z [m/s^2], body FRD: mean and standard deviation of every sample */
    float accel_z_min, accel_z_max; /* lowest and highest of them */
    uint8_t accel_n;                /* accel samples (0 = none: the four above are 0) */
    float accel_bias_z;             /* sf::StateEstimate.accel_bias[2] [m/s^2], body FRD */
    /* raw accel x, y over the same interval: does the vibration shift the axes without gravity too? (2026-12-05) */
    float accel_xy_avg[2];          /* mean of every sample [m/s^2], body FRD (0 when accel_n is 0) */
    float accel_xy_std[2];          /* standard deviation of every sample [m/s^2] */
    uint16_t crc;
} SfaTelem;

typedef struct __attribute__((packed)) {
    SfaHeader h;
    uint16_t seq;
    uint8_t channel;
    uint8_t peer_mac[6];  /* vehicle the bridge talks to; all zero while discovering */
    uint32_t tx_ok, tx_fail, rx_frames, rx_bad;
    uint16_t crc;
} SfaBridge;

/* ------------------------------------------------------------------ helpers */

static inline uint16_t sfa_crc16(const uint8_t* p, size_t n)
{ /* CRC-16/CCITT-FALSE: poly 0x1021, init 0xFFFF, no reflection, no xorout */
    uint16_t c = 0xFFFF;
    for (size_t i = 0; i < n; i++) {
        c ^= (uint16_t)p[i] << 8;
        for (int b = 0; b < 8; b++) c = (c & 0x8000) ? (uint16_t)((c << 1) ^ 0x1021) : (uint16_t)(c << 1);
    }
    return c;
}

static inline void sfa_header(SfaHeader* h, uint8_t type)
{
    h->magic0 = SFA_MAGIC0;
    h->magic1 = SFA_MAGIC1;
    h->version = SFA_VERSION;
    h->type = type;
}

/* Seal a frame of total length n (crc in the last two bytes). Returns n. */
static inline size_t sfa_seal(void* frame, size_t n)
{
    uint8_t* p = (uint8_t*)frame;
    uint16_t c = sfa_crc16(p, n - 2);
    p[n - 2] = (uint8_t)(c & 0xFF);
    p[n - 1] = (uint8_t)(c >> 8);
    return n;
}

/* Expected total length for a fixed-size type, 0 for TEXT (variable) or unknown. */
static inline size_t sfa_fixed_len(uint8_t type)
{
    switch (type) {
    case SFA_T_VEL: return sizeof(SfaVel);
    case SFA_T_ACTION: return sizeof(SfaAction);
    case SFA_T_PING: return sizeof(SfaPing);
    case SFA_T_BENCH: return sizeof(SfaBench);
    case SFA_T_STICK: return sizeof(SfaStick);
    case SFA_T_GUIDE: return sizeof(SfaGuide);
    case SFA_T_TELEM: return sizeof(SfaTelem);
    case SFA_T_ACK: return sizeof(SfaAck);
    case SFA_T_PONG: return sizeof(SfaPong);
    case SFA_T_BRIDGE: return sizeof(SfaBridge);
    default: return 0;
    }
}

/* Validate magic, version, length and crc. Returns the frame type, or -1. */
static inline int sfa_check(const void* frame, size_t n)
{
    const uint8_t* p = (const uint8_t*)frame;
    if (n < sizeof(SfaHeader) + 2 || n > SFA_MAX_FRAME) return -1;
    if (p[0] != SFA_MAGIC0 || p[1] != SFA_MAGIC1 || p[2] != SFA_VERSION) return -1;
    uint8_t t = p[3];
    if (t == SFA_T_TEXT) {
        if (n < sizeof(SfaHeader) + 3 + 2) return -1;
        uint8_t len = p[6];
        if (len > SFA_TEXT_MAX || n != sizeof(SfaHeader) + 3 + len + 2) return -1;
    } else {
        size_t want = sfa_fixed_len(t);
        if (want == 0 || n != want) return -1;
    }
    uint16_t c = (uint16_t)(p[n - 2] | (p[n - 1] << 8));
    return c == sfa_crc16(p, n - 2) ? t : -1;
}

/* COBS: encode n bytes into out (needs n + n/254 + 1 bytes), no trailing 0. Returns encoded length. */
static inline size_t sfa_cobs_encode(const uint8_t* in, size_t n, uint8_t* out)
{
    size_t r = 0, w = 1, code_at = 0;
    uint8_t code = 1;
    while (r < n) {
        if (in[r] == 0) {
            out[code_at] = code;
            code = 1;
            code_at = w++;
            r++;
        } else {
            out[w++] = in[r++];
            if (++code == 0xFF) {
                out[code_at] = code;
                code = 1;
                code_at = w++;
            }
        }
    }
    out[code_at] = code;
    return w;
}

/* COBS decode (input without the trailing 0). Returns decoded length, or 0 on malformed input. */
static inline size_t sfa_cobs_decode(const uint8_t* in, size_t n, uint8_t* out)
{
    size_t r = 0, w = 0;
    while (r < n) {
        uint8_t code = in[r];
        if (code == 0) return 0;
        r++;
        for (uint8_t i = 1; i < code; i++) {
            if (r >= n) return 0;
            out[w++] = in[r++];
        }
        if (code != 0xFF && r < n) out[w++] = 0;
    }
    return w;
}

#ifdef __cplusplus
}
#endif
