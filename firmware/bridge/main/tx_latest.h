/* What to send to the vehicle next. One frame is given to the radio at a time, and of the setpoints (velocity, sticks) and
 * pings that come in meanwhile only the newest is kept: on a bad moment of the radio the driver repeats every frame many
 * times, and a queue in front of it made the vehicle fly on sticks that were up to a second old (2026-12-27). Actions
 * (take off, hover, land ...) are all sent, in order, before the setpoints, and drop the setpoints from before them.
 * Host-testable: no ESP-IDF here. The caller locks. */
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "sfa_link.h"

#define TX_ACTIONS 8
#define TX_TIMEOUT_MS 1000 /* no word from the driver about the last frame for this long: go on. Longer than its retries: at 100
                              frames piled up in it on a bad link, and the vehicle got orders that were seconds old */
#define TX_REPEATS 4       /* a setpoint is sent this often, unless a newer one comes: broadcast, so nothing is retried and waited for */
#define TX_SPACING_MS 4

typedef struct {
    uint8_t len;
    uint8_t data[SFA_MAX_FRAME];
} tx_frame_t;

typedef struct {
    tx_frame_t action[TX_ACTIONS]; /* [0] is the oldest */
    uint8_t n;
    tx_frame_t latest; /* len 0: none */
    tx_frame_t again;  /* the setpoint sent last */
    uint8_t left;      /* so many times more */
    bool busy;         /* the radio has a frame */
    uint32_t since_ms; /* since then */
    uint32_t dropped;  /* setpoints that a newer one or an action replaced */
} tx_latest_t;

static inline void tx_reset(tx_latest_t* q) { memset(q, 0, sizeof *q); }

static inline void tx_put(tx_latest_t* q, const uint8_t* frame, uint8_t n)
{
    const uint8_t type = frame[3];
    if (q->latest.len) q->dropped++;
    q->latest.len = 0;
    q->left = 0;
    if (type == SFA_T_VEL || type == SFA_T_STICK || type == SFA_T_GUIDE || type == SFA_T_PING) {
        memcpy(q->latest.data, frame, n);
        q->latest.len = n;
        return;
    }
    if (type == SFA_T_ACTION && frame[offsetof(SfaAction, action)] == SFA_ACT_EMERGENCY) q->n = 0;
    for (int i = 0; i < q->n; i++) /* the host repeats an action until it is acknowledged */
        if (q->action[i].len == n && memcmp(q->action[i].data, frame, n) == 0) return;
    if (q->n == TX_ACTIONS) memmove(&q->action[0], &q->action[1], sizeof q->action[0] * --q->n);
    memcpy(q->action[q->n].data, frame, n);
    q->action[q->n++].len = n;
}

/* The next frame for the radio, if it is free and there is one. */
static inline bool tx_next(tx_latest_t* q, uint32_t now_ms, tx_frame_t* out)
{
    if (q->busy && now_ms - q->since_ms <= TX_TIMEOUT_MS) return false;
    q->busy = false;
    if (q->n) {
        *out = q->action[0];
        memmove(&q->action[0], &q->action[1], sizeof q->action[0] * --q->n);
    } else if (q->latest.len) {
        *out = q->again = q->latest;
        q->latest.len = 0;
        q->left = out->data[3] == SFA_T_PING ? 0 : TX_REPEATS - 1; /* every PING asks for an answer: once will do */
    } else if (q->left && now_ms - q->since_ms >= TX_SPACING_MS) {
        *out = q->again;
        q->left--;
    } else {
        return false;
    }
    q->busy = true;
    q->since_ms = now_ms;
    return true;
}

/* Setpoints and pings go to everyone, which the radio sends once and does not wait about; an action must arrive. */
static inline bool tx_broadcast(const tx_frame_t* f)
{
    const uint8_t t = f->data[3];
    return t == SFA_T_VEL || t == SFA_T_STICK || t == SFA_T_GUIDE || t == SFA_T_PING;
}

/* The driver is done with the frame, whether the vehicle got it or not. */
static inline void tx_done(tx_latest_t* q) { q->busy = false; }
