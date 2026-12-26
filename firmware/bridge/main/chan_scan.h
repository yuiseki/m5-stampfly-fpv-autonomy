/* Which channel the vehicle is on. A close transmitter is also heard on the channels next to its own, only weaker, so
 * the first channel it is heard on may be the wrong one: go on until the next two are no louder, then take the loudest. If
 * that is the first one it was heard on, listen on the one below as well: the vehicle may have been switched on only then.
 * Host-testable: no ESP-IDF here. */
#pragma once
#include <stdbool.h>
#include <stdint.h>

#define CHAN_MAX 13
#define CHAN_SILENT (-128)

typedef struct {
    int8_t rssi[CHAN_MAX + 1]; /* the strongest frame heard on channel 1..13 [dBm] */
    uint8_t first;             /* the first channel it was heard on */
    bool back;                 /* listening on the channel below that one */
} chan_scan_t;

static inline void chan_scan_reset(chan_scan_t* s)
{
    for (int c = 0; c <= CHAN_MAX; c++) s->rssi[c] = CHAN_SILENT;
    s->first = 0;
    s->back = false;
}

static inline void chan_scan_heard(chan_scan_t* s, uint8_t ch, int8_t rssi)
{
    if (ch >= 1 && ch <= CHAN_MAX && rssi > s->rssi[ch]) s->rssi[ch] = rssi;
}

/* After listening on ch (a scan starts at 1 and goes up): the channel to listen on next. *stay: it is the vehicle's. */
static inline uint8_t chan_scan_next(chan_scan_t* s, uint8_t ch, bool* stay)
{
    uint8_t best = 0;
    for (uint8_t c = 1; c <= CHAN_MAX; c++)
        if (s->rssi[c] > s->rssi[best]) best = c;
    if (best && !s->first) s->first = best;
    *stay = false;
    if (!best || (ch < best + 2 && ch < CHAN_MAX && !s->back)) return ch % CHAN_MAX + 1;
    if (best == s->first && best > 1 && !s->back) { /* switched on after the scan had passed the channel below? */
        s->back = true;
        return best - 1;
    }
    *stay = true;
    return best;
}
