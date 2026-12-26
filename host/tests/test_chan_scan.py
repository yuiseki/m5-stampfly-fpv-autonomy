"""The bridge's choice of the vehicle's channel (firmware/bridge/main/chan_scan.h), compiled for this computer."""
import ctypes
import subprocess
from pathlib import Path

import pytest

HEADER = Path(__file__).resolve().parents[2] / "firmware" / "bridge" / "main" / "chan_scan.h"
WRAP = """
#include "%s"
/* rssi[1..13]: what is heard on each channel once the vehicle is on, which is from dwell number `on`; the channel the
 * scan ends on, 0 if it hears nothing in 60 dwells */
int scan(const signed char* rssi, int on) {
    chan_scan_t s; chan_scan_reset(&s);
    uint8_t ch = 1; bool stay = false;
    for (int i = 0; i < 60; i++) {
        if (i >= on && rssi[ch] > -128) { chan_scan_heard(&s, ch, rssi[ch] - 5); chan_scan_heard(&s, ch, rssi[ch]); }
        ch = chan_scan_next(&s, ch, &stay);
        if (stay) return ch;
    }
    return 0;
}
"""


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    d = tmp_path_factory.mktemp("c")
    (d / "w.c").write_text(WRAP % HEADER)
    subprocess.run(["cc", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-o", str(d / "w.so"), str(d / "w.c")], check=True)
    lib = ctypes.CDLL(str(d / "w.so"))
    return lambda heard, on=0: lib.scan((ctypes.c_byte * 14)(*[heard.get(c, -128) for c in range(14)]), on)


@pytest.mark.parametrize("ch", range(1, 14))
def test_a_close_vehicle_heard_on_the_neighbours_too(scan, ch):
    assert scan({c: -35 - 15 * abs(c - ch) for c in range(ch - 2, ch + 3) if 1 <= c <= 13}) == ch


@pytest.mark.parametrize("ch", range(1, 14))
def test_a_vehicle_switched_on_at_any_moment_of_the_scan(scan, ch):
    heard = {c: -35 - 15 * abs(c - ch) for c in range(ch - 1, ch + 2) if 1 <= c <= 13}
    assert [scan(heard, on) for on in range(26)] == [ch] * 26


@pytest.mark.parametrize("ch", (1, 7, 13))
def test_a_far_vehicle_heard_on_its_own_channel_only(scan, ch):
    assert scan({ch: -80}) == ch


def test_silence(scan):
    assert scan({}) == 0
