"""Heading hold for VEL streams (pure: tested in host/tests/test_heading.py).

The stock velocity guidance (mode 2) controls yaw rate only, so with a zero yaw rate the heading drifts (measured
+9 deg in 2 s on 2026-12-04). The host closes the loop: yaw_rate = -k * (yaw - target), shortest way, clamped.
Telemetry yaw and the VEL yaw rate are both clockwise positive (NED body frame).
"""
import math


def wrap_pi(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def hold_rate(yaw, target, k=1.5, max_rate=0.5):
    """Yaw rate [rad/s, cw+] that turns yaw [rad] back to target [rad]."""
    if not (math.isfinite(yaw) and math.isfinite(target)):
        return 0.0
    r = -k * wrap_pi(yaw - target)
    return max(-max_rate, min(max_rate, r))
