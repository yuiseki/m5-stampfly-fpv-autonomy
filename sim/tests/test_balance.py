"""scripts/balance.py on the commands of the firmware's own mixer for a known centre of mass."""
import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from balance import balance  # noqa: E402
from stampfly_fpv import config, vehicle as V  # noqa: E402


def test_the_centre_of_mass_and_the_yaw_torque_come_back():
    v = config.load(overrides=["vehicle.com_offset=[0.003,-0.002,0.0]"])["vehicle"]
    p = V.params_from_config(v)
    f = jnp.array([0.0, 0.0, -p.mass * V.G / 4])
    pull = jnp.sum(jnp.cross(V.rotor_positions(p) - p.com, jnp.tile(f, (4, 1))), axis=0)       # what equal motors would do to it
    motors = V.mixer(p, p.mass * V.G, jnp.array([-pull[0], -pull[1], -3e-4]))                  # and 3e-4 N m from outside
    duty = np.asarray(V.thrust_to_duty(p, motors, 3.7))
    rows = [dict(state="FLYING", phase="hold", battery_mv="3700", **{f"m{i + 1}": str(1000 * d) for i, d in enumerate(duty)})] * 100
    ahead, right, turn = balance(rows, v)
    assert ahead == pytest.approx(0.003, abs=1e-4) and right == pytest.approx(-0.002, abs=1e-4) and turn == pytest.approx(3e-4, abs=1e-5)
    assert balance(rows[:40], v) is None
