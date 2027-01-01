"""Closed loop against the StampFly Ecosystem SILS: the unmodified vehicle firmware with this repository's vehicle
app (firmware/app) on the MuJoCo plant, stepped in lockstep from Python.

The executable is build/sils-app/emu_vehicle (sim/sils_app/build.sh). Its scripted bridge (sim/sils_app/app_sim.cpp)
blocks on a pipe once per step, and the SILS clock is virtual, so the simulation advances only when step() says so.
The frames exchanged are the real ones (host/sfa/proto.py, protocol/sfa_link.h): what step() delivers is what the
ESP-NOW bridge would put on the air, and what it returns is what the vehicle app transmitted.

    with SilsVehicle() as v:
        v.step([proto.action(1, proto.ACT_TAKEOFF)])
        while v.telem.state_name != "FLYING":
            v.step([proto.ping(v.seq(), 0)])
        v.step([proto.stick(v.seq(), 0.55, 0, 0, 0)])     # truth in v.truth, telemetry in v.telem

Nothing here talks to hardware.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "host"))
from sfa import proto  # noqa: E402


# what the author's vehicle has set (docs/flying.md) and has learned: its hover thrust, 0.50 N, against the stock vehicle's 0.363
AUTHORS_PARAMS = "altitude.vel.kp 0.24\neskf.gate.tof_innov 0.7\nhover.thrust_corr 1.40\n"


class SilsVehicle:
    def __init__(self, exe=None, noise="off", seed=1, env=None, mem="4G", cpu="200%", duration_s=3600, log=None, mass=None):
        self.exe = Path(exe or os.environ.get("SILS_EXE") or REPO / "build" / "sils-app" / "emu_vehicle")      # SILS_EXE: another build of it, to compare
        if not self.exe.exists():
            raise RuntimeError(f"{self.exe} not found: run sim/sils_app/build.sh")
        sils = REPO / "ecosystem" / "simulator" / "sils"
        self.dir = tempfile.mkdtemp(prefix="sfasim-")
        self.to_host, self.from_host = os.path.join(self.dir, "to_host"), os.path.join(self.dir, "from_host")
        os.mkfifo(self.to_host)
        os.mkfifo(self.from_host)
        e = {"SFASIM_TO_HOST": self.to_host, "SFASIM_FROM_HOST": self.from_host, "SILS_EMU_UNPAIRED": "1",
             "SILS_EMU_NOISE": noise,       # off, n0, n1 or n2 (emu_main.cpp)
             "SILS_EMU_SEED": str(seed),
             "LD_LIBRARY_PATH": str(self.exe.parent / "lib")}
        e.update(env or {})
        model = sils / "models" / "stampfly.xml"
        if mass:                                 # [kg] the vehicle with what it carries, its inertia in proportion
            xml = model.read_text().replace('meshdir="../../shared/assets/meshes/parts"', f'meshdir="{sils.parent / "shared" / "assets" / "meshes" / "parts"}"')
            m = re.search(r'mass="([0-9.]+)" diaginertia="([^"]+)"', xml)
            f = mass / float(m[1])
            xml = xml.replace(m[0], f'mass="{mass:.5f}" diaginertia="{" ".join(f"{f * float(i):.4e}" for i in m[2].split())}"')
            model = Path(self.dir) / "stampfly.xml"
            model.write_text(xml)
        cmd = [str(self.exe), str(model), str(int(duration_s * 1e6))]
        if shutil.which("systemd-run"):          # a ceiling on its memory and CPU where there is one (macOS has none)
            cmd = ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={mem}", "-p", "MemorySwapMax=0",
                   "-p", f"CPUQuota={cpu}"] + [f"--setenv={k}={v}" for k, v in e.items()] + ["--"] + cmd
        self.log = open(log or os.path.join(self.dir, "console.log"), "w")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, cwd=REPO / "ecosystem", env={**os.environ, **e})
        self._rx = open(self.to_host, "r")       # blocks until the bridge task opens its end
        self._tx = open(self.from_host, "w")
        self._seq = 0
        self.truth = None
        self.telem = None
        self.acks = []
        self.frames = []
        self._read()

    def seq(self):
        self._seq = (self._seq + 1) & 0xFFFF
        return self._seq

    def _read(self):
        self.frames = []
        while True:
            line = self._rx.readline()
            if not line:
                raise RuntimeError(f"SILS ended (see {self.log.name})")
            if line[0] == "S":
                v = line.split()
                f = np.array(v[5:], float)
                self.truth = dict(t=int(v[1]) / 1e6, state=proto.FLIGHT_STATES[int(v[2])],
                                  mode=proto.FLIGHT_MODES[int(v[3])], armed=v[4] == "1", pos=f[0:3], vel=f[3:6],
                                  quat=f[6:10], omega=f[10:13], vbat=float(f[13]))
            elif line[0] == "F":
                fr = proto.parse(bytes.fromhex(line[2:].strip()))
                if fr is None:
                    continue
                self.frames.append(fr)
                if fr.type == "telem":
                    self.telem = fr
                elif fr.type == "ack":
                    self.acks.append(fr)
            elif line[0] == ".":
                return

    def step(self, frames=(), ms=20):
        """Deliver frames to the vehicle, advance the SILS clock by ms, and read the truth and what the app sent."""
        for f in frames:
            self._tx.write("F " + bytes(f).hex() + "\n")
        self._tx.write(f". {int(ms)}\n")
        self._tx.flush()
        self._read()
        return self.truth

    def close(self):
        try:
            self._tx.write("Q\n")
            self._tx.flush()
        except (BrokenPipeError, ValueError):
            pass
        try:
            self.proc.wait(5)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        for f in (self._rx, self._tx, self.log):
            try:
                f.close()
            except OSError:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------ helpers for scenarios
    def idle(self, seconds):
        """Keep the link alive with a PING every 100 ms."""
        for _ in range(int(round(seconds / 0.1))):
            self.step([proto.ping(self.seq(), 0)], 100)

    def takeoff(self, timeout=12.0, settle=5.0):
        """Boot, take off with the TAKEOFF action and wait for FLYING, then let the height settle (the stock
        takeoff overshoots and is still sinking 2 s after FLYING). Returns True when flying."""
        self.idle(4.0)
        self.step([proto.action(self.seq(), proto.ACT_TAKEOFF)], 100)
        t0 = self.truth["t"]
        while self.truth["state"] != "FLYING" and self.truth["t"] - t0 < timeout:
            self.idle(0.1)
        if self.truth["state"] != "FLYING":
            return False
        self.idle(settle)
        return True
