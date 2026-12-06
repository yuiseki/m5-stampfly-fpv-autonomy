#!/usr/bin/env python3
"""Run console commands on the vehicle over its USB serial: param_cli.py <by-id device> <command> [...]

Run on the machine the vehicle is plugged into (pi4-deck). The port is opened at baud 0 without HUPCL (stty) so that
opening does not raise DTR/RTS; an opening can still coincide with a boot, so pass an empty first command to absorb
the boot log. Each command is followed by 1.5 s of output. Example: param_cli.py <dev> "" "param get eskf.gate.flow_clamp"
"""
import os, subprocess, sys, time
dev, cmds = sys.argv[1], sys.argv[2:]
subprocess.run(["stty", "-F", dev, "0", "raw", "-echo", "-hupcl", "clocal"], check=True)
fd = os.open(dev, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
def drain(sec):
    out, end = b"", time.time() + sec
    while time.time() < end:
        try:
            b = os.read(fd, 4096)
            if b: out += b
        except BlockingIOError:
            time.sleep(0.02)
    return out.decode("utf-8", "replace")
drain(0.5)
for c in cmds:
    os.write(fd, (c + "\r\n").encode())
    print(f">>> {c}\n{drain(1.5)}")
os.close(fd)
