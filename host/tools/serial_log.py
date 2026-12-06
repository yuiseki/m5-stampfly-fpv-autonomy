#!/usr/bin/env python3
"""Log the XIAO USB serial console without touching DTR/RTS (pyserial would reset it).

Usage: serial_log.py DEV OUTFILE [--seconds N] [--until REGEX]
Exits 0 when --until matched, 1 on timeout, 2 when the device never appeared.
Re-opens the device if it disappears (USB re-enumeration after reset).
"""
import argparse, os, re, sys, time, termios

ap = argparse.ArgumentParser()
ap.add_argument("dev"); ap.add_argument("out")
ap.add_argument("--seconds", type=float, default=30)
ap.add_argument("--until", default=None)
a = ap.parse_args()
pat = re.compile(a.until.encode()) if a.until else None
deadline = time.monotonic() + a.seconds
fd = None; seen_dev = False; buf = b""
with open(a.out, "ab") as out:
    while time.monotonic() < deadline:
        if fd is None:
            try:
                fd = os.open(a.dev, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
                seen_dev = True
                try:
                    att = termios.tcgetattr(fd); att[3] &= ~(termios.ICANON | termios.ECHO); termios.tcsetattr(fd, termios.TCSANOW, att)
                except termios.error:
                    pass
            except OSError:
                time.sleep(0.2); continue
        try:
            d = os.read(fd, 4096)
        except BlockingIOError:
            time.sleep(0.02); continue
        except OSError:
            os.close(fd); fd = None; time.sleep(0.2); continue
        if not d:
            time.sleep(0.02); continue
        out.write(d); out.flush(); sys.stdout.buffer.write(d); sys.stdout.flush()
        buf = (buf + d)[-8192:]
        if pat and pat.search(buf):
            sys.exit(0)
sys.exit(1 if seen_dev else 2)
