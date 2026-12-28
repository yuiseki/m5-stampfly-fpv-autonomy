#!/usr/bin/env python3
"""Show the XIAO's video in a window. One file, no other part of this repository needed.

    pip install opencv-python
    python view.py                  # finds the XIAO by its broadcast
    python view.py 192.168.1.23     # or give its address

Press q to quit. What a receiver has to do:
  1. Tell the XIAO what to send ("set ..." to UDP port 5000). It sends to whoever asked, unless dst= says otherwise.
  2. Put the pieces of a frame together. They arrive on UDP port 5104 while the sensor is still reading the frame out.
  3. Say "rx <last frame>" once a second. Without a word for 10 s the XIAO turns its camera off to stay cool.
"""
import json
import socket
import struct
import sys
import time

CONTROL, VIDEO, HELLO = 5000, 5104, 5009
SETTINGS = "set fs=640x480 q=8 xclk=20 pll=30,1,2,0,0,10 agg=8192 dst=ctrl port=%d mode=udps" % VIDEO
HEADER = struct.Struct("<2sBBIHHIHHIQIII")       # xc_hdr_t in main/xcam.h


class Frames:
    """Pieces in, complete JPEGs out. A frame with a piece missing is dropped when a newer one is complete."""

    def __init__(self):
        self.parts, self.last = {}, None

    def add(self, packet):
        """Returns (frame number, JPEG) when this packet completes a frame, else None."""
        if len(packet) < HEADER.size or packet[:3] != b"XC\x01":
            return None
        _, _, _, frame, index, count, size, _, _, offset, *_ = HEADER.unpack_from(packet)
        if self.last is not None and frame < self.last - 200:         # it has started again and counts from 0
            self.parts, self.last = {}, None
        if self.last is not None and frame <= self.last:
            return None
        f = self.parts.setdefault(frame, {"pieces": {}, "count": 0, "size": 0})
        f["pieces"][index] = (offset, packet[HEADER.size:])
        if count:                                                     # only the last piece knows how many there are
            f["count"], f["size"] = count, size
        if not f["count"] or len(f["pieces"]) < f["count"]:
            return None
        jpeg = bytearray(f["size"])
        for at, data in f["pieces"].values():
            jpeg[at:at + len(data)] = data
        self.last = frame
        self.parts = {k: v for k, v in self.parts.items() if k > frame}
        return frame, bytes(jpeg)


def find(timeout=15.0):
    """The XIAO announces itself once a second."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("", HELLO))
    s.settimeout(timeout)
    try:
        return json.loads(s.recv(4096))["ip"]
    except socket.timeout:
        sys.exit("no XIAO heard. Is it on this network? Some access points do not pass broadcasts on: give its address")


def receive(address, video_port=VIDEO, control_port=CONTROL, settings=SETTINGS):
    """Yields (frame number, JPEG), or None when nothing complete arrived for a moment."""
    control = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    video = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    video.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
    video.bind(("", video_port))
    video.settimeout(0.1)
    frames, said, asked = Frames(), 0.0, 0.0
    while True:
        now = time.monotonic()
        if frames.last is None and now - asked > 3.0:                 # nothing yet: ask (again)
            asked = now
            control.sendto(settings.encode(), (address, control_port))
        if now - said > 1.0:
            said = now
            control.sendto(b"rx %d" % (0xFFFFFFFF if frames.last is None else frames.last), (address, control_port))
        try:
            done = frames.add(video.recv(65535))
        except socket.timeout:
            yield None
            continue
        if done:
            yield done


def main():
    import cv2
    import numpy as np
    address = sys.argv[1] if len(sys.argv) > 1 else find()
    print("XIAO at", address)
    n, since = 0, time.monotonic()
    for done in receive(address):
        if done:
            image = cv2.imdecode(np.frombuffer(done[1], np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                cv2.imshow("XIAO", image)
                n += 1
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
        if time.monotonic() - since > 2.0:
            print("%.1f fps" % (n / (time.monotonic() - since)))
            n, since = 0, time.monotonic()


if __name__ == "__main__":
    main()
