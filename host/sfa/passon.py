"""Telemetry frames passed on, as they came, to a viewer on the same computer.

A flight tool owns the bridge's serial port, and two programs reading one port take each other's bytes. So the tool passes
each frame on by UDP, and the dashboard (python -m dashboard --telem) shows what it gets. One datagram per frame, 50 a second."""
import socket

PORT = "127.0.0.1:5612"


def pass_on(to=PORT, then=None):
    """A listener for Link(on_telem=...): sends the frame to `to` (host:port) and calls `then` with it. Nobody listening, or a
    full buffer, is nothing to the flight."""
    host, port = to.rsplit(":", 1)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setblocking(False)

    def on_telem(f):
        try:
            sock.sendto(f.raw, (host, int(port)))
        except OSError:
            pass
        if then is not None:
            then(f)
    return on_telem
