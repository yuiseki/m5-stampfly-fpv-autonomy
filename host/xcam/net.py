"""Pick the local address to receive on."""
import socket
import struct
import sys


def iface_ip(ifname):
    """IPv4 address of a network interface (Linux), or 0.0.0.0 (all interfaces) when ifname is empty."""
    if not ifname:
        return "0.0.0.0"
    if not sys.platform.startswith("linux"):
        raise SystemExit("--iface works on Linux only; leave it empty to receive on all interfaces")
    import fcntl
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    r = fcntl.ioctl(s.fileno(), 0x8915, struct.pack("256s", ifname.encode()[:15]))
    return socket.inet_ntoa(r[20:24])
