#!/usr/bin/env python3
"""Send one control command to the device and print the reply.  xc.py DEV_IP 'set fs=320x240' """
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from xcam.control import Device  # noqa: E402
print(Device(sys.argv[1]).cmd(" ".join(sys.argv[2:]), timeout=10))
