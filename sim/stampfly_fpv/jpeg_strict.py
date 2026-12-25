"""Decode a JPEG with libturbojpeg and reject it on any libjpeg warning (TJFLAG_STOPONWARNING).

OpenCV's imdecode returns an image for a truncated JPEG (the rest grey) and for one spliced from two frames (a
mosaic), printing only "Corrupt JPEG data" on stderr. On 2026-12-08 the XIAO sent such frames under Wi-Fi
back-pressure: 3 % of the frames in one flight and 20 % in the next, and the policy, which never saw such
images in training, answered the second with large stick commands. This module uses the system libturbojpeg
through ctypes, so it adds no Python dependency.
"""
import ctypes
import ctypes.util

import numpy as np

TJPF_BGR = 1
TJFLAG_STOPONWARNING = 8192

_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib or None
    name = ctypes.util.find_library("turbojpeg")
    names = ["libturbojpeg.so.0", "libturbojpeg.so", "libturbojpeg.dylib",
             "/opt/homebrew/lib/libturbojpeg.0.dylib"]                     # Homebrew on Apple silicon
    for cand in ([name] if name else []) + names:
        try:
            lib = ctypes.CDLL(cand)
            break
        except OSError:
            continue
    else:
        _lib = False
        return None
    lib.tjInitDecompress.restype = ctypes.c_void_p
    lib.tjDecompressHeader3.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_ulong,
                                        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
                                        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
    lib.tjDecompress2.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_ulong, ctypes.c_void_p,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.tjDestroy.argtypes = [ctypes.c_void_p]
    _lib = lib
    return lib


def available():
    return _load() is not None


def decode_bgr(data):
    """uint8 BGR image (h, w, 3), or None if the data is not a JPEG or libjpeg warns about it.
    Raises RuntimeError if libturbojpeg is not installed (a silent fallback would let broken frames through)."""
    lib = _load()
    if lib is None:
        raise RuntimeError("libturbojpeg not found: install libturbojpeg (e.g. apt install libturbojpeg0)")
    h = lib.tjInitDecompress()
    try:
        w, ht, sub, cs = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        if lib.tjDecompressHeader3(h, data, len(data), ctypes.byref(w), ctypes.byref(ht), ctypes.byref(sub),
                                   ctypes.byref(cs)) != 0:
            return None
        out = np.empty((ht.value, w.value, 3), np.uint8)
        if lib.tjDecompress2(h, data, len(data), out.ctypes.data, w.value, 0, ht.value, TJPF_BGR,
                             TJFLAG_STOPONWARNING) != 0:
            return None
        return out
    finally:
        lib.tjDestroy(h)
