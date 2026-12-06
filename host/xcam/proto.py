"""Wire formats shared with the firmware (firmware/main/xcam.h)."""
import struct

CTRL_PORT = 5000
TCP_PORT = 5002
HTTP_PORT = 80
HELLO_PORT = 5009
STATS_PORT = 5010
STREAM_PORT = 5104  # was 5004; on the mothership UDP 5004 stopped arriving on 2026-12-03 (see LOG E22)

# xc_hdr_t, little endian, 44 bytes
HDR = struct.Struct("<2sBBIHHIHHIQIII")
HDR_SIZE = HDR.size
assert HDR_SIZE == 44

# esp32-camera pixformat_t values
PF_RGB565, PF_YUV422, PF_YUV420, PF_GRAY, PF_JPEG = 0, 1, 2, 3, 4
PF_NAMES = {PF_RGB565: "rgb565", PF_YUV422: "yuv422", PF_GRAY: "gray", PF_JPEG: "jpeg"}


class Hdr:
    __slots__ = ("fmt", "frame_id", "chunk_idx", "chunk_cnt", "frame_size", "width", "height",
                 "chunk_off", "t_vsync_us", "d_get_us", "d_send_us", "prev_send_us")

    @classmethod
    def parse(cls, b, off=0):
        (magic, ver, fmt, fid, ci, cc, fsz, w, h, coff, tv, dg, ds, ps) = HDR.unpack_from(b, off)
        if magic != b"XC" or ver != 1:
            raise ValueError("bad header")
        o = cls()
        o.fmt, o.frame_id, o.chunk_idx, o.chunk_cnt, o.frame_size = fmt, fid, ci, cc, fsz
        o.width, o.height, o.chunk_off = w, h, coff
        o.t_vsync_us, o.d_get_us, o.d_send_us, o.prev_send_us = tv, dg, ds, ps
        return o
