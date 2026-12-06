"""What the XIAO says about its own camera, from its once-a-second hello line (firmware 0.7.0 and later)."""


def camera_status(hello):
    """One line for a human when the hello says frames cannot be coming, else None.

    The firmware reports what it measured at its last attempt to start the camera: the step that failed, the levels
    of the two SCCB (I2C) lines and how often it has tried. It keeps trying once a second by itself.
    """
    if hello is None:
        return "no hello from the XIAO: it is off, not on this network, or its broadcast does not reach this host"
    if "cam" not in hello:
        return (f"XIAO firmware {hello.get('fw', '?')} does not report the camera state "
                "(0.7.0 and later do): flash firmware/xiao")
    if hello["cam"] == "idle":
        return ("XIAO is idle (camera off to stay cool): no receiver has contacted it for 10 s. It starts by itself "
                "about a second after this tool's first ping")
    if hello["cam"] != "up":
        return (f"XIAO CAMERA DOWN: {hello.get('cam_why', '?')} "
                f"[step {hello.get('cam_stage')}, {hello.get('cam_err')}, {hello.get('cam_fail')} failed of "
                f"{hello.get('cam_attempts')} attempts, SCCB sda={hello.get('sccb_sda')} scl={hello.get('sccb_scl')}, "
                f"reset reason {hello.get('reset')}]; the XIAO retries every second")
    if hello.get("mode") == "stop":
        return "XIAO camera is up but it is not streaming (mode=stop): send 'set ... mode=udps' and 'save' (docs/camera.md)"
    return None


NO_FRAME_YET = 0xFFFFFFFF


class RxReporter:
    """Tell the XIAO once a second which frame the receiver has last completed ("rx <id>", no reply). Firmware 0.7.0
    opens a new stream socket when that id stands still while it is sending: a stream that silently stopped
    reaching the receiver (seen twice, cause unknown) heals within about two seconds."""

    def __init__(self, send, period=1.0):
        self.send, self.period, self.next_t = send, period, None

    def tick(self, now, last_frame_id):
        if self.next_t is not None and now < self.next_t:
            return False
        self.next_t = now + self.period
        self.send(f"rx {NO_FRAME_YET if last_frame_id is None else last_frame_id}".encode())
        return True
