# Vendored esp32-camera

Copied from the component registry `espressif/esp32-camera` 2.2.0 (commit f5257073e2a41c945eb618570a76063b8e4eed18),
Apache-2.0 (see LICENSE). `test/` and `examples/` are left out. Local changes are listed below and marked `XCAM:` in code.

## Local changes

- `driver/cam_hal.c`, `driver/include/esp_camera.h`: `esp_camera_set_chunk_hook()`. cam_task calls the hook at frame
  start (VSYNC), after each DMA transfer is copied into the frame buffer (JPEG, non-PSRAM-DMA mode: every 1 KB),
  and when the frame ends (queued or dropped). Idea from hx-esp32-cam-fpv's `data_available_callback`
  (https://github.com/RomanLut/hx-esp32-cam-fpv, MIT); this is a separate, smaller implementation that leaves
  the frame buffer path as it was.
- `driver/include/sensor.h`, `driver/sensor.c`: two 16:9 frame sizes appended, `FRAMESIZE_XC_640X360` and
  `FRAMESIZE_XC_320X180`. On OV3660 they are 2x-binned from the stock 1920x1080 16:9 window, so the frame has fewer
  rows (VTS 662 instead of 783) and a shorter period. Idea from hx-esp32-cam-fpv's 640x360 mode.
- `driver/esp_camera.c`, `sensors/ov3660.c`: the frame size limit is checked by width and height instead of enum order,
  so the appended sizes are accepted.
- `driver/esp_camera.c`, `driver/include/esp_camera.h`: `esp_camera_get_init_diag()`. `esp_camera_init()` records the
  step it was in when it returned (SCCB bus, no answer on SCCB, unknown sensor ID, sensor reset, configuration), the
  SCCB address that answered and the sensor ID read, so that the firmware can report why the camera is down.
