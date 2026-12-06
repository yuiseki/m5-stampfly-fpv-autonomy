// Camera setup for XIAO ESP32S3 Sense (pin map from arduino-esp32 camera_pins.h,
// CAMERA_MODEL_XIAO_ESP32S3).
#include <string.h>
#include <strings.h>
#include <stdlib.h>
#include "esp_log.h"
#include "esp_camera.h"
#include "xcam.h"

static const char *TAG = "cam";
static bool s_inited;

char g_sensor_name[16] = "unknown";
uint16_t g_sensor_pid;

static const struct { framesize_t fs; const char *name; } FS[] = {
    {FRAMESIZE_96X96, "96x96"},   {FRAMESIZE_QQVGA, "160x120"}, {FRAMESIZE_128X128, "128x128"},
    {FRAMESIZE_QCIF, "176x144"},  {FRAMESIZE_HQVGA, "240x176"}, {FRAMESIZE_240X240, "240x240"},
    {FRAMESIZE_QVGA, "320x240"},  {FRAMESIZE_320X320, "320x320"}, {FRAMESIZE_CIF, "400x296"},
    {FRAMESIZE_HVGA, "480x320"},  {FRAMESIZE_VGA, "640x480"},   {FRAMESIZE_SVGA, "800x600"},
    {FRAMESIZE_XGA, "1024x768"},  {FRAMESIZE_HD, "1280x720"},   {FRAMESIZE_SXGA, "1280x1024"},
    {FRAMESIZE_UXGA, "1600x1200"}, {FRAMESIZE_QXGA, "2048x1536"},
    {FRAMESIZE_XC_640X360, "640x360"}, {FRAMESIZE_XC_320X180, "320x180"},
};

const char *framesize_name(framesize_t fs)
{
    for (size_t i = 0; i < sizeof(FS) / sizeof(FS[0]); i++) if (FS[i].fs == fs) return FS[i].name;
    return "?";
}

framesize_t framesize_from_name(const char *s)
{
    for (size_t i = 0; i < sizeof(FS) / sizeof(FS[0]); i++) if (!strcasecmp(FS[i].name, s)) return FS[i].fs;
    return FRAMESIZE_INVALID;
}

static const struct { pixformat_t pf; const char *name; } PF[] = {
    {PIXFORMAT_JPEG, "jpeg"}, {PIXFORMAT_GRAYSCALE, "gray"}, {PIXFORMAT_RGB565, "rgb565"},
    {PIXFORMAT_YUV422, "yuv422"},
};

const char *pixformat_name(pixformat_t pf)
{
    for (size_t i = 0; i < sizeof(PF) / sizeof(PF[0]); i++) if (PF[i].pf == pf) return PF[i].name;
    return "?";
}

pixformat_t pixformat_from_name(const char *s)
{
    for (size_t i = 0; i < sizeof(PF) / sizeof(PF[0]); i++) if (!strcasecmp(PF[i].name, s)) return PF[i].pf;
    return (pixformat_t)-1;
}

void xcam_cam_deinit(void)
{
    if (s_inited) {
        esp_camera_deinit();
        s_inited = false;
    }
}

void cam_apply_sensor_settings(void)
{
    sensor_t *s = esp_camera_sensor_get();
    if (!s) return;
    if (g_cfg.pixformat == PIXFORMAT_JPEG && s->set_quality) s->set_quality(s, g_cfg.quality);
    if (g_cfg.aec >= 0 && s->set_exposure_ctrl) s->set_exposure_ctrl(s, g_cfg.aec);
    if (g_cfg.aec == 0 && g_cfg.aec_value >= 0 && s->set_aec_value) s->set_aec_value(s, g_cfg.aec_value);
    if (g_cfg.agc >= 0 && s->set_gain_ctrl) s->set_gain_ctrl(s, g_cfg.agc);
    if (g_cfg.agc == 0 && g_cfg.agc_gain >= 0 && s->set_agc_gain) s->set_agc_gain(s, g_cfg.agc_gain);
    if (g_cfg.pll[0] > 0 && s->set_pll) {
        // set_pll(bypass, multiplier, sys_div, root_2x, pre_div, seld5, pclk_manual, pclk_div)
        int r = s->set_pll(s, 0, g_cfg.pll[0], g_cfg.pll[1], g_cfg.pll[3], g_cfg.pll[2], g_cfg.pll[4], 1, g_cfg.pll[5]);
        ESP_LOGI(TAG, "pll override mul=%d sys_div=%d pre_div=%d root2x=%d seld5=%d pclk_div=%d -> %d", g_cfg.pll[0],
                 g_cfg.pll[1], g_cfg.pll[2], g_cfg.pll[3], g_cfg.pll[4], g_cfg.pll[5], r);
    }
    for (int i = 0; i < g_cfg.nregs; i++) {
        if (s->set_reg) s->set_reg(s, g_cfg.reg_addr[i], 0xff, g_cfg.reg_val[i]);
    }
    if (s->set_colorbar) s->set_colorbar(s, g_cfg.colorbar);
    if (s->set_vflip) s->set_vflip(s, g_cfg.vflip);
    if (s->set_hmirror) s->set_hmirror(s, g_cfg.hmirror);
}

esp_err_t cam_init_from_cfg(void)
{
    xcam_cam_deinit();
    camera_config_t c = {
        .pin_pwdn = -1, .pin_reset = -1, .pin_xclk = 10,
        .pin_sccb_sda = 40, .pin_sccb_scl = 39,
        .pin_d7 = 48, .pin_d6 = 11, .pin_d5 = 12, .pin_d4 = 14,
        .pin_d3 = 16, .pin_d2 = 18, .pin_d1 = 17, .pin_d0 = 15,
        .pin_vsync = 38, .pin_href = 47, .pin_pclk = 13,
        .xclk_freq_hz = g_cfg.xclk_mhz * 1000000,
        .ledc_timer = LEDC_TIMER_0, .ledc_channel = LEDC_CHANNEL_0,
        .pixel_format = g_cfg.pixformat,
        .frame_size = g_cfg.framesize,
        .jpeg_quality = g_cfg.quality,
        .fb_count = g_cfg.fb_count,
        .fb_location = CAMERA_FB_IN_PSRAM,
        .grab_mode = g_cfg.grab,
    };
    esp_err_t err = esp_camera_init(&c);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_camera_init failed 0x%x (%s)", err, esp_err_to_name(err));
        return err;
    }
    s_inited = true;
    cam_probe_install();
    sensor_t *s = esp_camera_sensor_get();
    if (s) {
        g_sensor_pid = s->id.PID;
        camera_sensor_info_t *info = esp_camera_sensor_get_info(&s->id);
        if (info) {
            strncpy(g_sensor_name, info->name, sizeof(g_sensor_name) - 1);
        }
        ESP_LOGI(TAG, "sensor %s PID=0x%04x VER=0x%02x MIDH=0x%02x MIDL=0x%02x max_size=%s jpeg=%d",
                 g_sensor_name, s->id.PID, s->id.VER, s->id.MIDH, s->id.MIDL,
                 info ? framesize_name(info->max_size) : "?", info ? info->support_jpeg : -1);
    }
    cam_apply_sensor_settings();
    ESP_LOGI(TAG, "camera up: %s %s q=%d fb=%d grab=%s xclk=%dMHz", framesize_name(g_cfg.framesize),
             pixformat_name(g_cfg.pixformat), g_cfg.quality, g_cfg.fb_count,
             g_cfg.grab == CAMERA_GRAB_LATEST ? "latest" : "empty", g_cfg.xclk_mhz);
    return ESP_OK;
}

// ---- chunk timing probe ----------------------------------------------------------------------
volatile xprobe_t g_probe;
static int64_t s_t0, s_first, s_eoi;
static uint32_t s_eoi_off, s_chunks, s_eoi_idx;
static uint8_t s_prev;
#define PROBE_MAXC 64
static uint32_t s_ct[PROBE_MAXC], s_snap[PROBE_MAXC];   // per-transfer arrival (us after VSYNC)
static volatile uint32_t s_snap_n, s_snap_eoi_idx, s_snap_end;

int cam_probe_snapshot(char *out, int cap)
{
    int ol = snprintf(out, cap, "ok n=%lu eoi_idx=%lu end=%lu t=", (unsigned long)s_snap_n,
                      (unsigned long)s_snap_eoi_idx, (unsigned long)s_snap_end);
    for (uint32_t i = 0; i < s_snap_n && ol < cap - 12; i++) ol += snprintf(out + ol, cap - ol, "%s%lu", i ? "," : "", (unsigned long)s_snap[i]);
    return ol;
}

QueueHandle_t g_chunk_q;
volatile uint32_t g_chunk_q_ovf;

static inline void chunk_post(uint8_t kind, const camera_fb_t *fb, uint32_t off, uint32_t len, uint32_t eoi, int64_t t)
{
    if (!g_chunk_q || g_cfg.mode != XMODE_UDPS) return;
    xchunk_ev_t ev = {.kind = kind, .fb = fb, .off = off, .len = len, .eoi = eoi, .t_us = t};
    if (xQueueSend(g_chunk_q, &ev, 0) != pdTRUE) g_chunk_q_ovf++;
}

static void probe_hook(int kind, const camera_fb_t *fb, size_t off, size_t len)
{
    int64_t now = esp_timer_get_time();
    if (kind == ESP_CAMERA_CHUNK_START) {
        s_t0 = now; s_first = 0; s_eoi = 0; s_eoi_off = 0; s_chunks = 0; s_prev = 0;
        chunk_post(kind, fb, 0, 0, 0, now);
    } else if (kind == ESP_CAMERA_CHUNK_DATA) {
        if (s_chunks < PROBE_MAXC) s_ct[s_chunks] = now - s_t0;
        s_chunks++;
        if (!s_first) s_first = now;
        if (!s_eoi) {
            const uint8_t *b = fb->buf + off;
            size_t use = len;
            for (size_t i = 0; i < len; i++) {
                if (s_prev == 0xFF && b[i] == 0xD9) { s_eoi = now; s_eoi_off = off + i + 1; s_eoi_idx = s_chunks - 1; use = i + 1; break; }
                s_prev = b[i];
            }
            chunk_post(ESP_CAMERA_CHUNK_DATA, fb, off, use, s_eoi ? 1 : 0, now);  // nothing after the EOI is sent
        }
    } else {
        chunk_post(kind, fb, fb->len, 0, s_eoi ? 1 : 0, now);
        g_probe.n++;
        g_probe.chunks = s_chunks;
        if ((g_probe.n % 50) == 0) {  // keep one frame's transfer timeline for the "chunks" command
            uint32_t m = s_chunks < PROBE_MAXC ? s_chunks : PROBE_MAXC;
            memcpy(s_snap, s_ct, m * sizeof(uint32_t));
            s_snap_n = m; s_snap_eoi_idx = s_eoi ? s_eoi_idx : 9999; s_snap_end = now - s_t0;
        }
        g_probe.sum_len += fb->len;
        if (s_first) g_probe.sum_first_us += s_first - s_t0;
        uint32_t e = now - s_t0;
        g_probe.sum_end_us += e;
        if (e > g_probe.max_end_us) g_probe.max_end_us = e;
        if (s_eoi) {
            uint32_t d = s_eoi - s_t0;
            g_probe.sum_eoi_us += d;
            if (d > g_probe.max_eoi_us) g_probe.max_eoi_us = d;
            g_probe.sum_eoi_off += s_eoi_off;
        } else {
            g_probe.n_noeoi++;
        }
    }
}

void cam_probe_install(void) { esp_camera_set_chunk_hook(probe_hook); }
