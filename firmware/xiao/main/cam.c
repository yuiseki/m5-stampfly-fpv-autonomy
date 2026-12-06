// Camera setup for XIAO ESP32S3 Sense (pin map from arduino-esp32 camera_pins.h,
// CAMERA_MODEL_XIAO_ESP32S3).
#include <string.h>
#include <strings.h>
#include <stdlib.h>
#include "esp_log.h"
#include "esp_camera.h"
#include "esp_timer.h"
#include "esp_rom_sys.h"
#include "driver/gpio.h"
#include "xcam.h"

#define PIN_SDA 40
#define PIN_SCL 39

static const char *TAG = "cam";
static bool s_inited;

char g_sensor_name[16] = "unknown";
uint16_t g_sensor_pid;
xcamdiag_t g_camdiag;
volatile int g_cam_fault;   // test hook ("camtest"): XFAULT_*

bool cam_is_up(void) { return s_inited; }

static const char *STAGE[] = {"none", "cam_hal", "sccb_bus", "sccb_no_ack", "sensor_id", "sensor_reset", "config", "ok"};

const char *cam_stage_name(int stage)
{
    return stage >= 0 && stage < (int)(sizeof(STAGE) / sizeof(STAGE[0])) ? STAGE[stage] : "?";
}

// Read the two SCCB lines as plain inputs (the board has pull-ups: an idle bus reads 1 1). A sensor that lost a
// transfer half way (a reset or a supply dip in the middle of a byte) holds SDA low and no I2C master can start;
// nine clock pulses let it finish the byte and release the line (the standard I2C bus recovery). The camera has
// no reset or power-down pin on this board, so this is the only way to reach it short of a power cycle.
static void sccb_lines_check(void)
{
    gpio_config_t in = {.pin_bit_mask = (1ULL << PIN_SDA) | (1ULL << PIN_SCL), .mode = GPIO_MODE_INPUT,
                        .pull_up_en = GPIO_PULLUP_ENABLE};
    gpio_config(&in);
    if (g_cam_fault == XFAULT_SDA_LOW) {            // test hook: hold SDA low like a stuck sensor would
        gpio_set_direction(PIN_SDA, GPIO_MODE_OUTPUT_OD);
        gpio_set_level(PIN_SDA, 0);
        gpio_set_direction(PIN_SDA, GPIO_MODE_INPUT_OUTPUT_OD);
    }
    esp_rom_delay_us(200);
    g_camdiag.sda_before = gpio_get_level(PIN_SDA);
    g_camdiag.scl_before = gpio_get_level(PIN_SCL);
    if (!g_camdiag.sda_before && g_camdiag.scl_before) {
        g_camdiag.bus_recoveries++;
        gpio_set_level(PIN_SCL, 1);
        gpio_set_direction(PIN_SCL, GPIO_MODE_INPUT_OUTPUT_OD);
        for (int i = 0; i < 9 && !gpio_get_level(PIN_SDA); i++) {
            gpio_set_level(PIN_SCL, 0);
            esp_rom_delay_us(10);
            gpio_set_level(PIN_SCL, 1);
            esp_rom_delay_us(10);
        }
        if (g_cam_fault != XFAULT_SDA_LOW) {        // STOP: SDA rises while SCL is high
            gpio_set_direction(PIN_SDA, GPIO_MODE_INPUT_OUTPUT_OD);
            gpio_set_level(PIN_SDA, 0);
            esp_rom_delay_us(10);
            gpio_set_level(PIN_SDA, 1);
            esp_rom_delay_us(10);
        }
        gpio_set_direction(PIN_SCL, GPIO_MODE_INPUT);
        if (g_cam_fault != XFAULT_SDA_LOW) gpio_set_direction(PIN_SDA, GPIO_MODE_INPUT);
        esp_rom_delay_us(200);
    }
    g_camdiag.sda = gpio_get_level(PIN_SDA);
    g_camdiag.scl = gpio_get_level(PIN_SCL);
}

// One line that says why the camera is down, from what was measured in the last attempt
const char *cam_why(void)
{
    if (s_inited) return "up";
    if (g_idle) return "idle: no receiver has spoken for 10 s, camera off to stay cool; it starts on the first contact";
    if (!g_camdiag.attempts) return "not tried yet";
    if (g_cam_fault != XFAULT_NONE) return "test fault injected (camtest)";
    if (!g_camdiag.sda || !g_camdiag.scl) return "SCCB line held low (bus stuck; recovery clocks did not free it)";
    switch (g_camdiag.stage) {
    case ESP_CAMERA_INIT_SCCB_ACK: return "no sensor answers on SCCB (lines idle high): sensor unpowered, in reset, or not connected";
    case ESP_CAMERA_INIT_SENSOR_ID: return "a device answers on SCCB but its ID is not a supported sensor (corrupted read)";
    case ESP_CAMERA_INIT_SENSOR_RESET: return "sensor identified, but a register write failed during its reset";
    case ESP_CAMERA_INIT_CONFIG: return "sensor identified, configuration failed";
    case ESP_CAMERA_INIT_SCCB_BUS: return "the I2C master for SCCB could not be installed";
    case ESP_CAMERA_INIT_CAM_HAL: return "camera interface (DMA, pins) could not be set up";
    default: return "unknown";
    }
}

int cam_diag_str(char *out, int cap)
{
    const xcamdiag_t *d = &g_camdiag;
    return snprintf(out, cap,
                    "cam=%s stage=%s err=%s attempts=%lu ok=%lu fail=%lu stalls=%lu sda=%d scl=%d sda_before=%d "
                    "scl_before=%d bus_recoveries=%lu ack=0x%02x pid=0x%04x up_ms=%lld since_ok_ms=%lld why=\"%s\"",
                    s_inited ? "up" : g_idle ? "idle" : "down", cam_stage_name(d->stage), esp_err_to_name(d->err),
                    (unsigned long)d->attempts, (unsigned long)d->ok, (unsigned long)d->fail,
                    (unsigned long)d->stalls, d->sda, d->scl, d->sda_before, d->scl_before,
                    (unsigned long)d->bus_recoveries, d->ack_addr, d->pid, esp_timer_get_time() / 1000,
                    d->last_ok_us ? (esp_timer_get_time() - d->last_ok_us) / 1000 : -1LL, cam_why());
}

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
    g_camdiag.attempts++;
    sccb_lines_check();
    if (!g_camdiag.sda || !g_camdiag.scl) {
        // still held low after the recovery clocks: the I2C master could only time out (1 s per address)
        gpio_set_direction(PIN_SDA, GPIO_MODE_INPUT);
        g_camdiag.err = ESP_ERR_INVALID_STATE;
        g_camdiag.stage = ESP_CAMERA_INIT_SCCB_BUS;
        g_camdiag.ack_addr = 0;
        g_camdiag.pid = 0;
        g_camdiag.fail++;
        ESP_LOGE(TAG, "SCCB lines sda=%d scl=%d: %s", g_camdiag.sda, g_camdiag.scl, cam_why());
        return ESP_ERR_INVALID_STATE;
    }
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
    esp_err_t err = g_cam_fault == XFAULT_INIT_FAILS ? ESP_FAIL : esp_camera_init(&c);
    const esp_camera_init_diag_t *id = esp_camera_get_init_diag();
    g_camdiag.err = err;
    g_camdiag.stage = g_cam_fault == XFAULT_INIT_FAILS ? ESP_CAMERA_INIT_NONE : id->stage;
    g_camdiag.ack_addr = id->ack_addr;
    g_camdiag.pid = id->pid;
    if (err != ESP_OK) {
        g_camdiag.fail++;
        ESP_LOGE(TAG, "esp_camera_init failed 0x%x (%s) at %s: %s", err, esp_err_to_name(err),
                 cam_stage_name(id->stage), cam_why());
        return err;
    }
    g_camdiag.ok++;
    g_camdiag.last_ok_us = esp_timer_get_time();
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
