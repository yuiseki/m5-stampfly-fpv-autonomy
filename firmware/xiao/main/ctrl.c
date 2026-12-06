// UDP control channel (text), clock-sync ping/pong, hello broadcast, stats push.
#include <string.h>
#include <strings.h>
#include <stdio.h>
#include <stdlib.h>
#include <errno.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "esp_mac.h"
#include "esp_heap_caps.h"
#include "esp_system.h"
#include "esp_netif.h"
#include "driver/temperature_sensor.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_camera.h"
#include "xcam.h"

static const char *TAG = "ctrl";

esp_err_t stream_request_reconfig(int timeout_ms);

int wifi_rssi(void)
{
    wifi_ap_record_t ap;
    if (esp_wifi_sta_get_ap_info(&ap) == ESP_OK) return ap.rssi;
    return 0;
}

static int cfg_to_str(char *o, size_t n)
{
    struct in_addr d = {.s_addr = g_cfg.dst_ip};
    return snprintf(o, n,
                    "fs=%s pf=%s q=%d fb=%d grab=%s xclk=%d swjpeg=%d aec=%d aec_value=%d agc=%d gain=%d "
                    "vflip=%d hmirror=%d mode=%s dst=%s port=%u stats_port=%u payload=%d pace_us=%d "
                    "fps_limit=%d ps=%d nodelay=%d sndbuf=%d pll=%d,%d,%d,%d,%d,%d nregs=%d txpwr_qdbm=%d agg=%d",
                    framesize_name(g_cfg.framesize), pixformat_name(g_cfg.pixformat), g_cfg.quality,
                    g_cfg.fb_count, g_cfg.grab == CAMERA_GRAB_LATEST ? "latest" : "empty", g_cfg.xclk_mhz,
                    g_cfg.swjpeg, g_cfg.aec, g_cfg.aec_value, g_cfg.agc, g_cfg.agc_gain, g_cfg.vflip,
                    g_cfg.hmirror, mode_name(g_cfg.mode), g_cfg.dst_ip ? inet_ntoa(d) : "ctrl", g_cfg.dst_port,
                    g_cfg.stats_port, g_cfg.payload, g_cfg.pace_us, g_cfg.fps_limit, g_cfg.ps, g_cfg.nodelay,
                    g_cfg.sndbuf, g_cfg.pll[0], g_cfg.pll[1], g_cfg.pll[2], g_cfg.pll[3], g_cfg.pll[4], g_cfg.pll[5],
                    g_cfg.nregs, g_cfg.txpwr_qdbm, g_cfg.agg);
}

void apply_ps(void)
{
    wifi_ps_type_t t = g_cfg.ps == 0 ? WIFI_PS_NONE : (g_cfg.ps == 1 ? WIFI_PS_MIN_MODEM : WIFI_PS_MAX_MODEM);
    esp_wifi_set_ps(t);
    // TX power: 0 means the boot default (84 = 21 dBm, the maximum)
    esp_wifi_set_max_tx_power(g_cfg.txpwr_qdbm > 0 ? g_cfg.txpwr_qdbm : 84);
}

// "set k=v k=v ..." -> 0 ok; fills err on failure. *need_cam set when camera reinit is required.
static int handle_set(char *args, char *err, size_t en, bool *need_cam, bool *sensor_only)
{
    xcfg_t c = g_cfg;
    char *save = NULL;
    for (char *tok = strtok_r(args, " ", &save); tok; tok = strtok_r(NULL, " ", &save)) {
        char *eq = strchr(tok, '=');
        if (!eq) { snprintf(err, en, "bad token %s", tok); return -1; }
        *eq = 0;
        const char *k = tok, *v = eq + 1;
        int iv = atoi(v);
        if (!strcmp(k, "fs")) {
            framesize_t f = framesize_from_name(v);
            if (f == FRAMESIZE_INVALID) { snprintf(err, en, "bad fs %s", v); return -1; }
            c.framesize = f; *need_cam = true;
        } else if (!strcmp(k, "pf")) {
            pixformat_t p = pixformat_from_name(v);
            if ((int)p < 0) { snprintf(err, en, "bad pf %s", v); return -1; }
            c.pixformat = p; *need_cam = true;
        } else if (!strcmp(k, "q")) { c.quality = iv; *sensor_only = true; }
        else if (!strcmp(k, "fb")) { c.fb_count = iv; *need_cam = true; }
        else if (!strcmp(k, "grab")) { c.grab = strcmp(v, "latest") ? CAMERA_GRAB_WHEN_EMPTY : CAMERA_GRAB_LATEST; *need_cam = true; }
        else if (!strcmp(k, "xclk")) { c.xclk_mhz = iv; *need_cam = true; }
        else if (!strcmp(k, "swjpeg")) c.swjpeg = iv;
        else if (!strcmp(k, "aec")) { c.aec = iv; *sensor_only = true; }
        else if (!strcmp(k, "aec_value")) { c.aec_value = iv; *sensor_only = true; }
        else if (!strcmp(k, "agc")) { c.agc = iv; *sensor_only = true; }
        else if (!strcmp(k, "gain")) { c.agc_gain = iv; *sensor_only = true; }
        else if (!strcmp(k, "vflip")) { c.vflip = iv; *sensor_only = true; }
        else if (!strcmp(k, "hmirror")) { c.hmirror = iv; *sensor_only = true; }
        else if (!strcmp(k, "colorbar")) { c.colorbar = iv; *sensor_only = true; }
        else if (!strcmp(k, "pll")) {
            // pll=mul,sys_div,pre_div,root_2x,seld5,pclk_div  or pll=0 for the driver default
            memset(c.pll, 0, sizeof(c.pll));
            sscanf(v, "%d,%d,%d,%d,%d,%d", &c.pll[0], &c.pll[1], &c.pll[2], &c.pll[3], &c.pll[4], &c.pll[5]);
            *need_cam = true;
        } else if (!strcmp(k, "regs")) {
            // regs=ADDR:VAL;ADDR:VAL (hex) or regs=none
            c.nregs = 0;
            char tmp[128];
            strncpy(tmp, v, sizeof(tmp) - 1);
            tmp[sizeof(tmp) - 1] = 0;
            char *sv2 = NULL;
            for (char *r = strtok_r(tmp, ";", &sv2); r && c.nregs < 8; r = strtok_r(NULL, ";", &sv2)) {
                unsigned a2, v2;
                if (sscanf(r, "%x:%x", &a2, &v2) == 2) {
                    c.reg_addr[c.nregs] = a2;
                    c.reg_val[c.nregs++] = v2;
                }
            }
            *need_cam = true;
        }
        else if (!strcmp(k, "mode")) {
            xmode_t m = mode_from_name(v);
            if (m == XMODE__COUNT) { snprintf(err, en, "bad mode %s", v); return -1; }
            c.mode = m;
        } else if (!strcmp(k, "dst")) { c.dst_ip = strcmp(v, "ctrl") ? inet_addr(v) : 0; }
        else if (!strcmp(k, "port")) c.dst_port = iv;
        else if (!strcmp(k, "stats_port")) c.stats_port = iv;
        else if (!strcmp(k, "payload")) {
            if (iv < 64 || iv > 1460) { snprintf(err, en, "payload out of range"); return -1; }
            c.payload = iv;
        } else if (!strcmp(k, "pace_us")) c.pace_us = iv;
        else if (!strcmp(k, "agg")) {
            if (iv < 0 || iv > 65536) { snprintf(err, en, "agg out of range"); return -1; }
            c.agg = iv;
        }
        else if (!strcmp(k, "fps_limit")) c.fps_limit = iv;
        else if (!strcmp(k, "ps")) c.ps = iv;
        else if (!strcmp(k, "nodelay")) c.nodelay = iv;
        else if (!strcmp(k, "sndbuf")) c.sndbuf = iv;
        else if (!strcmp(k, "txpwr")) {
            // dBm, 2..21
            if (iv < 2 || iv > 21) { snprintf(err, en, "txpwr out of range 2..21"); return -1; }
            c.txpwr_qdbm = iv * 4;
        }
        else { snprintf(err, en, "unknown key %s", k); return -1; }
    }
    // stop streaming while the camera is rebuilt so the stream task is idle-safe
    xmode_t want = c.mode;
    if (*need_cam) c.mode = XMODE_STOP;
    g_cfg = c;
    if (*need_cam) {
        esp_err_t r = stream_request_reconfig(8000);
        if (r != ESP_OK) {
            snprintf(err, en, "camera init failed %s", esp_err_to_name(r));
            return -1;
        }
    } else if (*sensor_only) {
        cam_apply_sensor_settings();
    }
    apply_ps();
    g_cfg.mode = want;
    return 0;
}

volatile uint32_t g_ctrl_reply_retry;

void ctrl_task(void *arg)
{
    int s = socket(AF_INET, SOCK_DGRAM, 0);
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(XCAM_CTRL_PORT), .sin_addr.s_addr = htonl(INADDR_ANY)};
    bind(s, (struct sockaddr *)&a, sizeof(a));
    static char buf[512], out[700];
    for (;;) {
        struct sockaddr_in from;
        socklen_t fl = sizeof(from);
        int n = recvfrom(s, buf, sizeof(buf) - 1, 0, (struct sockaddr *)&from, &fl);
        uint64_t t2 = esp_timer_get_time();
        if (n <= 0) continue;
        buf[n] = 0;
        while (n && (buf[n - 1] == '\n' || buf[n - 1] == '\r')) buf[--n] = 0;
        g_ctrl_ip = from.sin_addr.s_addr;
        int ol;
        if (!strncmp(buf, "ping ", 5)) {
            // pong <host t1 echoed> <t2 device recv us> <t3 device send us>
            uint64_t t3 = esp_timer_get_time();
            ol = snprintf(out, sizeof(out), "pong %s %llu %llu", buf + 5, (unsigned long long)t2,
                          (unsigned long long)t3);
            // a reply lost to a transient lwIP buffer shortage (the stream fills them) looks like a dead device
        for (int tries = 0; tries < 50; tries++) {
            if (sendto(s, out, ol, 0, (struct sockaddr *)&from, fl) >= 0) break;
            if (errno != ENOMEM && errno != ENOBUFS) break;
            g_ctrl_reply_retry++;
            vTaskDelay(pdMS_TO_TICKS(2));
        }
            continue;
        }
        if (!strcmp(buf, "get")) {
            ol = snprintf(out, sizeof(out), "ok ");
            ol += cfg_to_str(out + ol, sizeof(out) - ol);
        } else if (!strncmp(buf, "set ", 4)) {
            char err[96] = "";
            bool need_cam = false, sensor_only = false;
            if (handle_set(buf + 4, err, sizeof(err), &need_cam, &sensor_only) == 0) {
                ol = snprintf(out, sizeof(out), "ok ");
                ol += cfg_to_str(out + ol, sizeof(out) - ol);
            } else {
                ol = snprintf(out, sizeof(out), "err %s", err);
            }
        } else if (!strcmp(buf, "info")) {
            uint8_t mac[6];
            esp_read_mac(mac, ESP_MAC_WIFI_STA);
            ol = snprintf(out, sizeof(out),
                          "ok fw=%s idf=%s sensor=%s pid=0x%04x mac=%02x:%02x:%02x:%02x:%02x:%02x reset=%d",
                          XCAM_FW_VERSION, esp_get_idf_version(), g_sensor_name, g_sensor_pid, mac[0], mac[1],
                          mac[2], mac[3], mac[4], mac[5], esp_reset_reason());
        } else if (!strncmp(buf, "rreg ", 5)) {
            // rreg ADDR[,ADDR...] (hex) -> values
            sensor_t *sn = esp_camera_sensor_get();
            ol = snprintf(out, sizeof(out), "ok");
            char *sv3 = NULL;
            for (char *r = strtok_r(buf + 5, ",", &sv3); r && sn && ol < (int)sizeof(out) - 16; r = strtok_r(NULL, ",", &sv3)) {
                unsigned a3 = strtoul(r, NULL, 16);
                ol += snprintf(out + ol, sizeof(out) - ol, " %04x=%02x", a3, sn->get_reg(sn, a3, 0xff) & 0xff);
            }
        } else if (!strcmp(buf, "reboot")) {
            sendto(s, "ok rebooting", 12, 0, (struct sockaddr *)&from, fl);
            vTaskDelay(pdMS_TO_TICKS(100));
            esp_restart();
        } else if (!strcmp(buf, "defaults")) {
            // every setting back to the boot defaults, camera rebuilt (sensor registers rewritten)
            g_cfg.mode = XMODE_STOP;
            vTaskDelay(pdMS_TO_TICKS(50));
            xcfg_t d = g_cfg_default;
            d.mode = XMODE_STOP;
            g_cfg = d;
            esp_err_t r = stream_request_reconfig(8000);
            apply_ps();
            ol = r == ESP_OK ? snprintf(out, sizeof(out), "ok defaults") : snprintf(out, sizeof(out), "err %s", esp_err_to_name(r));
        } else if (!strcmp(buf, "save")) {
            // keep the current settings (mode included) for every boot; the receiver is pinned to an address
            // so that a fresh boot can stream before anyone has controlled it
            xcfg_t c = g_cfg;
            if (!c.dst_ip) c.dst_ip = from.sin_addr.s_addr;
            esp_err_t r = cfg_save_boot(&c);
            struct in_addr d = {.s_addr = c.dst_ip};
            ol = r == ESP_OK ? snprintf(out, sizeof(out), "ok saved mode=%s dst=%s port=%u", mode_name(c.mode),
                                        inet_ntoa(d), c.dst_port)
                             : snprintf(out, sizeof(out), "err %s", esp_err_to_name(r));
        } else if (!strcmp(buf, "unsave")) {
            esp_err_t r = cfg_clear_boot();
            ol = r == ESP_OK ? snprintf(out, sizeof(out), "ok unsaved") : snprintf(out, sizeof(out), "err %s", esp_err_to_name(r));
        } else if (!strcmp(buf, "chunks")) {
            ol = cam_probe_snapshot(out, sizeof(out));
        } else if (!strcmp(buf, "resetstats")) {
            memset(&g_st, 0, sizeof(g_st));
            memset((void *)&g_probe, 0, sizeof(g_probe));
            ol = snprintf(out, sizeof(out), "ok");
        } else {
            ol = snprintf(out, sizeof(out), "err unknown command");
        }
        // a reply lost to a transient lwIP buffer shortage (the stream fills them) looks like a dead device
        for (int tries = 0; tries < 50; tries++) {
            if (sendto(s, out, ol, 0, (struct sockaddr *)&from, fl) >= 0) break;
            if (errno != ENOMEM && errno != ENOBUFS) break;
            g_ctrl_reply_retry++;
            vTaskDelay(pdMS_TO_TICKS(2));
        }
    }
}

static int txpwr_now(void)
{
    int8_t p = 0;
    esp_wifi_get_max_tx_power(&p);
    return p;
}

// CPU idle share per core from FreeRTOS run-time stats
static void idle_pct(float *p0, float *p1)
{
    static uint32_t last_idle[2], last_t;
    TaskStatus_t ts[40];
    uint32_t total;
    UBaseType_t n = uxTaskGetSystemState(ts, 40, &total);
    uint32_t idle[2] = {0, 0};
    for (UBaseType_t i = 0; i < n; i++) {
        if (!strcmp(ts[i].pcTaskName, "IDLE0")) idle[0] = ts[i].ulRunTimeCounter;
        else if (!strcmp(ts[i].pcTaskName, "IDLE1")) idle[1] = ts[i].ulRunTimeCounter;
    }
    uint32_t dt = total - last_t;
    *p0 = dt ? 100.0f * (idle[0] - last_idle[0]) / dt : -1;
    *p1 = dt ? 100.0f * (idle[1] - last_idle[1]) / dt : -1;
    last_idle[0] = idle[0];
    last_idle[1] = idle[1];
    last_t = total;
}

void hello_stats_task(void *arg)
{
    int s = socket(AF_INET, SOCK_DGRAM, 0);
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_BROADCAST, &one, sizeof(one));
    temperature_sensor_handle_t th = NULL;
    temperature_sensor_config_t tc = TEMPERATURE_SENSOR_CONFIG_DEFAULT(10, 80);
    if (temperature_sensor_install(&tc, &th) == ESP_OK) temperature_sensor_enable(th);
    uint8_t mac[6];
    esp_read_mac(mac, ESP_MAC_WIFI_STA);
    static char out[2048];
    uint32_t seq = 0;
    for (;;) {
        vTaskDelay(pdMS_TO_TICKS(1000));
        esp_netif_ip_info_t ip = {0};
        esp_netif_get_ip_info(esp_netif_get_handle_from_ifkey("WIFI_STA_DEF"), &ip);
        if (!ip.ip.addr) continue;
        float i0, i1, temp = -999;
        idle_pct(&i0, &i1);
        if (th) temperature_sensor_get_celsius(th, &temp);
        int ol = snprintf(out, sizeof(out),
                          "{\"type\":\"stats\",\"seq\":%lu,\"t_us\":%llu,\"mac\":\"%02x:%02x:%02x:%02x:%02x:%02x\","
                          "\"ip\":\"" IPSTR "\",\"fw\":\"%s\",\"sensor\":\"%s\",\"mode\":\"%s\","
                          "\"frames_got\":%lu,\"frames_sent\":%lu,\"frames_dropped_send\":%lu,\"fb_get_fail\":%lu,"
                          "\"send_err\":%lu,\"enomem_retry\":%lu,\"bytes_sent\":%llu,\"wifi_disconnects\":%lu,"
                          "\"tcp_clients\":%lu,\"swjpeg_fail\":%lu,\"sum_get_wait_us\":%llu,\"sum_send_us\":%llu,"
                          "\"sum_swjpeg_us\":%llu,\"heap_free\":%u,\"heap_min\":%u,\"heap_internal_free\":%u,"
                          "\"psram_free\":%u,\"txpwr_qdbm\":%d,\"rssi\":%d,\"idle0\":%.1f,\"idle1\":%.1f,\"temp_c\":%.1f,\"reset\":%d,\"ctrl_reply_retry\":%lu,\"cam_restarts\":%lu,"
                          "\"probe\":{\"n\":%lu,\"n_noeoi\":%lu,\"sum_first_us\":%llu,\"sum_eoi_us\":%llu,\"sum_end_us\":%llu,"
                          "\"max_eoi_us\":%lu,\"max_end_us\":%lu,\"sum_eoi_off\":%llu,\"sum_len\":%llu,\"chunks\":%lu}}",
                          (unsigned long)seq++, (unsigned long long)esp_timer_get_time(), mac[0], mac[1], mac[2],
                          mac[3], mac[4], mac[5], IP2STR(&ip.ip), XCAM_FW_VERSION, g_sensor_name,
                          mode_name(g_cfg.mode), (unsigned long)g_st.frames_got, (unsigned long)g_st.frames_sent,
                          (unsigned long)g_st.frames_dropped_send, (unsigned long)g_st.fb_get_fail,
                          (unsigned long)g_st.send_err, (unsigned long)g_st.enomem_retry,
                          (unsigned long long)g_st.bytes_sent, (unsigned long)g_st.wifi_disconnects,
                          (unsigned long)g_st.tcp_clients, (unsigned long)g_st.swjpeg_fail,
                          (unsigned long long)g_st.sum_get_wait_us, (unsigned long long)g_st.sum_send_us,
                          (unsigned long long)g_st.sum_swjpeg_us, (unsigned)esp_get_free_heap_size(),
                          (unsigned)esp_get_minimum_free_heap_size(),
                          (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL),
                          (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM), txpwr_now(), wifi_rssi(), i0, i1, temp,
                          esp_reset_reason(), (unsigned long)g_ctrl_reply_retry, (unsigned long)g_st.cam_restarts, (unsigned long)g_probe.n, (unsigned long)g_probe.n_noeoi,
                          (unsigned long long)g_probe.sum_first_us, (unsigned long long)g_probe.sum_eoi_us,
                          (unsigned long long)g_probe.sum_end_us, (unsigned long)g_probe.max_eoi_us,
                          (unsigned long)g_probe.max_end_us, (unsigned long long)g_probe.sum_eoi_off,
                          (unsigned long long)g_probe.sum_len, (unsigned long)g_probe.chunks);
        if (ol < 0 || ol >= (int)sizeof(out)) {  // never send a truncated (invalid) JSON line
            ESP_LOGE(TAG, "stats line too long (%d)", ol);
            continue;
        }
        // always announce by broadcast (a receiver started later must still find us: fw 0.6.0), and send the
        // stats to the controller too
        struct sockaddr_in to = {.sin_family = AF_INET, .sin_port = htons(XCAM_HELLO_PORT),
                                 .sin_addr.s_addr = htonl(INADDR_BROADCAST)};
        sendto(s, out, ol, 0, (struct sockaddr *)&to, sizeof(to));
        if (g_ctrl_ip) {
            to.sin_addr.s_addr = g_ctrl_ip;
            to.sin_port = htons(g_cfg.stats_port);
            sendto(s, out, ol, 0, (struct sockaddr *)&to, sizeof(to));
        }
        if ((seq % 10) == 1) ESP_LOGI(TAG, "%.*s", 300, out);
    }
}
