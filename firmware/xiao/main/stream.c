// Frame acquisition and the six transport modes.
// One task: get frame -> (optional software JPEG) -> send -> return frame.
// No queues between capture and send: the freshest frame is fetched only when
// the sender is ready (CAMERA_GRAB_LATEST drops stale ones inside the driver).
#include <string.h>
#include <strings.h>
#include <errno.h>
#include <stdio.h>
#include <sys/socket.h>
#include <sys/select.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_camera.h"
#include "img_converters.h"
#include "esp_netif.h"
#include "esp_rom_sys.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_wifi.h"
#include "xcam.h"

static const char *TAG = "stream";

static const char *MODE_NAMES[XMODE__COUNT] = {"stop", "null", "http", "tcp", "udp1", "udpc", "rtp", "udps"};

const char *mode_name(xmode_t m) { return (m < XMODE__COUNT) ? MODE_NAMES[m] : "?"; }

xmode_t mode_from_name(const char *s)
{
    for (int i = 0; i < XMODE__COUNT; i++) if (!strcasecmp(MODE_NAMES[i], s)) return (xmode_t)i;
    return XMODE__COUNT;
}

static inline uint64_t now_us(void) { return (uint64_t)esp_timer_get_time(); }

// ---------------------------------------------------------------- sockets
static int s_udp = -1;
static int s_listen_tcp = -1, s_listen_http = -1;
static int s_client = -1;
static xmode_t s_client_mode = XMODE_STOP;

static void close_client(void)
{
    if (s_client >= 0) {
        close(s_client);
        s_client = -1;
        ESP_LOGI(TAG, "client closed");
    }
}

static int make_listener(int port)
{
    int s = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons(port), .sin_addr.s_addr = htonl(INADDR_ANY)};
    if (bind(s, (struct sockaddr *)&a, sizeof(a)) < 0 || listen(s, 1) < 0) {
        ESP_LOGE(TAG, "listen %d failed errno=%d", port, errno);
        close(s);
        return -1;
    }
    return s;
}

static void apply_sock_opts(int s)
{
    int v = g_cfg.nodelay ? 1 : 0;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &v, sizeof(v));
    if (g_cfg.sndbuf > 0) setsockopt(s, SOL_SOCKET, SO_SNDBUF, &g_cfg.sndbuf, sizeof(g_cfg.sndbuf));
    struct timeval tv = {.tv_sec = 2, .tv_usec = 0};
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

// wait up to timeout_ms for a client on the listener of the current mode
static bool ensure_client(xmode_t mode, int timeout_ms)
{
    if (s_client >= 0 && s_client_mode == mode) return true;
    close_client();
    int ls = (mode == XMODE_HTTP) ? s_listen_http : s_listen_tcp;
    if (ls < 0) return false;
    fd_set rf;
    FD_ZERO(&rf);
    FD_SET(ls, &rf);
    struct timeval tv = {.tv_sec = 0, .tv_usec = timeout_ms * 1000};
    if (select(ls + 1, &rf, NULL, NULL, &tv) <= 0) return false;
    struct sockaddr_in peer;
    socklen_t pl = sizeof(peer);
    int c = accept(ls, (struct sockaddr *)&peer, &pl);
    if (c < 0) return false;
    apply_sock_opts(c);
    if (mode == XMODE_HTTP) {
        // read (and ignore) the request head
        char req[512];
        struct timeval rt = {.tv_sec = 1};
        setsockopt(c, SOL_SOCKET, SO_RCVTIMEO, &rt, sizeof(rt));
        recv(c, req, sizeof(req), 0);
        static const char hdr[] =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: multipart/x-mixed-replace;boundary=xcamframe\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n\r\n";
        if (send(c, hdr, sizeof(hdr) - 1, 0) < 0) {
            close(c);
            return false;
        }
    }
    s_client = c;
    s_client_mode = mode;
    g_st.tcp_clients++;
    ESP_LOGI(TAG, "%s client " IPSTR ":%d", mode_name(mode), IP2STR((esp_ip4_addr_t *)&peer.sin_addr.s_addr),
             ntohs(peer.sin_port));
    return true;
}

static int send_all(int s, const void *buf, size_t len)
{
    const uint8_t *p = buf;
    while (len) {
        int r = send(s, p, len, 0);
        if (r < 0) {
            if (errno == EINTR) continue;
            if (errno == ENOMEM || errno == ENOBUFS) {
                g_st.enomem_retry++;
                vTaskDelay(1);
                continue;
            }
            return -1;
        }
        p += r;
        len -= r;
    }
    return 0;
}

// sendmsg with retry on transient lwIP buffer exhaustion
static int udp_sendv(const struct sockaddr_in *to, struct iovec *iov, int iovcnt)
{
    struct msghdr m = {.msg_name = (void *)to, .msg_namelen = sizeof(*to), .msg_iov = iov, .msg_iovlen = iovcnt};
    for (int tries = 0; tries < 200; tries++) {
        int r = sendmsg(s_udp, &m, 0);
        if (r >= 0) return r;
        if (errno == ENOMEM || errno == ENOBUFS) {
            g_st.enomem_retry++;
            vTaskDelay(1);
            continue;
        }
        g_st.send_err++;
        return -1;
    }
    g_st.send_err++;
    return -1;
}

static inline void pace(void)
{
    if (g_cfg.pace_us > 0) {
        if (g_cfg.pace_us >= 2000) vTaskDelay(pdMS_TO_TICKS(g_cfg.pace_us / 1000));
        else esp_rom_delay_us(g_cfg.pace_us);
    }
}

// ---------------------------------------------------------------- RTP/JPEG (RFC 2435)
typedef struct {
    const uint8_t *qt[2];   // luma, chroma quant tables (64 bytes each, zigzag as in the file)
    int nqt;
    int type;               // RFC 2435 type 0 (4:2:2) or 1 (4:2:0); +64 when DRI present
    uint16_t dri;
    const uint8_t *scan;    // entropy-coded data
    size_t scan_len;
    int w, h;
} jpeg_parts_t;

static bool jpeg_parse(const uint8_t *b, size_t n, jpeg_parts_t *j)
{
    memset(j, 0, sizeof(*j));
    if (n < 4 || b[0] != 0xFF || b[1] != 0xD8) return false;
    size_t i = 2;
    int samp = -1;
    while (i + 4 <= n) {
        if (b[i] != 0xFF) return false;
        uint8_t mk = b[i + 1];
        if (mk == 0xFF) { i++; continue; }
        size_t L = (b[i + 2] << 8) | b[i + 3];
        const uint8_t *seg = b + i + 4;
        size_t sl = L - 2;
        if (i + 2 + L > n) return false;
        if (mk == 0xDB) {  // DQT, may contain several tables
            size_t k = 0;
            while (k < sl) {
                int pq = seg[k] >> 4, tq = seg[k] & 15;
                if (pq != 0 || tq > 1) return false;  // 8-bit tables 0/1 only
                j->qt[tq] = seg + k + 1;
                j->nqt++;
                k += 65;
            }
        } else if (mk == 0xC0) {  // SOF0 baseline
            j->h = (seg[1] << 8) | seg[2];
            j->w = (seg[3] << 8) | seg[4];
            if (seg[5] != 3) return false;
            samp = seg[7];  // component 1 sampling factors
        } else if (mk == 0xDD) {
            j->dri = (seg[0] << 8) | seg[1];
        } else if (mk == 0xC2 || mk == 0xC1 || mk == 0xC3) {
            return false;  // not baseline
        } else if (mk == 0xDA) {
            size_t start = i + 2 + L;
            size_t end = n;
            while (end > start + 1 && !(b[end - 2] == 0xFF && b[end - 1] == 0xD9)) end--;
            if (end <= start + 1) return false;
            j->scan = b + start;
            j->scan_len = end - 2 - start;
            break;
        }
        i += 2 + L;
    }
    if (!j->scan || !j->qt[0] || !j->qt[1] || j->w > 2040 || j->h > 2040) return false;
    if (samp == 0x21) j->type = 0;
    else if (samp == 0x22) j->type = 1;
    else return false;
    if (j->dri) j->type += 64;
    return true;
}

static uint16_t s_rtp_seq;
static uint8_t s_pkt[1600];

static int send_rtp(const struct sockaddr_in *to, const camera_fb_t *fb, const uint8_t *data, size_t len,
                    uint32_t fid, uint64_t t_vsync, uint32_t d_send)
{
    jpeg_parts_t j;
    if (!jpeg_parse(data, len, &j)) {
        static uint32_t warned;
        if (warned++ < 3) ESP_LOGW(TAG, "rtp: JPEG not representable in RFC 2435");
        g_st.send_err++;
        return -1;
    }
    uint32_t ts90k = (uint32_t)(t_vsync * 9 / 100);
    size_t off = 0;
    int payload = g_cfg.payload;
    while (off < j.scan_len) {
        uint8_t *p = s_pkt;
        // RTP fixed header, X=1
        p[0] = 0x90;
        p[1] = 26;
        p[2] = s_rtp_seq >> 8; p[3] = s_rtp_seq & 0xFF; s_rtp_seq++;
        p[4] = ts90k >> 24; p[5] = ts90k >> 16; p[6] = ts90k >> 8; p[7] = ts90k;
        p[8] = 0x58; p[9] = 0x43; p[10] = 0x41; p[11] = 0x4D;  // SSRC "XCAM"
        // RFC 8285 one-byte header extension: id1 t_vsync_us(8), id2 frame_id(4), id3 d_send_us(4)
        uint8_t *e = p + 12;
        e[0] = 0xBE; e[1] = 0xDE; e[2] = 0; e[3] = 5;
        uint8_t *x = e + 4;
        x[0] = (1 << 4) | 7; memcpy(x + 1, &t_vsync, 8);
        x[9] = (2 << 4) | 3; memcpy(x + 10, &fid, 4);
        x[14] = (3 << 4) | 3; memcpy(x + 15, &d_send, 4);
        x[19] = 0;
        uint8_t *jh = x + 20;
        jh[0] = 0;
        jh[1] = off >> 16; jh[2] = off >> 8; jh[3] = off;
        jh[4] = j.type;
        jh[5] = 255;  // Q>=128: tables in-band
        jh[6] = j.w / 8; jh[7] = j.h / 8;
        uint8_t *q = jh + 8;
        if (j.dri) {
            q[0] = j.dri >> 8; q[1] = j.dri; q[2] = 0xFF; q[3] = 0xFF;
            q += 4;
        }
        if (off == 0) {
            q[0] = 0; q[1] = 0; q[2] = 0; q[3] = 128;
            memcpy(q + 4, j.qt[0], 64);
            memcpy(q + 68, j.qt[1], 64);
            q += 132;
        }
        size_t hl = q - s_pkt;
        size_t n = j.scan_len - off;
        if ((int)n > payload) n = payload;
        if (hl + n > sizeof(s_pkt)) n = sizeof(s_pkt) - hl;
        if (off + n >= j.scan_len) p[1] |= 0x80;  // marker on last packet
        struct iovec iov[2] = {{s_pkt, hl}, {(void *)(j.scan + off), n}};
        if (udp_sendv(to, iov, 2) < 0) return -1;
        g_st.bytes_sent += hl + n;
        off += n;
        if (off < j.scan_len) pace();
    }
    return 0;
}

// ---------------------------------------------------------------- UDPS
// Each DMA transfer (1 KB) is sent as soon as the driver has copied it, so the frame's bytes are on the air
// while the sensor is still reading it out. Only the datagram that ends with the JPEG EOI carries chunk_cnt
// and frame_size; the receiver assembles by chunk index. Frames whose EOI never arrived are counted as dropped.
static struct {
    bool active, done;
    uint32_t fid;
    uint16_t idx;
    uint64_t t_vs, t_first;
    uint32_t pend_off, pend_end;   // received but not yet sent: fb->buf[pend_off..pend_end)
} s_us;

static uint64_t s_udps_last_ev_us;  // last camera event seen in UDPS (the stall watchdog in stream_task)
static uint64_t s_cam_restart_us;   // when the watchdog last rebuilt the camera

static void udps_step(uint32_t *fid, uint32_t *prev_send_us, uint8_t *hdr_buf)
{
    xchunk_ev_t ev;
    if (xQueueReceive(g_chunk_q, &ev, pdMS_TO_TICKS(50)) != pdTRUE) return;
    s_udps_last_ev_us = now_us();
    switch (ev.kind) {
    case ESP_CAMERA_CHUNK_START:
        if (s_us.active && !s_us.done) g_st.frames_dropped_send++;
        s_us.active = true; s_us.done = false; s_us.idx = 0; s_us.t_first = 0;
        s_us.pend_off = s_us.pend_end = 0;
        s_us.fid = (*fid)++;
        s_us.t_vs = (uint64_t)ev.fb->timestamp.tv_sec * 1000000ULL + ev.fb->timestamp.tv_usec;
        g_st.frames_got++;
        break;
    case ESP_CAMERA_CHUNK_DATA: {
        if (!s_us.active || s_us.done) break;
        struct sockaddr_in to = {.sin_family = AF_INET, .sin_port = htons(g_cfg.dst_port),
                                 .sin_addr.s_addr = g_cfg.dst_ip ? g_cfg.dst_ip : g_ctrl_ip};
        int pl = g_cfg.payload;
        // transfers are contiguous in the frame buffer: extend the unsent range, send once it reaches agg
        if (s_us.pend_end == s_us.pend_off) s_us.pend_off = ev.off;
        s_us.pend_end = ev.off + ev.len;
        if (!ev.eoi && s_us.pend_end - s_us.pend_off < (uint32_t)g_cfg.agg) break;
        uint32_t end = s_us.pend_end, start = s_us.pend_off;
        s_us.pend_off = s_us.pend_end;
        for (uint32_t off = start; off < end; off += pl) {
            uint32_t n = end - off < (uint32_t)pl ? end - off : (uint32_t)pl;
            bool last = ev.eoi && off + n == end;
            uint64_t t = now_us();
            if (!s_us.t_first) s_us.t_first = t;
            xc_hdr_t h = {
                .magic = {'X', 'C'}, .ver = 1, .fmt = PIXFORMAT_JPEG, .frame_id = s_us.fid, .chunk_idx = s_us.idx,
                .chunk_cnt = last ? s_us.idx + 1 : 0, .frame_size = last ? end : 0,
                .width = ev.fb->width, .height = ev.fb->height, .chunk_off = off, .t_vsync_us = s_us.t_vs,
                .d_get_us = (uint32_t)(ev.t_us - s_us.t_vs), .d_send_us = (uint32_t)(t - s_us.t_vs),
                .prev_send_us = *prev_send_us,
            };
            memcpy(hdr_buf, &h, sizeof(h));
            struct iovec iov[2] = {{hdr_buf, sizeof(h)}, {(void *)(ev.fb->buf + off), n}};
            if (udp_sendv(&to, iov, 2) < 0) { s_us.done = true; g_st.frames_dropped_send++; return; }
            g_st.bytes_sent += sizeof(h) + n;
            s_us.idx++;
            if (last) {
                s_us.done = true;
                *prev_send_us = (uint32_t)(now_us() - s_us.t_first);
                g_st.sum_send_us += *prev_send_us;
                g_st.frames_sent++;
            }
        }
        break;
    }
    default:  // END / DROP: a frame that ended without its EOI was not delivered
        if (s_us.active && !s_us.done) g_st.frames_dropped_send++;
        s_us.active = false;
        break;
    }
}

// ---------------------------------------------------------------- main loop
static esp_err_t s_reconfig_result;
SemaphoreHandle_t g_reconfig_done;

esp_err_t stream_request_reconfig(int timeout_ms)
{
    g_reconfig = true;
    if (xSemaphoreTake(g_reconfig_done, pdMS_TO_TICKS(timeout_ms)) != pdTRUE) return ESP_ERR_TIMEOUT;
    return s_reconfig_result;
}

void stream_task(void *arg)
{
    s_udp = socket(AF_INET, SOCK_DGRAM, 0);
    s_listen_tcp = make_listener(XCAM_TCP_PORT);
    s_listen_http = make_listener(XCAM_HTTP_PORT);
    uint32_t fid = 0;
    uint32_t prev_send_us = 0;
    uint64_t last_start = 0;
    static uint8_t hdr_chunk[64];
    char part[256];
    g_chunk_q = xQueueCreate(64, sizeof(xchunk_ev_t));
    xmode_t prev_mode = XMODE_STOP;
    int fb_fail_run = 0;

    for (;;) {
        if (g_reconfig) {
            close_client();
            s_reconfig_result = cam_init_from_cfg();
            xQueueReset(g_chunk_q);  // events may point into the old frame buffers
            s_us.active = false;
            g_reconfig = false;
            xSemaphoreGive(g_reconfig_done);
        }
        if (g_renew_sock) {   // the receiver says nothing arrives although we send: see "rx" in ctrl.c
            g_renew_sock = false;
            close(s_udp);
            s_udp = socket(AF_INET, SOCK_DGRAM, 0);
        }
        // Nobody is listening: rest (see XCAM_IDLE_AFTER_US). Checked before the retry loop below, which would
        // otherwise start the camera again.
        {
            int64_t peer = g_peer_us;
            bool want_idle = !peer || (int64_t)now_us() - peer > XCAM_IDLE_AFTER_US;
            if (want_idle && !g_idle) {
                close_client();
                xcam_cam_deinit();
                xQueueReset(g_chunk_q);
                s_us.active = false;
                esp_wifi_set_ps(WIFI_PS_MIN_MODEM);
                g_idle = true;
                prev_mode = XMODE_STOP;
                ESP_LOGW("stream", "idle: no receiver, camera off");
            } else if (!want_idle && g_idle) {
                g_idle = false;
                apply_ps();
                s_cam_restart_us = 0;   // the retry loop below starts the camera now
                ESP_LOGW("stream", "a receiver spoke: starting");
            }
            if (g_idle) {
                vTaskDelay(pdMS_TO_TICKS(20));
                continue;
            }
        }
        // A camera that is down (failed at boot, or failed when it was rebuilt) is tried again once a second, in
        // every mode, for as long as it takes: the cause may pass (a supply that was still rising, a stuck bus
        // that the recovery clocks free). g_camdiag says what each attempt found.
        if (!cam_is_up()) {
            uint64_t t = now_us();
            if (t - s_cam_restart_us > 1000000ULL) {
                s_cam_restart_us = t;
                esp_err_t r = cam_init_from_cfg();
                xQueueReset(g_chunk_q);
                s_us.active = false;
                s_udps_last_ev_us = now_us();
                if (r == ESP_OK) ESP_LOGW("stream", "camera is up after %lu failed attempts", (unsigned long)g_camdiag.fail);
            } else {
                vTaskDelay(pdMS_TO_TICKS(20));
            }
            if (!cam_is_up()) {
                prev_mode = XMODE_STOP;
                continue;
            }
        }
        xmode_t mode = g_cfg.mode;
        if (prev_mode == XMODE_STOP && mode != XMODE_STOP) {
            // new UDP socket (new source port) for every stream start: on 2026-12-03 the receiving host kept
            // stale per-flow state and silently stopped delivering one (source port, dest port) pair
            close(s_udp);
            s_udp = socket(AF_INET, SOCK_DGRAM, 0);
        }
        if (mode == XMODE_UDPS) {
            if (prev_mode != XMODE_UDPS) {
                xQueueReset(g_chunk_q);
                s_us.active = false;
                s_udps_last_ev_us = now_us();
            }
            prev_mode = mode;
            close_client();
            udps_step(&fid, &prev_send_us, hdr_chunk);
            // UDPS never calls esp_camera_fb_get, so nothing notices a camera that stopped. On 2026-12-06 08:50 a
            // boot with the saved config captured 123 frames before Wi-Fi was up (the queue did not exist yet), then
            // no more (also 2026-12-05 20:48); another boot found no sensor at all. No event for 1 s: build the
            // camera again, at most every 2 s (also retries a camera that failed at boot).
            uint64_t t = now_us();
            if (t - s_udps_last_ev_us > 1000000ULL && t - s_cam_restart_us > 2000000ULL) {
                s_cam_restart_us = t;
                esp_err_t r = cam_init_from_cfg();
                xQueueReset(g_chunk_q);
                s_us.active = false;
                s_udps_last_ev_us = now_us();
                g_st.cam_restarts++;
                g_camdiag.stalls++;
                ESP_LOGW("stream", "udps: no camera event for 1 s, camera rebuilt (%s)", esp_err_to_name(r));
            }
            continue;
        }
        prev_mode = mode;
        if (mode == XMODE_STOP) {
            close_client();
            vTaskDelay(pdMS_TO_TICKS(20));
            continue;
        }
        if (mode == XMODE_HTTP || mode == XMODE_TCP) {
            if (!ensure_client(mode, 200)) continue;
        } else {
            close_client();
        }
        if (g_cfg.fps_limit > 0) {
            uint64_t period = 1000000ULL / g_cfg.fps_limit;
            uint64_t t = now_us();
            if (t < last_start + period) {
                uint64_t w = last_start + period - t;
                if (w >= 2000) vTaskDelay(pdMS_TO_TICKS(w / 1000));
                else esp_rom_delay_us(w);
            }
        }
        uint64_t t_req = now_us();
        last_start = t_req;
        camera_fb_t *fb = esp_camera_fb_get();
        uint64_t t_got = now_us();
        if (!fb) {
            g_st.fb_get_fail++;
            if (++fb_fail_run >= 2) {   // two 4 s timeouts in a row: the camera stopped, build it again
                fb_fail_run = 0;
                g_st.cam_restarts++;
                g_camdiag.stalls++;
                s_cam_restart_us = now_us();
                esp_err_t r = cam_init_from_cfg();
                ESP_LOGW("stream", "no frame for 8 s, camera rebuilt (%s)", esp_err_to_name(r));
            }
            vTaskDelay(pdMS_TO_TICKS(10));
            continue;
        }
        fb_fail_run = 0;
        g_st.frames_got++;
        g_st.sum_get_wait_us += t_got - t_req;
        uint64_t t_vs = (uint64_t)fb->timestamp.tv_sec * 1000000ULL + fb->timestamp.tv_usec;
        if (mode == XMODE_NULL) {
            esp_camera_fb_return(fb);
            continue;
        }

        const uint8_t *data = fb->buf;
        size_t len = fb->len;
        uint8_t fmt = fb->format;
        uint8_t *sw = NULL;
        if (fb->format != PIXFORMAT_JPEG && (g_cfg.swjpeg > 0 || mode == XMODE_HTTP || mode == XMODE_RTP)) {
            uint64_t t0 = now_us();
            size_t swlen = 0;
            int q = g_cfg.swjpeg > 0 ? g_cfg.swjpeg : 80;
            if (!frame2jpg(fb, q, &sw, &swlen)) {
                g_st.swjpeg_fail++;
                esp_camera_fb_return(fb);
                continue;
            }
            g_st.sum_swjpeg_us += now_us() - t0;
            data = sw;
            len = swlen;
            fmt = PIXFORMAT_JPEG;
        }

        uint64_t t_send = now_us();
        xc_hdr_t h = {
            .magic = {'X', 'C'}, .ver = 1, .fmt = fmt, .frame_id = fid, .chunk_idx = 0, .chunk_cnt = 1,
            .frame_size = len, .width = fb->width, .height = fb->height, .chunk_off = 0,
            .t_vsync_us = t_vs, .d_get_us = (uint32_t)(t_got - t_vs), .d_send_us = (uint32_t)(t_send - t_vs),
            .prev_send_us = prev_send_us,
        };
        struct sockaddr_in to = {.sin_family = AF_INET, .sin_port = htons(g_cfg.dst_port),
                                 .sin_addr.s_addr = g_cfg.dst_ip ? g_cfg.dst_ip : g_ctrl_ip};
        int rc = 0;
        switch (mode) {
        case XMODE_HTTP: {
            int pl = snprintf(part, sizeof(part),
                              "--xcamframe\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n"
                              "X-Frame-Id: %lu\r\nX-T-Vsync-Us: %llu\r\nX-D-Get-Us: %lu\r\nX-D-Send-Us: %lu\r\n"
                              "X-Prev-Send-Us: %lu\r\n\r\n",
                              (unsigned)len, (unsigned long)fid, (unsigned long long)t_vs,
                              (unsigned long)h.d_get_us, (unsigned long)h.d_send_us, (unsigned long)prev_send_us);
            rc = send_all(s_client, part, pl);
            if (!rc) rc = send_all(s_client, data, len);
            if (!rc) rc = send_all(s_client, "\r\n", 2);
            if (!rc) g_st.bytes_sent += pl + len + 2;
            break;
        }
        case XMODE_TCP:
            rc = send_all(s_client, &h, sizeof(h));
            if (!rc) rc = send_all(s_client, data, len);
            if (!rc) g_st.bytes_sent += sizeof(h) + len;
            break;
        case XMODE_UDP1: {
            struct iovec iov[2] = {{&h, sizeof(h)}, {(void *)data, len}};
            rc = udp_sendv(&to, iov, 2) < 0 ? -1 : 0;
            if (!rc) g_st.bytes_sent += sizeof(h) + len;
            break;
        }
        case XMODE_UDPC: {
            int pl = g_cfg.payload;
            uint16_t cnt = (len + pl - 1) / pl;
            h.chunk_cnt = cnt;
            for (uint16_t i = 0; i < cnt && !rc; i++) {
                size_t off = (size_t)i * pl;
                size_t n = len - off < (size_t)pl ? len - off : (size_t)pl;
                h.chunk_idx = i;
                h.chunk_off = off;
                memcpy(hdr_chunk, &h, sizeof(h));
                struct iovec iov[2] = {{hdr_chunk, sizeof(h)}, {(void *)(data + off), n}};
                rc = udp_sendv(&to, iov, 2) < 0 ? -1 : 0;
                if (!rc) g_st.bytes_sent += sizeof(h) + n;
                if (i + 1 < cnt) pace();
            }
            break;
        }
        case XMODE_RTP:
            rc = send_rtp(&to, fb, data, len, fid, t_vs, h.d_send_us);
            break;
        default:
            break;
        }
        uint64_t t_done = now_us();
        prev_send_us = (uint32_t)(t_done - t_send);
        g_st.sum_send_us += prev_send_us;
        if (sw) free(sw);
        esp_camera_fb_return(fb);
        fid++;
        if (rc) {
            g_st.frames_dropped_send++;
            if (mode == XMODE_HTTP || mode == XMODE_TCP) close_client();
        } else {
            g_st.frames_sent++;
        }
    }
}
