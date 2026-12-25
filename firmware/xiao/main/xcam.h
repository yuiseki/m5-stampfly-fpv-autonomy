// Shared state and wire formats for the xcam firmware.
#pragma once
#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include "esp_camera.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/FreeRTOS.h"
#include "freertos/semphr.h"

#define XCAM_FW_VERSION "0.8.0"

// UDP/TCP ports (device side)
#define XCAM_CTRL_PORT 5000   // UDP text commands, ping/pong clock sync
#define XCAM_TCP_PORT 5002    // raw length-prefixed JPEG over TCP
#define XCAM_HTTP_PORT 80     // HTTP MJPEG (multipart/x-mixed-replace)
#define XCAM_HELLO_PORT 5009  // broadcast announcements (host side)

typedef enum {
    XMODE_STOP = 0,
    XMODE_NULL,   // capture only, nothing sent (measures camera rate)
    XMODE_HTTP,   // HTTP MJPEG over TCP
    XMODE_TCP,    // xc header + frame over TCP
    XMODE_UDP1,   // one UDP datagram per frame (may be IP-fragmented)
    XMODE_UDPC,   // app-layer chunked UDP
    XMODE_RTP,    // RTP/JPEG (RFC 2435) over UDP
    XMODE_UDPS,   // like UDPC, but each DMA transfer is sent as it arrives, before the frame is complete
    XMODE__COUNT
} xmode_t;

// Wire header. Little endian. Used by TCP, UDP1, UDPC. 44 bytes.
typedef struct __attribute__((packed)) {
    uint8_t magic[2];     // 'X','C'
    uint8_t ver;          // 1
    uint8_t fmt;          // pixformat_t of the payload (PIXFORMAT_JPEG etc.)
    uint32_t frame_id;    // increments per frame handed to the sender
    uint16_t chunk_idx;
    uint16_t chunk_cnt;
    uint32_t frame_size;  // payload bytes of the whole frame
    uint16_t width;
    uint16_t height;
    uint32_t chunk_off;   // payload byte offset of this chunk
    uint64_t t_vsync_us;  // esp_timer at VSYNC (start of sensor readout) = fb->timestamp
    uint32_t d_get_us;    // esp_camera_fb_get() returned, relative to t_vsync
    uint32_t d_send_us;   // first send call started, relative to t_vsync
    uint32_t prev_send_us;// duration of the send loop of frame_id-1 (0 if unknown)
} xc_hdr_t;
_Static_assert(sizeof(xc_hdr_t) == 44, "xc_hdr_t size");

typedef struct {
    // camera
    framesize_t framesize;
    pixformat_t pixformat;
    int quality;        // 0..63, lower is better
    int fb_count;
    camera_grab_mode_t grab;
    int xclk_mhz;
    int swjpeg;         // >0: software JPEG (frame2jpg) of a raw frame at this quality
    int aec;            // -1 = leave sensor default
    int aec_value;
    int agc;
    int agc_gain;
    int vflip, hmirror;
    int colorbar;       // sensor test pattern (bus integrity checks)
    int pll[6];         // OV3660 PLL override: mul, sys_div, pre_div, root_2x, seld5, pclk_div; mul=0 -> driver default
    int nregs;          // raw sensor register writes applied after every init (address:value)
    uint16_t reg_addr[8];
    uint8_t reg_val[8];
    // network
    xmode_t mode;
    uint32_t dst_ip;    // network byte order, for UDP modes; 0 = controller address
    uint16_t dst_port;
    uint16_t stats_port;
    int payload;        // UDPC/RTP payload bytes per datagram (excluding headers)
    int pace_us;        // gap between datagrams of one frame
    int agg;            // UDPS: bytes to collect before sending (0 = send each DMA transfer, 1 KB)
    int fps_limit;      // 0 = as fast as possible
    int ps;             // 0 none, 1 min modem, 2 max modem
    int nodelay;        // TCP_NODELAY
    int sndbuf;         // SO_SNDBUF for stream sockets, 0 = default
    int txpwr_qdbm;     // Wi-Fi max TX power in 0.25 dBm units (8..84), 0 = leave default
} xcfg_t;

typedef struct {
    uint32_t frames_got;
    uint32_t frames_sent;
    uint32_t frames_dropped_send;  // gave up on a frame due to send errors
    uint32_t cam_restarts;         // UDPS watchdog: camera rebuilt after 1 s without a camera event
    uint32_t fb_get_fail;
    uint32_t send_err;
    uint32_t enomem_retry;
    uint64_t bytes_sent;
    uint32_t wifi_disconnects;
    uint32_t sock_renewals;        // stream socket rebuilt because the receiver reported no progress ("rx")
    uint32_t tcp_clients;
    uint32_t swjpeg_fail;
    uint64_t sum_get_wait_us;      // time blocked inside fb_get
    uint64_t sum_send_us;
    uint64_t sum_swjpeg_us;
} xstats_t;

// Timing of the DMA transfers inside a frame, from the esp32-camera chunk hook (relative to the frame's VSYNC)
typedef struct {
    uint32_t n;            // frames finished (END or DROP)
    uint32_t n_noeoi;      // finished frames in which no JPEG EOI (FF D9) was seen
    uint64_t sum_first_us; // VSYNC -> first data transfer
    uint64_t sum_eoi_us;   // VSYNC -> transfer that carried the EOI
    uint64_t sum_end_us;   // VSYNC -> frame end (next VSYNC)
    uint32_t max_eoi_us, max_end_us;
    uint64_t sum_eoi_off;  // bytes up to and including the EOI
    uint64_t sum_len;      // bytes copied for the frame (multiple of the 1 KB transfer)
    uint32_t chunks;       // transfers in the last frame
} xprobe_t;
extern volatile xprobe_t g_probe;
void cam_probe_install(void);
// UDPS: chunk events from the camera driver's cam_task to the stream task
typedef struct {
    uint8_t kind;               // ESP_CAMERA_CHUNK_*
    const camera_fb_t *fb;
    uint32_t off, len;          // DATA: bytes at fb->buf[off..off+len), already cut at the EOI
    uint32_t eoi;               // DATA: 1 if this chunk ends with the JPEG EOI (the frame's data is complete)
    int64_t t_us;               // esp_timer time of the event
} xchunk_ev_t;
extern QueueHandle_t g_chunk_q;   // created by stream_task; NULL until then
extern volatile uint32_t g_chunk_q_ovf;
int cam_probe_snapshot(char *out, int cap);

extern xcfg_t g_cfg;
extern const xcfg_t g_cfg_default;
extern xstats_t g_st;
extern SemaphoreHandle_t g_cfg_lock;
extern volatile uint32_t g_ctrl_ip;    // last controller IPv4 (network order)
uint32_t stream_dst_ip(void);   // where the video and the stats go (main.c)
extern volatile bool g_reconfig;       // stream task must reinit camera
// No receiver has spoken (ping, rx, any command) for this long: camera off, Wi-Fi modem sleep. On the vehicle the
// chip reached 91 C streaming to nobody; idle it settles near 60 C. The first contact starts everything again.
#define XCAM_IDLE_AFTER_US 10000000LL
extern volatile int64_t g_peer_us;     // esp_timer time of the last datagram on the control port, 0 = none yet
extern volatile bool g_idle;           // the stream task has put the camera to rest
extern volatile bool g_renew_sock;     // stream task must open a new UDP socket (new source port)
extern char g_sensor_name[16];
extern uint16_t g_sensor_pid;

// cam.c
// Why the camera is up or down, from the last cam_init_from_cfg(): reported by "diag" and in every hello line
typedef struct {
    uint32_t attempts, ok, fail;   // cam_init_from_cfg() calls and their outcomes since boot
    uint32_t stalls;               // times a running camera stopped delivering and was rebuilt
    uint32_t bus_recoveries;       // times SDA was found low and clocked free
    int err;                       // esp_err_t of the last attempt
    int stage;                     // esp_camera_init_stage_t of the last attempt
    uint8_t sda_before, scl_before;// SCCB line levels before the last attempt (idle bus: 1 1)
    uint8_t sda, scl;              // ... after the recovery clocks, if any
    uint8_t ack_addr;              // SCCB address that answered, 0 if none
    uint16_t pid;                  // sensor ID read, 0 if none
    int64_t last_ok_us;            // esp_timer time of the last successful init, 0 if none
} xcamdiag_t;
extern xcamdiag_t g_camdiag;
enum { XFAULT_NONE = 0, XFAULT_INIT_FAILS, XFAULT_SDA_LOW };   // "camtest": faults injected for tests
extern volatile int g_cam_fault;
bool cam_is_up(void);
const char *cam_stage_name(int stage);
const char *cam_why(void);
int cam_diag_str(char *out, int cap);
esp_err_t cam_init_from_cfg(void);
void xcam_cam_deinit(void);
void cam_apply_sensor_settings(void);
const char *framesize_name(framesize_t fs);
framesize_t framesize_from_name(const char *s);
const char *pixformat_name(pixformat_t pf);
pixformat_t pixformat_from_name(const char *s);

// stream.c
void stream_task(void *arg);
const char *mode_name(xmode_t m);
xmode_t mode_from_name(const char *s);

// cfgstore.c
bool cfg_load_boot(xcfg_t *out);
esp_err_t cfg_save_boot(const xcfg_t *c);
esp_err_t cfg_clear_boot(void);

// ctrl.c
void ctrl_task(void *arg);
void apply_ps(void);
void hello_stats_task(void *arg);
int wifi_rssi(void);
