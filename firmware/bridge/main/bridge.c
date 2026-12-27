/*
 * sfa_bridge — USB serial <-> ESP-NOW relay for the StampFly autonomy link. Runs on any ESP32-S3 with native USB.
 *
 * Host -> bridge: COBS-encoded sfa frames, each terminated by 0x00 (protocol/sfa_link.h). Every valid frame is sent
 * over ESP-NOW to the vehicle (unicast once found, broadcast before that), one at a time and of the setpoints only the
 * newest (tx_latest.h).
 * Vehicle -> bridge: every valid sfa frame is forwarded to the host the same way.
 * Bridge -> host: SfaBridge status twice a second.
 *
 * The channel is the vehicle's, SFA_CHANNEL (its parameter wifi.channel, 1 by default). Built with SFA_CHANNEL=0 the
 * bridge looks for the vehicle instead, which can end on the neighbouring channel when the vehicle is close: it is then
 * as loud there, and most telemetry is lost (10 instead of 50 a second, 2026-12-27).
 * Finding the vehicle: the vehicle broadcasts telemetry at 2 Hz until a bridge talks to it. Until telemetry is heard
 * (or after 3 s without it) the bridge hops channels 1..13, 600 ms each, and stays on the one where it hears a vehicle
 * loudest (chan_scan.h): a close one is also heard on the channels next to its own.
 */
#include <string.h>

#include "chan_scan.h"
#include "driver/usb_serial_jtag.h"
#include "esp_event.h"
#include "esp_mac.h"
#include "esp_netif.h"
#include "esp_now.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "nvs_flash.h"
#include "sfa_link.h"
#include "tx_latest.h"

#ifndef SFA_CHANNEL
#define SFA_CHANNEL 1 /* 0: look for the vehicle on all channels */
#endif
#define HOP_DWELL_MS 600 /* longer than the 500 ms beacon period, so one dwell always catches a beacon */
#define LOST_AFTER_MS 3000
#define STATUS_PERIOD_MS 500
#define ENC_MAX (SFA_MAX_FRAME + SFA_MAX_FRAME / 254 + 2)

typedef struct {
    uint8_t mac[6];
    int8_t rssi;
    uint8_t len;
    uint8_t data[SFA_MAX_FRAME];
} rx_item_t;

static const uint8_t BCAST[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
static QueueHandle_t s_rx;
static uint8_t s_peer[6];
static bool s_have_peer;
static uint8_t s_channel = SFA_CHANNEL ? SFA_CHANNEL : 1;
static volatile uint32_t s_last_vehicle_ms;
static volatile uint32_t s_tx_ok, s_tx_fail, s_rx_frames, s_rx_bad;
static uint16_t s_status_seq;
static tx_latest_t s_tx;
static portMUX_TYPE s_tx_lock = portMUX_INITIALIZER_UNLOCKED;
static TaskHandle_t s_tx_task;

static uint32_t now_ms(void) { return (uint32_t)(esp_timer_get_time() / 1000); }

static void on_sent(const esp_now_send_info_t* info, esp_now_send_status_t st)
{
    (void)info;
    if (st == ESP_NOW_SEND_SUCCESS) s_tx_ok++;
    else s_tx_fail++;
    taskENTER_CRITICAL(&s_tx_lock);
    tx_done(&s_tx);
    taskEXIT_CRITICAL(&s_tx_lock);
    xTaskNotifyGive(s_tx_task);
}

static void on_recv(const esp_now_recv_info_t* info, const uint8_t* data, int len)
{
    if (len <= 0 || len > SFA_MAX_FRAME) return;
    rx_item_t it;
    memcpy(it.mac, info->src_addr, 6);
    it.rssi = info->rx_ctrl ? info->rx_ctrl->rssi : -127;
    it.len = (uint8_t)len;
    memcpy(it.data, data, len);
    xQueueSend(s_rx, &it, 0);
}

static void add_peer(const uint8_t mac[6])
{
    if (esp_now_is_peer_exist(mac)) return;
    esp_now_peer_info_t p = {0};
    memcpy(p.peer_addr, mac, 6);
    p.channel = 0;
    p.ifidx = WIFI_IF_STA;
    esp_now_add_peer(&p);
}

static void set_channel(uint8_t ch)
{
    s_channel = ch;
    esp_wifi_set_channel(ch, WIFI_SECOND_CHAN_NONE);
}

static void host_write_frame(const uint8_t* frame, size_t n)
{
    uint8_t enc[ENC_MAX];
    size_t e = sfa_cobs_encode(frame, n, enc);
    enc[e++] = 0x00;
    usb_serial_jtag_write_bytes(enc, e, pdMS_TO_TICKS(5)); // host gone: drop rather than block the radio side
}

static void send_status(void)
{
    SfaBridge b = {0};
    sfa_header(&b.h, SFA_T_BRIDGE);
    b.seq = s_status_seq++;
    b.channel = s_channel;
    if (s_have_peer) memcpy(b.peer_mac, s_peer, 6);
    b.tx_ok = s_tx_ok;
    b.tx_fail = s_tx_fail;
    b.rx_frames = s_rx_frames;
    b.rx_bad = s_rx_bad;
    sfa_seal(&b, sizeof b);
    host_write_frame((const uint8_t*)&b, sizeof b);
}

/* vehicle -> host, channel hopping, status */
static void radio_task(void* arg)
{
    (void)arg;
    rx_item_t it;
    uint32_t next_hop = now_ms() + HOP_DWELL_MS, next_status = now_ms();
    bool scanning = SFA_CHANNEL == 0; /* from app_main: on channel 1, nothing heard yet */
    chan_scan_t scan;
    chan_scan_reset(&scan);
    for (;;) {
        if (xQueueReceive(s_rx, &it, pdMS_TO_TICKS(10)) == pdTRUE) {
            int t = sfa_check(it.data, it.len);
            if (t < 0) {
                if (it.len >= 2 && it.data[0] == SFA_MAGIC0 && it.data[1] == SFA_MAGIC1) s_rx_bad++;
            } else if (t >= 0x80) { /* vehicle -> host types only */
                if (!s_have_peer || (memcmp(it.mac, s_peer, 6) != 0 && now_ms() - s_last_vehicle_ms > LOST_AFTER_MS)) {
                    memcpy(s_peer, it.mac, 6);
                    s_have_peer = true;
                    add_peer(s_peer);
                }
                if (memcmp(it.mac, s_peer, 6) == 0) {
                    if (scanning) chan_scan_heard(&scan, s_channel, it.rssi);
                    else s_last_vehicle_ms = now_ms();
                    s_rx_frames++;
                    host_write_frame(it.data, it.len);
                }
            }
        }
        uint32_t now = now_ms();
        if (SFA_CHANNEL == 0 && !scanning && now - s_last_vehicle_ms > LOST_AFTER_MS) {
            scanning = true;
            chan_scan_reset(&scan);
            set_channel(1);
            next_hop = now + HOP_DWELL_MS;
        } else if (scanning && (int32_t)(now - next_hop) >= 0) {
            bool stay;
            set_channel(chan_scan_next(&scan, s_channel, &stay));
            scanning = !stay;
            s_last_vehicle_ms = now;
            next_hop = now + HOP_DWELL_MS;
        }
        if ((int32_t)(now - next_status) >= 0) {
            send_status();
            next_status = now + STATUS_PERIOD_MS;
        }
    }
}

/* to the vehicle: the next frame as soon as the radio is done with the last */
static void tx_task(void* arg)
{
    (void)arg;
    tx_frame_t f;
    for (;;) {
        ulTaskNotifyTake(pdTRUE, 1);
        taskENTER_CRITICAL(&s_tx_lock);
        bool have = tx_next(&s_tx, now_ms(), &f);
        taskEXIT_CRITICAL(&s_tx_lock);
        if (have && esp_now_send(s_have_peer && !tx_broadcast(&f) ? s_peer : BCAST, f.data, f.len) != ESP_OK) {
            s_tx_fail++;
            taskENTER_CRITICAL(&s_tx_lock);
            tx_done(&s_tx); /* there will be no callback */
            taskEXIT_CRITICAL(&s_tx_lock);
        }
    }
}

/* host -> vehicle */
static void usb_task(void* arg)
{
    (void)arg;
    uint8_t chunk[128], acc[ENC_MAX], frame[SFA_MAX_FRAME];
    size_t n_acc = 0;
    bool overflow = false;
    for (;;) {
        int r = usb_serial_jtag_read_bytes(chunk, sizeof chunk, pdMS_TO_TICKS(20));
        for (int i = 0; i < r; i++) {
            if (chunk[i] != 0x00) {
                if (n_acc < sizeof acc) acc[n_acc++] = chunk[i];
                else overflow = true;
                continue;
            }
            size_t n = (!overflow && n_acc) ? sfa_cobs_decode(acc, n_acc, frame) : 0;
            n_acc = 0;
            overflow = false;
            if (n == 0 || sfa_check(frame, n) < 0) continue;
            taskENTER_CRITICAL(&s_tx_lock);
            tx_put(&s_tx, frame, (uint8_t)n);
            taskEXIT_CRITICAL(&s_tx_lock);
            xTaskNotifyGive(s_tx_task);
        }
    }
}

void app_main(void)
{
    esp_err_t e = nvs_flash_init();
    if (e == ESP_ERR_NVS_NO_FREE_PAGES || e == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        nvs_flash_erase();
        nvs_flash_init();
    }
    usb_serial_jtag_driver_config_t ucfg = {.rx_buffer_size = 1024, .tx_buffer_size = 4096};
    usb_serial_jtag_driver_install(&ucfg);
    esp_netif_init();
    esp_event_loop_create_default();
    wifi_init_config_t wcfg = WIFI_INIT_CONFIG_DEFAULT();
    esp_wifi_init(&wcfg);
    esp_wifi_set_storage(WIFI_STORAGE_RAM);
    esp_wifi_set_mode(WIFI_MODE_STA);
    esp_wifi_set_country_code("JP", false); /* channels 12-13 may be used actively */
    esp_wifi_start();
    esp_wifi_set_ps(WIFI_PS_NONE);          /* no power-save latency */
    set_channel(s_channel);
    tx_reset(&s_tx);
    xTaskCreatePinnedToCore(tx_task, "tx", 4096, NULL, 7, &s_tx_task, 1);
    esp_now_init();
    esp_now_register_send_cb(on_sent);
    esp_now_register_recv_cb(on_recv);
    add_peer(BCAST);
    s_rx = xQueueCreate(32, sizeof(rx_item_t));
    xTaskCreatePinnedToCore(radio_task, "radio", 4096, NULL, 6, NULL, 0);
    xTaskCreatePinnedToCore(usb_task, "usb", 4096, NULL, 5, NULL, 1);
}
