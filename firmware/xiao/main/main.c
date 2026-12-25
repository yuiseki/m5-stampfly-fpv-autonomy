// xcam: low-latency camera transport experiments on XIAO ESP32S3 Sense.
#include <string.h>
#include "esp_log.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_timer.h"
#include "esp_netif.h"
#include "nvs_flash.h"
#include "lwip/inet.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/event_groups.h"
#include "xcam.h"
#include "secrets.h"

static const char *TAG = "main";

const xcfg_t g_cfg_default = {
    .framesize = FRAMESIZE_QVGA, .pixformat = PIXFORMAT_JPEG, .quality = 12, .fb_count = 2,
    .grab = CAMERA_GRAB_LATEST, .xclk_mhz = 20, .swjpeg = 0,
    .aec = -1, .aec_value = -1, .agc = -1, .agc_gain = -1, .vflip = 1, .hmirror = 0,  // StampFly mount: sensor is upside down
    .mode = XMODE_STOP, .dst_ip = 0, .dst_port = 5004, .stats_port = 5010,
    .payload = 1200, .pace_us = 0, .agg = 0, .fps_limit = 0, .ps = 0, .nodelay = 1, .sndbuf = 0,
};
xcfg_t g_cfg;
xstats_t g_st;
SemaphoreHandle_t g_cfg_lock;
volatile uint32_t g_ctrl_ip;
volatile bool g_reconfig;
volatile bool g_renew_sock;
volatile int64_t g_peer_us;
volatile bool g_idle;
extern SemaphoreHandle_t g_reconfig_done;

static EventGroupHandle_t s_ev;
#define EV_GOT_IP BIT0

// Networks in order of preference. The first is optional (secrets.h): an access point of its own that also receives the
// video, e.g. a Raspberry Pi running scripts/field_pi.sh. On it the stream goes to the access point itself, whatever
// the saved dst says; dst is for the usual network.
typedef struct { const char *ssid, *pass; bool own_ap; } net_t;
static const net_t s_nets[] = {
#ifdef XCAM_OWN_AP_SSID
    {XCAM_OWN_AP_SSID, XCAM_OWN_AP_PASS, true},
#endif
    {XCAM_WIFI_SSID, XCAM_WIFI_PASS, false},
};
#define N_NETS ((int)(sizeof(s_nets) / sizeof(s_nets[0])))
static int s_net;               // the one being tried or in use
static bool s_up;               // s_net has given an address and not been lost since
static int64_t s_keep_until_us; // after losing a network that worked: keep trying it until then
#define KEEP_AFTER_LOSS_US 60000000
static volatile uint32_t s_ap_ip;

uint32_t stream_dst_ip(void)
{
    if (s_ap_ip) return s_ap_ip;
    return g_cfg.dst_ip ? g_cfg.dst_ip : g_ctrl_ip;
}

static void use_net(int i)
{
    s_net = i;
    wifi_config_t wc = {0};
    strncpy((char *)wc.sta.ssid, s_nets[i].ssid, sizeof(wc.sta.ssid));
    strncpy((char *)wc.sta.password, s_nets[i].pass, sizeof(wc.sta.password));
    wc.sta.threshold.authmode = WIFI_AUTH_WPA2_PSK;
    ESP_ERROR_CHECK(esp_wifi_set_config(WIFI_IF_STA, &wc));
}

static void on_wifi(void *arg, esp_event_base_t base, int32_t id, void *data)
{
    if (base == WIFI_EVENT && id == WIFI_EVENT_STA_START) {
        // connect is issued from app_main after the diagnostic scan
    } else if (base == WIFI_EVENT && id == WIFI_EVENT_STA_DISCONNECTED) {
        wifi_event_sta_disconnected_t *d = data;
        g_st.wifi_disconnects++;
        ESP_LOGW(TAG, "wifi disconnected reason=%d, reconnecting", d->reason);
        xEventGroupClearBits(s_ev, EV_GOT_IP);
        s_ap_ip = 0;
        if (s_up) s_keep_until_us = esp_timer_get_time() + KEEP_AFTER_LOSS_US;
        s_up = false;
        if (esp_timer_get_time() >= s_keep_until_us) use_net((s_net + 1) % N_NETS);
        esp_wifi_connect();
    } else if (base == IP_EVENT && id == IP_EVENT_STA_GOT_IP) {
        ip_event_got_ip_t *e = data;
        ESP_LOGI(TAG, "XCAM_IP " IPSTR " on %s", IP2STR(&e->ip_info.ip), s_nets[s_net].ssid);
        s_ap_ip = s_nets[s_net].own_ap ? e->ip_info.gw.addr : 0;
        s_up = true;
        g_renew_sock = true;
        xEventGroupSetBits(s_ev, EV_GOT_IP);
    }
}

static void wifi_start(void)
{
    s_ev = xEventGroupCreate();
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());
    esp_netif_create_default_wifi_sta();
    wifi_init_config_t ic = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&ic));
    // Japan: channels 1-13. The IDF default ("01") scans 12-13 only passively and needs the AP's country IE,
    // which NetworkManager's AP does not send, so an AP on ch13 was never found.
    ESP_ERROR_CHECK(esp_wifi_set_country_code("JP", false));
    esp_event_handler_register(WIFI_EVENT, ESP_EVENT_ANY_ID, on_wifi, NULL);
    esp_event_handler_register(IP_EVENT, IP_EVENT_STA_GOT_IP, on_wifi, NULL);
    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    use_net(0);
    ESP_ERROR_CHECK(esp_wifi_start());
    esp_wifi_set_ps(WIFI_PS_NONE);
}

// Log what the radio sees before joining (diagnostics: RSSI, channel, auth of the experiment AP)
static void wifi_scan_log(void)
{
    wifi_scan_config_t sc = {.show_hidden = false};
    if (esp_wifi_scan_start(&sc, true) != ESP_OK) return;
    uint16_t n = 20;
    static wifi_ap_record_t recs[20];  // ~2 KB: off the small main stack
    esp_wifi_scan_get_ap_records(&n, recs);
    for (int i = 0; i < n; i++) {
        ESP_LOGI(TAG, "SCAN ssid=%s rssi=%d ch=%d auth=%d bssid=%02x:%02x:%02x:%02x:%02x:%02x%s", recs[i].ssid,
                 recs[i].rssi, recs[i].primary, recs[i].authmode, recs[i].bssid[0], recs[i].bssid[1],
                 recs[i].bssid[2], recs[i].bssid[3], recs[i].bssid[4], recs[i].bssid[5],
                 strcmp((char *)recs[i].ssid, s_nets[0].ssid) ? "" : " <== preferred");
    }
}

void app_main(void)
{
    ESP_LOGI(TAG, "xcam fw %s reset_reason=%d", XCAM_FW_VERSION, esp_reset_reason());
    esp_err_t r = nvs_flash_init();
    if (r == ESP_ERR_NVS_NO_FREE_PAGES || r == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        nvs_flash_erase();
        nvs_flash_init();
    }
    g_cfg = g_cfg_default;
    static xcfg_t saved;  // not on the stack: main has only ~3.5 KB and the scan below needs most of it
    if (cfg_load_boot(&saved)) {
        g_cfg = saved;  // streams as soon as Wi-Fi is up (stream_task reads g_cfg.mode)
        struct in_addr d = {.s_addr = saved.dst_ip};
        ESP_LOGI(TAG, "boot config: mode=%s dst=%s port=%u", mode_name(saved.mode), inet_ntoa(d), saved.dst_port);
    }
    g_cfg_lock = xSemaphoreCreateMutex();
    g_reconfig_done = xSemaphoreCreateBinary();
    if (cam_init_from_cfg() != ESP_OK) ESP_LOGE(TAG, "camera init failed at boot; will retry on 'set'");
    wifi_start();
    wifi_scan_log();
    esp_wifi_connect();
    xEventGroupWaitBits(s_ev, EV_GOT_IP, pdFALSE, pdTRUE, portMAX_DELAY);
    apply_ps();
    xTaskCreatePinnedToCore(ctrl_task, "ctrl", 6144, NULL, 6, NULL, 0);
    xTaskCreatePinnedToCore(hello_stats_task, "stats", 6144, NULL, 3, NULL, 0);
    xTaskCreatePinnedToCore(stream_task, "stream", 8192, NULL, 5, NULL, 1);
}
