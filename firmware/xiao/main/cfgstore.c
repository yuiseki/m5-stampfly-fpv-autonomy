// Boot configuration kept in NVS ("save" / "unsave" on the control channel).
// On a StampFly the XIAO loses power whenever the battery is pulled, so every flight starts from a fresh boot.
// With a saved configuration it comes up already streaming to the saved receiver, and the receiver only listens:
// no discovery, defaults, set or clock sync round trips are needed before the first frame (fw 0.6.0).
#include <string.h>
#include "nvs.h"
#include "esp_log.h"
#include "xcam.h"

static const char *TAG = "cfgstore";
#define NS "xcam"
#define KEY "boot"
#define MAGIC 0x78636731u  // "xcg1"; bump when xcfg_t changes meaning

typedef struct {
    uint32_t magic;
    uint32_t size;
    xcfg_t cfg;
} stored_t;

bool cfg_load_boot(xcfg_t *out)
{
    nvs_handle_t h;
    if (nvs_open(NS, NVS_READONLY, &h) != ESP_OK) return false;
    static stored_t s;  // called from main, whose stack is small
    size_t n = sizeof(s);
    esp_err_t r = nvs_get_blob(h, KEY, &s, &n);
    nvs_close(h);
    if (r != ESP_OK) return false;
    if (n != sizeof(s) || s.magic != MAGIC || s.size != sizeof(xcfg_t)) {
        ESP_LOGW(TAG, "stored boot config ignored (size %u, magic %08lx): saved by another firmware", (unsigned)n,
                 (unsigned long)s.magic);
        return false;
    }
    *out = s.cfg;
    return true;
}

esp_err_t cfg_save_boot(const xcfg_t *c)
{
    nvs_handle_t h;
    esp_err_t r = nvs_open(NS, NVS_READWRITE, &h);
    if (r != ESP_OK) return r;
    static stored_t s;
    s = (stored_t){.magic = MAGIC, .size = sizeof(xcfg_t), .cfg = *c};
    r = nvs_set_blob(h, KEY, &s, sizeof(s));
    if (r == ESP_OK) r = nvs_commit(h);
    nvs_close(h);
    return r;
}

esp_err_t cfg_clear_boot(void)
{
    nvs_handle_t h;
    esp_err_t r = nvs_open(NS, NVS_READWRITE, &h);
    if (r != ESP_OK) return r;
    r = nvs_erase_key(h, KEY);
    if (r == ESP_ERR_NVS_NOT_FOUND) r = ESP_OK;
    if (r == ESP_OK) r = nvs_commit(h);
    nvs_close(h);
    return r;
}
