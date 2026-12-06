// SILS build only (SF_APP_DIR=sim/sils_app): the UNMODIFIED firmware/app/app.cpp, with the bridge replaced by a
// lockstep pipe to a host process (sim/stampfly_fpv/sils_link.py).
//
// esp_now_send is diverted to sim_capture_send() for app.cpp's calls only: esp_now.h is included first (so the host
// shim's own definition keeps its name), then the macro renames the calls inside app.cpp. The capture keeps what
// the app transmits and, on its first call (inside LinkTask, i.e. with the emulated RTOS running), starts
// DriverTask, which plays the bridge: it delivers the host's sfa frames through the SILS ESP-NOW hub
// (sils_espnow_deliver), exactly where the Wi-Fi stack would on hardware.
//
// The SILS scheduler runs one task at a time on a virtual clock, so while DriverTask blocks on the pipe the whole
// simulation stands still: the host decides how far the clock advances between its frames (lockstep).
//
// Pipe protocol, text lines. Paths in SFASIM_TO_HOST and SFASIM_FROM_HOST (FIFOs).
//   to host, once per step:
//     S <t_us> <state> <mode> <armed> <px py pz> <vx vy vz> <qw qx qy qz> <wx wy wz> <vbat>   truth (NED, FRD)
//     F <hex>            every frame the app sent since the previous step (TELEM, ACK, PONG)
//     .
//   from host, once per step:
//     F <hex>            frames to deliver to the vehicle, in order
//     . <ms>             advance the clock by <ms> milliseconds, then report again
//     Q                  quit
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "esp_mac.h"
#include "esp_now.h"
#ifndef MACSTR // the host esp_mac.h shim lacks the log helpers
#define MACSTR "%02x:%02x:%02x:%02x:%02x:%02x"
#define MAC2STR(a) (a)[0], (a)[1], (a)[2], (a)[3], (a)[4], (a)[5]
#endif
#include "plant.hpp"

extern "C" void sils_espnow_deliver(const uint8_t* src_mac, const uint8_t* data, int len);
// The plant lives in an anonymous namespace in emu_main.cpp. The build links with
// -Wl,--wrap=sils_board_attach_plant (sim/sils_app/build.sh), so the call that hands it to the virtual board
// comes through here first.
extern "C" void __real_sils_board_attach_plant(void* plant);
static sils::Plant* g_truth_plant = nullptr;
extern "C" void __wrap_sils_board_attach_plant(void* plant)
{
    g_truth_plant = static_cast<sils::Plant*>(plant);
    __real_sils_board_attach_plant(plant);
}
static esp_err_t sim_capture_send(const uint8_t* peer, const uint8_t* data, size_t len);
#define esp_now_send sim_capture_send
#include "../../firmware/app/app.cpp"
#undef esp_now_send

namespace {

const uint8_t kSimBridge[6] = {0x02, 0x11, 0x22, 0x33, 0x44, 0x55};
std::vector<std::vector<uint8_t>> g_sent; // frames from the app since the last report
bool g_driver_started = false;

int hexval(char c)
{
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

void report(FILE* out)
{
    const sils::Plant::Truth t = g_truth_plant->truth();
    const sf::SystemMode m = sf::api::current_mode();
    std::fprintf(out, "S %lld %u %u %d %.6f %.6f %.6f %.6f %.6f %.6f %.7f %.7f %.7f %.7f %.6f %.6f %.6f %.4f\n",
                 static_cast<long long>(esp_timer_get_time()), m.state, m.sub_mode, m.armed ? 1 : 0,
                 static_cast<double>(t.pos_ned.x), static_cast<double>(t.pos_ned.y), static_cast<double>(t.pos_ned.z),
                 static_cast<double>(t.vel_ned.x), static_cast<double>(t.vel_ned.y), static_cast<double>(t.vel_ned.z),
                 static_cast<double>(t.q_nb.w), static_cast<double>(t.q_nb.x), static_cast<double>(t.q_nb.y),
                 static_cast<double>(t.q_nb.z), static_cast<double>(t.omega_frd.x),
                 static_cast<double>(t.omega_frd.y), static_cast<double>(t.omega_frd.z),
                 static_cast<double>(g_truth_plant->batteryVoltage()));
    for (const auto& f : g_sent) {
        std::fputs("F ", out);
        for (uint8_t b : f) std::fprintf(out, "%02x", b);
        std::fputc('\n', out);
    }
    g_sent.clear();
    std::fputs(".\n", out);
    std::fflush(out);
}

void DriverTask(void*)
{
    const char* to_host = std::getenv("SFASIM_TO_HOST");
    const char* from_host = std::getenv("SFASIM_FROM_HOST");
    if (!to_host || !from_host) {
        std::fprintf(stderr, "sils_app: set SFASIM_TO_HOST and SFASIM_FROM_HOST (see sim/stampfly_fpv/sils_link.py)\n");
        std::exit(2);
    }
    FILE* out = std::fopen(to_host, "w");
    FILE* in = std::fopen(from_host, "r");
    if (!out || !in) {
        std::perror("sils_app: pipe");
        std::exit(2);
    }
    char line[1024];
    for (;;) {
        report(out);
        int advance_ms = -1;
        while (advance_ms < 0) {
            if (!std::fgets(line, sizeof line, in) || line[0] == 'Q') {
                std::fflush(stdout);
                std::_Exit(0); // the host is done (or gone)
            }
            if (line[0] == 'F' && line[1] == ' ') {
                uint8_t buf[SFA_MAX_FRAME];
                size_t n = 0;
                for (const char* p = line + 2; hexval(p[0]) >= 0 && hexval(p[1]) >= 0 && n < sizeof buf; p += 2)
                    buf[n++] = static_cast<uint8_t>(hexval(p[0]) * 16 + hexval(p[1]));
                sils_espnow_deliver(kSimBridge, buf, static_cast<int>(n));
            } else if (line[0] == '.') {
                advance_ms = std::atoi(line + 1);
                if (advance_ms < 1) advance_ms = 1;
            }
        }
        vTaskDelay(pdMS_TO_TICKS(advance_ms));
    }
}

}  // namespace

static esp_err_t sim_capture_send(const uint8_t* peer, const uint8_t* data, size_t len)
{
    if (g_sent.size() < 4096) g_sent.emplace_back(data, data + len);
    if (!g_driver_started) {
        g_driver_started = true;
        xTaskCreatePinnedToCore(DriverTask, "SimBridge", 16384, nullptr, 3, nullptr, 0);
    }
    return esp_now_send(peer, data, len);
}
