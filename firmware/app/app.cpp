// sf::app hooks for the autonomy link (built into the stock vehicle firmware via SF_APP_DIR).
//
// The stock controller and estimator are used unchanged. start() adds one task, LinkTask, that
//   - takes over the ESP-NOW receive callback (the stock one only understands the 14-byte transmitter packet, so a
//     stock transmitter can no longer be paired while this app runs),
//   - hands every frame to LinkCore (link_core.hpp) and applies what it decides,
//   - in stick mode (STICK frames) publishes the host's sticks and mode switch on the transmitter's topics
//     (link_core.hpp),
//   - sends SfaTelem to the bridge at 50 Hz (2 Hz broadcast until a bridge has spoken, so it can find us),
//   - mutes the buzzer while no battery is connected (battery_mute.hpp) and unmutes it when one is,
//   - drains the raw flow (log_flow) and gyro (log_stream) rings into TELEM (raw_accum.hpp). Both rings feed the
//     stock WiFi Data Stream, which is not used here (no WiFi credentials): a WiFi capture would compete for them.
#include <cmath>
#include <cstring>

#include "app_hooks.hpp"
#include "battery_mute.hpp"
#include "esp_log.h"
#include "esp_mac.h"
#include "esp_now.h"
#include "esp_timer.h"
#include "esp_wifi.h"
#include "flight_limits.hpp"
#include "flight_state.hpp"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "link_core.hpp"
#include "params.hpp"
#include "raw_accum.hpp"
#include "rotate_guidance.hpp"
#include "sf_api.hpp"
#include "sf_math.hpp"
#include "stock_hooks.hpp"
#include "topics.hpp"

extern "C" void sf_api_inject_line(const char* line); // tasks/api_task.cpp

static const char* TAG = "SfaLink";

namespace {

constexpr UBaseType_t kTaskPriority = 5;
constexpr uint32_t kTaskStack = 6144;
constexpr BaseType_t kTaskCore = 0;
constexpr uint32_t kTelemPeriodUs = 20000;       // 50 Hz
constexpr uint32_t kBeaconPeriodUs = 500000;     // 2 Hz broadcast while no bridge is bound
constexpr float kBattEmptyV = 3.3f;              // same mapping as the stock ApiTask
constexpr float kBattFullV = 4.2f;
const uint8_t kBroadcast[6] = {0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};

struct RxItem {
    uint8_t mac[6];
    int8_t rssi;
    uint8_t len;
    uint32_t t_us;
    uint8_t data[SFA_MAX_FRAME];
};

QueueHandle_t g_rx = nullptr;
volatile int8_t g_last_rssi = 0;
uint32_t g_rx_dropped = 0;

void on_recv(const esp_now_recv_info_t* info, const uint8_t* data, int len)
{ // WiFi task context: copy and hand off, nothing else
    if (!g_rx || !info || !data || len <= 0 || len > SFA_MAX_FRAME) return;
    if (len < 2 || data[0] != SFA_MAGIC0 || data[1] != SFA_MAGIC1) return;
    RxItem it;
    std::memcpy(it.mac, info->src_addr, 6);
    it.rssi = info->rx_ctrl ? static_cast<int8_t>(info->rx_ctrl->rssi) : 0;
    it.len = static_cast<uint8_t>(len);
    it.t_us = static_cast<uint32_t>(esp_timer_get_time());
    std::memcpy(it.data, data, len);
    if (xQueueSend(g_rx, &it, 0) != pdTRUE) g_rx_dropped++;
}

void ensure_peer(const uint8_t mac[6])
{
    if (esp_now_is_peer_exist(mac)) return;
    esp_now_peer_info_t peer = {};
    std::memcpy(peer.peer_addr, mac, 6);
    peer.channel = 0; // the radio's current channel
    peer.ifidx = WIFI_IF_STA;
    peer.encrypt = false;
    const esp_err_t r = esp_now_add_peer(&peer);
    if (r != ESP_OK) ESP_LOGW(TAG, "add_peer: %s", esp_err_to_name(r));
}

struct Fx : sfa::LinkCore::Effects {
    const uint8_t* dst = kBroadcast;
    bool inject(const char* line) override
    {
        ESP_LOGI(TAG, "inject: %s", line);
        sf_api_inject_line(line); // drops silently if its 8-slot ring is full; LinkCore repeats what matters
        return true;
    }
    void velocity(float vx, float vy, float vz, float vyaw) override
    {
        sf::GuidanceTarget t{};
        t.mode = 2; // velocity guidance, the same path as the stock `rc` command
        t.vx = vx;
        t.vy = vy;
        t.vz = vz;
        t.vyaw = vyaw;
        t.timestamp = static_cast<uint32_t>(esp_timer_get_time());
        sf::command_target.publish(t);
    }
    void send(const uint8_t* frame, size_t n) override
    {
        uint8_t buf[SFA_MAX_FRAME];
        std::memcpy(buf, frame, n);
        if (buf[3] == SFA_T_PONG) { // stamp the transmit time as late as possible
            auto* p = reinterpret_cast<SfaPong*>(buf);
            p->dev_tx_us = static_cast<uint32_t>(esp_timer_get_time());
            sfa_seal(buf, n);
        }
        esp_now_send(dst, buf, n);
    }
    // Bench motor test over the link, the same topic the stock `motor all|test` CLI writes. The stock ControlTask
    // applies it only while DISARMED and stops at expiry_us by itself.
    void bench_motor(uint8_t motor_id, float duty, uint32_t duration_ms) override
    {
        const uint32_t now = static_cast<uint32_t>(esp_timer_get_time());
        sf::MotorTest t{};
        t.active = true;
        t.motor_id = motor_id;
        t.duty = duty;
        t.expiry_us = now + duration_ms * 1000u;
        t.timestamp = now;
        sf::motor_test.publish(t);
        ESP_LOGI(TAG, "bench motor %u duty %.2f for %u ms", motor_id, static_cast<double>(duty),
                 static_cast<unsigned>(duration_ms));
    }
    // Sticks and the mode switch, published where the stock transmitter path (sf_comm -> sf_command) publishes
    // them. The stock ESP-NOW receive callback is replaced by this app, so nothing else writes these topics.
    void sticks(float throttle, float climb, float roll, float pitch, float yaw) override
    {
        sf::CommandSetpoint sp{};
        sp.throttle = throttle; // STABILIZE: direct thrust
        sp.throttle_axis = climb; // ALT_HOLD: climb rate; 0 in position hold, no climb or descent from the "pilot"
        sp.roll = roll;
        sp.pitch = pitch;
        sp.yaw = yaw;
        sp.source = 0; // CommandSource::ESPNOW
        sp.timestamp = static_cast<uint32_t>(esp_timer_get_time()) | 1u; // 0 means "never received"
        sf::command_setpoint.publish(sp);
    }
    void pilot_mode(sfa::LinkCore::Mode m) override
    {
        sf::PilotRequest r{}; // arm stays false: ARM is a toggle on its rising edge, never sent from here
        r.pos_hold = m == sfa::LinkCore::Mode::PosHold;
        r.alt_hold = m == sfa::LinkCore::Mode::AltHold;
        r.source = 0;
        r.timestamp = static_cast<uint32_t>(esp_timer_get_time()) | 1u;
        sf::pilot_request.publish(r);
    }
    void bench_stop() override
    {
        sf::MotorTest off{};
        off.active = false;
        off.timestamp = static_cast<uint32_t>(esp_timer_get_time());
        sf::motor_test.publish(off);
        ESP_LOGI(TAG, "bench motor stop");
    }
};

sfa::LinkCore::View view_now()
{
    const sf::SystemMode m = sf::api::current_mode();
    const sf::StateEstimate e = sf::api::estimate_latest();
    const sf::SensorSnapshot snap = sf::sensor_snapshot.latest();
    return {m.state, m.armed, -e.position[2], std::hypot(e.velocity[0], e.velocity[1]), snap.tof_valid ? snap.tof_distance : 0.0f};
}

uint16_t to_u16(float x, float lo, float hi)
{
    if (!std::isfinite(x)) return 0;
    x = x < lo ? lo : (x > hi ? hi : x);
    return static_cast<uint16_t>(std::lround(x));
}

// Move every pending raw flow and gyro sample into acc. The rings drop their oldest entry when full (8 flow = 80 ms,
// 32 gyro = 80 ms), so this runs on every 50 Hz tick, whether or not a TELEM is sent.
void drain_raw(sfa::RawAccum& acc)
{
    sf::FlowData f;
    while (sf::log_flow.read(f)) acc.add_flow(f.dx, f.dy, f.squal);
    sf::LogStreamSample s;
    while (sf::log_stream.read(s)) {
        acc.add_gyro(s.gyro[0], s.gyro[1]);
        acc.add_accel(s.accel[0], s.accel[1], s.accel[2]);
    }
}

void build_telem(SfaTelem& t, sfa::LinkCore& core, uint32_t now_us, const sfa::RawAccum::Out& raw)
{
    std::memset(&t, 0, sizeof t);
    sfa_header(&t.h, SFA_T_TELEM);
    t.seq = core.next_tx_seq();
    const sf::SystemMode m = sf::api::current_mode();
    const sf::StateEstimate e = sf::api::estimate_latest();
    const sf::ImuData imu = sf::api::imu_latest();
    const sf::MotorOutput mo = sf::api::motor_latest();
    const sf::PowerData pw = sf::api::power_latest();
    // sensor_tof is a single-consumer queue owned by ImuTask: peek its mirror instead of stealing samples
    const sf::SensorSnapshot snap = sf::sensor_snapshot.latest();
    t.t_us = e.timestamp;
    t.state = m.state;
    t.mode = m.sub_mode;
    t.flags = core.flags();
    if (m.armed) t.flags |= SFA_TF_ARMED;
    if (static_cast<sf::FlightState>(m.state) == sf::FlightState::FLYING) t.flags |= SFA_TF_FLYING;
    t.battery_mv = to_u16(pw.voltage * 1000.0f, 0, 65535);
    t.battery_pct = static_cast<uint8_t>(to_u16((pw.voltage - kBattEmptyV) / (kBattFullV - kBattEmptyV) * 100.0f, 0, 100));
    t.last_cmd_seq = core.last_cmd_seq();
    t.cmd_age_ms = core.cmd_age_ms(now_us);
    const sf::math::Quat q(e.attitude[0], e.attitude[1], e.attitude[2], e.attitude[3]);
    const sf::math::Vec3 eu = q.to_euler();
    for (int i = 0; i < 3; i++) {
        t.pos[i] = e.position[i];
        t.vel[i] = e.velocity[i];
        t.gyro[i] = imu.gyro[i];
        t.accel[i] = imu.accel[i];
    }
    t.att[0] = eu.x;
    t.att[1] = eu.y;
    t.att[2] = eu.z;
    t.tof_bottom_mm = snap.tof_valid ? to_u16(snap.tof_distance * 1000.0f, 0, 65535) : 0;
    for (int i = 0; i < 4; i++) t.motor[i] = to_u16(mo.duty[i] * 1000.0f, 0, 1000);
    t.rssi = g_last_rssi;
    // controller internals (all Latest topics: reading does not consume)
    const sf::GuidanceTarget g = sf::command_target.latest();
    const sf::ControllerStatus cs = sf::controller_status.latest();
    t.arm_block = m.arm_block;
    t.guid_mode = g.mode;
    t.ctrl_bits = static_cast<uint8_t>((cs.guidance_active ? 1 : 0) | (cs.takeoff_reached ? 2 : 0));
    t.guid_alt_m = -g.position[2];
    t.throttle_axis = sf::command_setpoint.latest().throttle_axis;
    t.thrust_n = sf::control_output.latest().thrust;
    t.ctrl_vz_up = cs.vertical_velocity_up;
    t.flow_dx = raw.flow_dx;
    t.flow_dy = raw.flow_dy;
    t.flow_n = raw.flow_n;
    t.flow_squal = raw.flow_squal;
    t.gyro_avg[0] = raw.gyro_avg[0];
    t.gyro_avg[1] = raw.gyro_avg[1];
    t.gyro_n = raw.gyro_n;
    t.accel_z_avg = raw.accel_z_avg;
    t.accel_z_std = raw.accel_z_std;
    t.accel_z_min = raw.accel_z_min;
    t.accel_z_max = raw.accel_z_max;
    t.accel_n = raw.accel_n;
    t.accel_bias_z = e.accel_bias[2];
    for (int i = 0; i < 2; i++) {
        t.accel_xy_avg[i] = raw.accel_xy_avg[i];
        t.accel_xy_std[i] = raw.accel_xy_std[i];
    }
    sfa_seal(&t, sizeof t);
}

// Tell the StateManager a "transmitter" is bound. An unpaired vehicle boots into PairingState::Pairing, which blocks
// ARM ("error pairing in progress"); the stock comm can no longer finish a pairing because this app owns the
// ESP-NOW receive callback, so the bridge takes the transmitter's place. Found in the SILS test (sim/), 2026-12-04.
void report_bound(const uint8_t mac[6])
{
    sf::PairingComplete pc{};
    std::memcpy(pc.controller_mac, mac, 6);
    pc.bound = true;
    pc.restored = false;
    pc.timestamp = static_cast<uint32_t>(esp_timer_get_time()) | 1u; // 0 means "never published"
    sf::pairing_complete.publish(pc);
}

void apply_battery_mute(sfa::BatteryMute& bm, uint32_t now_us)
{
    const sfa::BatteryMute::Change c = bm.update(sf::sensor_power.latest().voltage, now_us);
    if (c == sfa::BatteryMute::kNone) return;
    sf::UiCommand u{};
    u.command = static_cast<uint8_t>(sf::UiCmd::SoundMute); // same command as the stock CLI `sound on|off`
    u.value = (c == sfa::BatteryMute::kMute) ? 1 : 0;
    u.timestamp = now_us;
    sf::ui_command.publish(u);
    ESP_LOGI(TAG, "buzzer %s (battery %s)", u.value ? "muted" : "unmuted", u.value ? "absent" : "present");
}

sfa::LinkCore::Config config_from_params()
{
    sfa::LinkCore::Config c; // timings: 0.3 s hover, 2 s land (link_core.hpp)
    sf::params::get_float("position.stick_vel", c.vmax_h);
    sf::params::get_float("altitude.climb_rate", c.vmax_up);
    sf::params::get_float("altitude.descent_rate", c.vmax_down);
    c.yaw_rate_max = sf::rotate_guidance::kYawRateLimitRadPerSec;
    c.alt_ceiling_m = sf::limits::kAltitudeCeilingM;
    return c;
}

void LinkTask(void*)
{
    static sfa::LinkCore core(config_from_params()); // static: keeps the large state off the task stack
    Fx fx;
    ensure_peer(kBroadcast);
    ESP_ERROR_CHECK(esp_now_register_recv_cb(&on_recv)); // replaces the stock transmitter callback
    uint8_t ch = 0;
    wifi_second_chan_t second;
    esp_wifi_get_channel(&ch, &second);
    ESP_LOGI(TAG, "autonomy link up on channel %u (hover %u ms, land %u ms)", ch,
             static_cast<unsigned>(sfa::LinkCore::Config{}.hover_ms),
             static_cast<unsigned>(sfa::LinkCore::Config{}.land_ms));

    uint32_t next_telem = static_cast<uint32_t>(esp_timer_get_time());
    uint32_t next_beacon = next_telem;
    bool bound_logged = false;
    sfa::BatteryMute battery_mute;
    sfa::RawAccum raw_acc;
    RxItem it;
    for (;;) {
        const uint32_t now0 = static_cast<uint32_t>(esp_timer_get_time());
        const int32_t wait_us = static_cast<int32_t>(next_telem - now0);
        const TickType_t wait = wait_us > 0 ? pdMS_TO_TICKS(wait_us / 1000) : 0;
        if (xQueueReceive(g_rx, &it, wait) == pdTRUE) {
            const sfa::LinkCore::View v = view_now();
            core.on_frame(it.mac, it.data, it.len, it.t_us, v, fx);
            if (core.has_peer() && std::memcmp(core.peer(), it.mac, 6) == 0) {
                g_last_rssi = it.rssi;
                if (fx.dst != core.peer() || !bound_logged) {
                    ensure_peer(core.peer());
                    fx.dst = core.peer();
                    report_bound(core.peer());
                    ESP_LOGI(TAG, "bridge " MACSTR, MAC2STR(core.peer()));
                    bound_logged = true;
                }
            }
        }
        const uint32_t now = static_cast<uint32_t>(esp_timer_get_time());
        if (static_cast<int32_t>(now - next_telem) >= 0) {
            next_telem += kTelemPeriodUs;
            if (static_cast<int32_t>(now - next_telem) > static_cast<int32_t>(kTelemPeriodUs)) next_telem = now;
            core.tick(now, view_now(), fx);
            apply_battery_mute(battery_mute, now);
            drain_raw(raw_acc);
            const sfa::RawAccum::Out raw = raw_acc.take();
            if (core.has_peer() || static_cast<int32_t>(now - next_beacon) >= 0) {
                SfaTelem t;
                build_telem(t, core, now, raw);
                fx.send(reinterpret_cast<const uint8_t*>(&t), sizeof t);
                next_beacon = now + kBeaconPeriodUs;
            }
        }
    }
}

}  // namespace

namespace sf::app {

sf::IController& controller() { return stock::controller(); }
sf::IEstimator& estimator() { return stock::estimator(); }

void start()
{
    g_rx = xQueueCreate(16, sizeof(RxItem));
    xTaskCreatePinnedToCore(LinkTask, "SfaLinkTask", kTaskStack, nullptr, kTaskPriority, nullptr, kTaskCore);
}

}  // namespace sf::app
