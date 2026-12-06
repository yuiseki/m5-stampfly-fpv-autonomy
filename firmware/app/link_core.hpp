// LinkCore — the autonomy link's logic, free of ESP-IDF so it is unit-tested on the host (test/).
//
// app.cpp feeds it every ESP-NOW frame (on_frame) and calls tick() periodically; LinkCore answers through Effects:
//   inject()   -> sf_api_inject_line() (the stock Tello-style ApiTask runs takeoff/land/emergency/TEXT lines)
//   velocity() -> a mode-2 (velocity) GuidanceTarget, the same path the stock `rc` command uses
//   send()     -> esp_now_send() to the bound bridge
//   bench_motor() / bench_stop() -> the stock sf::motor_test topic (bench test, props off; the stock ControlTask
//                 runs it only while DISARMED and ends it by itself at the expiry)
//
// Failsafe (decided with the owner, 2026-12-04): any frame from the host keeps the link alive. While FLYING,
// after hover_ms without one the velocity goes to zero (hold position); after land_ms "land" is injected. Nothing
// Every zero-velocity hold (HOVER, failsafe stage 1, the end of a VEL stream) is followed by the stock `stop`,
// which re-targets position AND heading at the current pose: velocity mode holds no heading (hardware, 2026-12-04).
// here ever stops the motors in the air except an explicit EMERGENCY action. A bench motor test (ground only) is
// stopped after hover_ms of silence, so it cannot outlive the host.
#pragma once
#include <cstddef>
#include <cstdint>

#include "../../protocol/sfa_link.h"

namespace sfa {

class LinkCore {
public:
    struct Config {
        uint32_t hover_ms = 300;
        uint32_t land_ms = 2000;
        uint32_t rebind_silence_ms = 5000;
        uint32_t land_repeat_ms = 1000; // "land" again while still FLYING (injection can be dropped silently)
        float vmax_h = 0.4f;        // [m/s] horizontal, same as the stock rc full scale (position.stick_vel)
        float vmax_up = 0.5f;       // [m/s] altitude.climb_rate
        float vmax_down = 0.5f;     // [m/s] altitude.descent_rate
        float yaw_rate_max = 1.0f;  // [rad/s] sf::limits::kGuidanceYawRateMaxRadPerSec
        float alt_ceiling_m = 1.2f; // sf::limits::kAltitudeCeilingM
    };
    struct View {         // what LinkCore needs to know about the vehicle right now
        uint8_t state;    // sf::FlightState
        bool armed;
        float altitude_m; // -NED z
    };
    struct Effects {
        virtual bool inject(const char* line) = 0; // false when the API ring is full
        virtual void velocity(float vx, float vy, float vz, float vyaw) = 0;
        virtual void send(const uint8_t* frame, size_t n) = 0;
        virtual void bench_motor(uint8_t motor_id, float duty, uint32_t duration_ms) = 0; // id 0..3 or 0xFF
        virtual void bench_stop() = 0;
        virtual ~Effects() = default;
    };

    static constexpr uint8_t kStateTakeoff = 4;
    static constexpr uint8_t kStateFlying = 5;

    explicit LinkCore(const Config& c) : cfg_(c) {}

    void on_frame(const uint8_t src_mac[6], const uint8_t* p, size_t n, uint32_t now_us, const View& v,
                  Effects& fx);
    void tick(uint32_t now_us, const View& v, Effects& fx);

    bool has_peer() const { return has_peer_; }
    const uint8_t* peer() const { return peer_; }
    uint16_t last_cmd_seq() const { return last_cmd_seq_; }
    uint16_t cmd_age_ms(uint32_t now_us) const;
    uint8_t flags() const;
    uint16_t next_tx_seq() { return tx_seq_++; }

private:
    bool accept_sender(const uint8_t mac[6], uint32_t now_us, const View& v);
    void handle_vel(const SfaVel& f, uint32_t now_us, const View& v, Effects& fx);
    uint8_t handle_action(uint8_t action, const View& v, Effects& fx);
    uint8_t handle_text(const SfaTextHead& t, Effects& fx);
    uint8_t handle_bench(const SfaBench& f, uint32_t now_us, const View& v, Effects& fx);
    void send_ack(uint8_t ref_type, uint16_t ref_seq, uint8_t result, Effects& fx);
    void send_pong(const SfaPing& f, uint32_t now_us, Effects& fx);
    void try_stop(Effects& fx);

    Config cfg_;
    bool has_peer_ = false;
    uint8_t peer_[6] = {};
    bool heard_ = false;
    uint32_t last_rx_us_ = 0;   // any valid frame from the peer (link liveness)
    uint32_t last_vel_us_ = 0;
    bool vel_active_ = false;
    uint16_t last_cmd_seq_ = 0;
    uint32_t last_cmd_us_ = 0;
    bool hover_done_ = false;
    bool land_done_ = false;
    uint32_t land_sent_us_ = 0;
    uint16_t tx_seq_ = 0;
    bool stop_pending_ = false; // the stock `stop` (hold position + heading here) still to be injected
    bool bench_active_ = false;
    uint32_t bench_start_us_ = 0;
    uint32_t bench_ms_ = 0;
};

}  // namespace sfa
