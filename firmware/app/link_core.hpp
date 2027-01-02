// LinkCore — the autonomy link's logic, free of ESP-IDF so it is unit-tested on the host (test/).
//
// app.cpp feeds it every ESP-NOW frame (on_frame) and calls tick() periodically; LinkCore answers through Effects:
//   inject()   -> sf_api_inject_line() (the stock Tello-style ApiTask runs takeoff/land/emergency/TEXT lines)
//   velocity() -> a mode-2 (velocity) GuidanceTarget, the same path the stock `rc` command uses
//   send()     -> esp_now_send() to the bound bridge
//   bench_motor() / bench_stop() -> the stock sf::motor_test topic (bench test, props off; the stock ControlTask
//                 runs it only while DISARMED and ends it by itself at the expiry)
//   sticks()   -> sf::command_setpoint, where the stock transmitter path puts the pilot's sticks
//   pilot_mode() -> sf::pilot_request, the transmitter's mode switch (position hold or STABILIZE)
//
// Stick mode (STICK frames, 2026-12-06): what a learned policy outputs is Angle-mode sticks, so the link can fly
// the vehicle the way a transmitter does. Take off and hover with the actions first; STICK frames while FLYING
// then switch the stock controller to STABILIZE and feed it the sticks (throttle is direct thrust: the host is
// responsible for the height). Stick mode ends back in position hold, at the current place, when
//   - no STICK frame came for stick_timeout_ms, or a HOVER / LAND / EMERGENCY action or a VEL frame arrives,
//   - the estimated height leaves [stick_floor_m, stick_ceiling_m] or the estimated horizontal speed exceeds
//     stick_max_speed; STICK is then refused until a HOVER action. The floor counts only after stick_low_ms without
//     a break: over a stool or a table the estimate follows the downward sensor to its top (hardware, 2026-12-26),
//   - the vehicle stops FLYING.
// GUIDE frames are the same with a climb rate in place of the throttle: the switch goes to ALT_HOLD, whose 400 Hz loop
// holds the rate and learns the hover thrust, so that a late or a wrong command cannot let the vehicle drop. All of the
// above holds for them too. The rate is never exactly zero, which would make ALT_HOLD hold the height above whatever is
// under the vehicle (a table, a stool) instead.
// On the way out roll, pitch and yaw go neutral at once but the throttle stays at its last value for
// stick_stop_delay_ms: until the stock StateTask has applied the switch the vehicle is still in STABILIZE, where a
// zero throttle is zero thrust (in SILS the vehicle sank 0.1..0.2 m at every handback before this, 2026-12-06).
// EMERGENCY and leaving FLYING drop the throttle at once.
// The stock StateTask applies the mode switch on its edge only and remembers STABILIZE at boot, so the first STICK
// frames only show it the switch at "position hold" (stick_prime_ms) before the sticks take over. The stock
// failsafe raises COMM_LOST when command_setpoint stops being refreshed after it was seen once, so from the first
// use on, neutral sticks are published on every tick while stick mode is off.
//
// Failsafe (decided 2026-12-04): any frame from the host keeps the link alive. While FLYING,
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
    enum class Mode : uint8_t { PosHold, Stabilize, AltHold };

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
        uint32_t stick_timeout_ms = 100;    // stick mode ends after this long without a STICK frame
        uint32_t stick_prime_ms = 60;       // "position hold" switch shown this long before the first takeover
        uint32_t stick_stop_delay_ms = 100; // the stock `stop` follows the switch back to position hold by this
        float stick_deadband = 0.05f;       // as sf_command applies to roll, pitch and yaw
        float climb_deadzone = 0.1f;        // the stock stick_deadzone_ of the ALT_HOLD throttle axis
        float climb_rate_max = SFA_GUIDE_CLIMB_MAX; // [m/s] at the axis' ends (altitude.climb_rate, .descent_rate)
        float guide_throttle = 0.7f;        // published with GUIDE; only acts if the vehicle were in STABILIZE after all
        float stick_floor_m = 0.2f;         // estimated height limits of stick mode
        uint32_t stick_low_ms = 1500;       // below stick_floor_m for this long: longer than a pass over a table
        float stick_ceiling_m = 1.6f;
        float stick_doubt_m = 0.3f;         // a range this much below the ceiling, or any above the floor, says the estimate is wrong, not the height:
                                            // over a stool and a bed it was up to 0.7 m off (hardware, 2026-12-31: ended 1.0 m up, "1.6"; 2027-01-02: 1.1 m up, "1.7") ...
        uint32_t stick_heard_ms = 1000;     // ... and has said so this lately: over a stool and behind it the range fails for 0.1 to 0.6 s
        float stick_far_m = 5.0f;           // ... unless the estimate is above this: then it is good for nothing. Behind a gate the range failed for 0.6 s, the
                                            // estimate went 0.9 m up in 1 s, and on to 2.4 m in six passes at 0.6 to 0.9 m (hardware, 2027-01-02)
        float stick_max_speed = 2.0f;       // [m/s] estimated horizontal speed limit of stick mode
    };
    struct View {         // what LinkCore needs to know about the vehicle right now
        uint8_t state;    // sf::FlightState
        bool armed;
        float altitude_m; // -NED z
        float speed_h_mps = 0.0f; // estimated horizontal speed
        float range_m = 0.0f;     // the downward range; 0: none
    };
    struct Effects {
        virtual bool inject(const char* line) = 0; // false when the API ring is full
        virtual void velocity(float vx, float vy, float vz, float vyaw) = 0;
        virtual void send(const uint8_t* frame, size_t n) = 0;
        virtual void bench_motor(uint8_t motor_id, float duty, uint32_t duration_ms) = 0; // id 0..3 or 0xFF
        virtual void bench_stop() = 0;
        // after the deadband; climb: the symmetric throttle axis of ALT_HOLD in [-1, 1], 0 = hold
        virtual void sticks(float throttle, float climb, float roll, float pitch, float yaw) = 0;
        virtual void pilot_mode(Mode m) = 0; // the mode switch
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
    void handle_stick(float vertical, bool guide, float roll, float pitch, float yaw, uint32_t now_us, const View& v, Effects& fx);
    float climb_axis(float climb_mps) const;
    void leave_stick(uint32_t now_us, Effects& fx, bool then_stop, bool keep_throttle = true);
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
    bool stop_delayed_ = false; // ... but not before stop_after_us_ (the mode switch out of stick mode goes first)
    uint32_t stop_after_us_ = 0;
    bool stick_used_ = false;   // a STICK frame was accepted once: neutral sticks flow from now on
    bool stick_active_ = false;
    bool stick_inhibit_ = false;
    bool stick_low_ = false;       // the estimate is below stick_floor_m, since stick_low_us_
    uint32_t stick_low_us_ = 0;
    bool stick_lower_ = false;     // a range has said that the vehicle is lower than stick_ceiling_m, last at stick_lower_us_
    uint32_t stick_lower_us_ = 0;
    uint32_t stick_first_us_ = 0; // when priming began
    uint32_t last_stick_us_ = 0;
    float stick_thr_ = 0.0f;      // the last accepted throttle
    bool thr_held_ = false;       // leaving stick mode: stick_thr_ stays published until thr_until_us_
    uint32_t thr_until_us_ = 0;
    bool bench_active_ = false;
    uint32_t bench_start_us_ = 0;
    uint32_t bench_ms_ = 0;
};

}  // namespace sfa
