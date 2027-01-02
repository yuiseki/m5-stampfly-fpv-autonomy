#include "link_core.hpp"

#include <cmath>
#include <cstring>

namespace sfa {
namespace {

float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

uint32_t elapsed_ms(uint32_t now_us, uint32_t then_us) { return (now_us - then_us) / 1000u; } // wrap-safe

float deadband(float x, float db)
{ // sf_command applyDeadband: zero inside, the rest stretched so that full deflection still reaches 1
    if (std::fabs(x) < db) return 0.0f;
    return (x > 0.0f ? 1.0f : -1.0f) * (std::fabs(x) - db) / (1.0f - db);
}

}  // namespace

bool LinkCore::accept_sender(const uint8_t mac[6], uint32_t now_us, const View& v)
{
    if (!has_peer_) {
        std::memcpy(peer_, mac, 6);
        has_peer_ = true;
        return true;
    }
    if (std::memcmp(peer_, mac, 6) == 0) return true;
    // another bridge: only on the ground, and only after the bound one has gone quiet
    const bool on_ground = !v.armed && v.state != kStateTakeoff && v.state != kStateFlying;
    if (on_ground && elapsed_ms(now_us, last_rx_us_) > cfg_.rebind_silence_ms) {
        std::memcpy(peer_, mac, 6);
        return true;
    }
    return false;
}

void LinkCore::on_frame(const uint8_t src_mac[6], const uint8_t* p, size_t n, uint32_t now_us, const View& v,
                        Effects& fx)
{
    const int type = sfa_check(p, n);
    if (type < 0 || !accept_sender(src_mac, now_us, v)) return;

    heard_ = true;
    last_rx_us_ = now_us;
    hover_done_ = false; // a live host re-arms both failsafe stages
    land_done_ = false;

    switch (type) {
    case SFA_T_VEL: {
        SfaVel f;
        std::memcpy(&f, p, sizeof f);
        last_cmd_seq_ = f.seq;
        last_cmd_us_ = now_us;
        if (stick_active_) leave_stick(now_us, fx, false); // the VEL stream holds from here on
        handle_vel(f, now_us, v, fx);
        break;
    }
    case SFA_T_STICK: {
        SfaStick f;
        std::memcpy(&f, p, sizeof f);
        last_cmd_seq_ = f.seq;
        last_cmd_us_ = now_us;
        handle_stick(f.throttle, false, f.roll, f.pitch, f.yaw, now_us, v, fx);
        break;
    }
    case SFA_T_GUIDE: {
        SfaGuide f;
        std::memcpy(&f, p, sizeof f);
        last_cmd_seq_ = f.seq;
        last_cmd_us_ = now_us;
        handle_stick(f.climb, true, f.roll, f.pitch, f.yaw, now_us, v, fx);
        break;
    }
    case SFA_T_ACTION: {
        SfaAction f;
        std::memcpy(&f, p, sizeof f);
        last_cmd_seq_ = f.seq;
        last_cmd_us_ = now_us;
        if (stick_active_) leave_stick(now_us, fx, f.action == SFA_ACT_HOVER, f.action != SFA_ACT_EMERGENCY);
        if (f.action == SFA_ACT_HOVER) stick_inhibit_ = stick_low_ = false;
        send_ack(SFA_T_ACTION, f.seq, handle_action(f.action, v, fx), fx);
        break;
    }
    case SFA_T_TEXT: {
        SfaTextHead t;
        std::memset(&t, 0, sizeof t);
        std::memcpy(&t, p, n - 2);
        last_cmd_seq_ = t.seq;
        last_cmd_us_ = now_us;
        send_ack(SFA_T_TEXT, t.seq, handle_text(t, fx), fx);
        break;
    }
    case SFA_T_BENCH: {
        SfaBench f;
        std::memcpy(&f, p, sizeof f);
        last_cmd_seq_ = f.seq;
        last_cmd_us_ = now_us;
        send_ack(SFA_T_BENCH, f.seq, handle_bench(f, now_us, v, fx), fx);
        break;
    }
    case SFA_T_PING: {
        SfaPing f;
        std::memcpy(&f, p, sizeof f);
        send_pong(f, now_us, fx);
        break;
    }
    default: break; // vehicle->host types arriving here are ignored
    }
}

void LinkCore::handle_vel(const SfaVel& f, uint32_t now_us, const View& v, Effects& fx)
{
    if (v.state != kStateFlying) return; // telemetry shows the state; no ack per VEL (50 Hz)
    if (!std::isfinite(f.vx) || !std::isfinite(f.vy) || !std::isfinite(f.vz) || !std::isfinite(f.yaw_rate)) return;
    const float vx = clampf(f.vx, -cfg_.vmax_h, cfg_.vmax_h);
    const float vy = clampf(f.vy, -cfg_.vmax_h, cfg_.vmax_h);
    float vz = clampf(f.vz, -cfg_.vmax_down, cfg_.vmax_up);
    const float yr = clampf(f.yaw_rate, -cfg_.yaw_rate_max, cfg_.yaw_rate_max);
    if (vz > 0.0f && v.altitude_m >= cfg_.alt_ceiling_m) vz = 0.0f;
    fx.velocity(vx, vy, vz, yr);
    vel_active_ = true;
    last_vel_us_ = now_us;
}

float LinkCore::climb_axis(float climb_mps) const
{
    const float part = clampf(std::fabs(climb_mps) / cfg_.climb_rate_max, 0.001f, 1.0f); // just outside the deadzone at least
    const float axis = cfg_.climb_deadzone + (1.0f - cfg_.climb_deadzone) * part;
    return climb_mps < 0.0f ? -axis : axis;
}

void LinkCore::handle_stick(float vertical, bool guide, float roll, float pitch, float yaw, uint32_t now_us, const View& v,
                            Effects& fx)
{
    if (v.state != kStateFlying || stick_inhibit_) return;
    if (!std::isfinite(vertical) || !std::isfinite(roll) || !std::isfinite(pitch) || !std::isfinite(yaw)) return;
    if (!stick_used_) {
        stick_used_ = true;
        stick_first_us_ = now_us;
    }
    if (elapsed_ms(now_us, stick_first_us_) < cfg_.stick_prime_ms) return; // tick() is showing "position hold"
    const bool ranged = std::isfinite(v.range_m) && v.range_m > 0.1f;       // less is a stray reading
    const bool low = v.altitude_m < cfg_.stick_floor_m && !(ranged && v.range_m > cfg_.stick_floor_m);
    if (ranged) {
        stick_lower_ = v.range_m < cfg_.stick_ceiling_m - cfg_.stick_doubt_m;
        stick_lower_us_ = now_us;
    }
    const bool lower = stick_lower_ && elapsed_ms(now_us, stick_lower_us_) < cfg_.stick_heard_ms;
    const bool high = v.altitude_m > cfg_.stick_ceiling_m && !(lower && v.altitude_m <= cfg_.stick_far_m);
    if (low && !stick_low_) stick_low_us_ = now_us;
    stick_low_ = low;
    if ((low && elapsed_ms(now_us, stick_low_us_) >= cfg_.stick_low_ms) || high ||
        !std::isfinite(v.altitude_m) ||
        !(v.speed_h_mps <= cfg_.stick_max_speed)) { // also true for NaN
        stick_inhibit_ = true;
        if (stick_active_) leave_stick(now_us, fx, true);
        return;
    }
    stick_thr_ = guide ? cfg_.guide_throttle : clampf(vertical, 0.0f, 1.0f);
    thr_held_ = false;
    fx.sticks(stick_thr_, guide ? climb_axis(vertical) : 0.0f, deadband(clampf(roll, -1.0f, 1.0f), cfg_.stick_deadband),
              deadband(clampf(pitch, -1.0f, 1.0f), cfg_.stick_deadband), deadband(clampf(yaw, -1.0f, 1.0f), cfg_.stick_deadband));
    fx.pilot_mode(guide ? Mode::AltHold : Mode::Stabilize);
    stick_active_ = true;
    last_stick_us_ = now_us;
    vel_active_ = false;
    stop_pending_ = false;
}

void LinkCore::leave_stick(uint32_t now_us, Effects& fx, bool then_stop, bool keep_throttle)
{
    stick_active_ = false;
    thr_held_ = keep_throttle; // see link_core.hpp: a zero throttle would still act until the switch is applied
    thr_until_us_ = now_us + cfg_.stick_stop_delay_ms * 1000u;
    fx.sticks(thr_held_ ? stick_thr_ : 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
    fx.pilot_mode(Mode::PosHold);
    if (then_stop) { // hold position and heading here, once the stock StateTask has applied the switch
        stop_pending_ = true;
        stop_delayed_ = true;
        stop_after_us_ = now_us + cfg_.stick_stop_delay_ms * 1000u;
    }
}

uint8_t LinkCore::handle_action(uint8_t action, const View& v, Effects& fx)
{
    const char* line = nullptr;
    switch (action) {
    case SFA_ACT_TAKEOFF: line = "takeoff"; break;
    case SFA_ACT_LAND: line = "land"; break;
    case SFA_ACT_EMERGENCY:
        line = "emergency";
        if (bench_active_) {
            fx.bench_stop();
            bench_active_ = false;
        }
        break;
    case SFA_ACT_HOVER:
        if (v.state != kStateFlying) return SFA_ACK_REJECTED_STATE;
        fx.velocity(0, 0, 0, 0); // brake now
        vel_active_ = false;
        stop_pending_ = true;    // then hold position and heading (retried by tick() if the ring is full)
        if (!stop_delayed_) try_stop(fx);
        return SFA_ACK_OK;
    default: return SFA_ACK_BAD_ARG;
    }
    // "command" (Tello SDK mode) is idempotent; sending it first means no separate setup step is needed
    if (!fx.inject("command")) return SFA_ACK_BUSY;
    if (!fx.inject(line)) return SFA_ACK_BUSY;
    if (action != SFA_ACT_TAKEOFF) vel_active_ = false;
    return SFA_ACK_OK;
}

uint8_t LinkCore::handle_bench(const SfaBench& f, uint32_t now_us, const View& v, Effects& fx)
{
    if (f.motor == 0) { // stop is always accepted
        fx.bench_stop();
        bench_active_ = false;
        return SFA_ACK_OK;
    }
    if (v.armed || v.state == kStateTakeoff || v.state == kStateFlying) return SFA_ACK_REJECTED_STATE;
    if (f.duty_pct > 100 || (f.motor > 4 && f.motor != SFA_BENCH_ALL)) return SFA_ACK_BAD_ARG;
    uint32_t ms = f.duration_ms;
    if (ms < SFA_BENCH_MIN_MS) ms = SFA_BENCH_MIN_MS;
    if (ms > SFA_BENCH_MAX_MS) ms = SFA_BENCH_MAX_MS;
    const uint8_t id = f.motor == SFA_BENCH_ALL ? 0xFF : static_cast<uint8_t>(f.motor - 1); // M1..M4 -> 0..3
    fx.bench_motor(id, f.duty_pct / 100.0f, ms);
    bench_active_ = true;
    bench_start_us_ = now_us;
    bench_ms_ = ms;
    return SFA_ACK_OK;
}

uint8_t LinkCore::handle_text(const SfaTextHead& t, Effects& fx)
{
    char line[SFA_TEXT_MAX + 1];
    if (t.len == 0) return SFA_ACK_BAD_ARG;
    for (uint8_t i = 0; i < t.len; i++) {
        const unsigned char c = static_cast<unsigned char>(t.text[i]);
        if (c < 0x20 || c > 0x7e) return SFA_ACK_BAD_ARG; // one printable line only
        line[i] = static_cast<char>(c);
    }
    line[t.len] = '\0';
    return fx.inject(line) ? SFA_ACK_OK : SFA_ACK_BUSY;
}

void LinkCore::send_ack(uint8_t ref_type, uint16_t ref_seq, uint8_t result, Effects& fx)
{
    SfaAck a{};
    sfa_header(&a.h, SFA_T_ACK);
    a.seq = next_tx_seq();
    a.ref_type = ref_type;
    a.ref_seq = ref_seq;
    a.result = result;
    sfa_seal(&a, sizeof a);
    fx.send(reinterpret_cast<const uint8_t*>(&a), sizeof a);
}

void LinkCore::send_pong(const SfaPing& f, uint32_t now_us, Effects& fx)
{
    SfaPong r{};
    sfa_header(&r.h, SFA_T_PONG);
    r.seq = f.seq;
    r.host_us = f.host_us;
    r.dev_rx_us = now_us;
    r.dev_tx_us = now_us; // app.cpp overwrites with the time right before esp_now_send and reseals
    sfa_seal(&r, sizeof r);
    fx.send(reinterpret_cast<const uint8_t*>(&r), sizeof r);
}

void LinkCore::try_stop(Effects& fx)
{
    if (fx.inject("command") && fx.inject("stop")) {
        stop_pending_ = false;
        stop_delayed_ = false;
    }
}

void LinkCore::tick(uint32_t now_us, const View& v, Effects& fx)
{
    bool stream_ended = false;
    if (vel_active_ && elapsed_ms(now_us, last_vel_us_) >= cfg_.hover_ms) {
        vel_active_ = false;
        stream_ended = true;
    }
    if (stick_active_ && v.state != kStateFlying) leave_stick(now_us, fx, false, false);
    if (stick_active_ && elapsed_ms(now_us, last_stick_us_) >= cfg_.stick_timeout_ms) leave_stick(now_us, fx, true);
    if (stick_used_ && !stick_active_) { // keep command_setpoint fresh (see link_core.hpp)
        if (thr_held_ && (v.state != kStateFlying || static_cast<int32_t>(now_us - thr_until_us_) >= 0)) thr_held_ = false;
        fx.sticks(thr_held_ ? stick_thr_ : 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
        fx.pilot_mode(Mode::PosHold);
    }
    if (!heard_) return;
    const uint32_t silent = elapsed_ms(now_us, last_rx_us_);
    if (bench_active_) {
        if (silent >= cfg_.hover_ms) {
            fx.bench_stop();
            bench_active_ = false;
        } else if (elapsed_ms(now_us, bench_start_us_) >= bench_ms_) {
            bench_active_ = false; // the stock ControlTask has already ended it at the expiry
        }
    }
    if (v.state != kStateFlying) { // TAKEOFF finishes into FLYING; the stages then fire at once if due
        stop_pending_ = false;
        stop_delayed_ = false;
        return;
    }
    if (silent >= cfg_.hover_ms && !hover_done_) {
        fx.velocity(0, 0, 0, 0);
        hover_done_ = true;
        vel_active_ = false;
        stop_pending_ = true;
    } else if (stream_ended) {
        stop_pending_ = true; // link alive, stream over: hold here with the heading
    }
    if (silent >= cfg_.land_ms) stop_pending_ = false; // landing is due: holding here is moot
    if (stop_delayed_ && static_cast<int32_t>(now_us - stop_after_us_) >= 0) stop_delayed_ = false;
    if (stop_pending_ && !stop_delayed_) try_stop(fx);
    if (silent >= cfg_.land_ms) {
        const bool due = !land_done_ || elapsed_ms(now_us, land_sent_us_) >= cfg_.land_repeat_ms;
        if (due && fx.inject("land")) { // ring full: retried on the next tick
            land_done_ = true;
            land_sent_us_ = now_us;
        }
    }
}

uint16_t LinkCore::cmd_age_ms(uint32_t now_us) const
{
    const uint32_t ms = elapsed_ms(now_us, last_cmd_us_);
    return ms > 65535u ? 65535u : static_cast<uint16_t>(ms);
}

uint8_t LinkCore::flags() const
{
    uint8_t f = 0;
    if (hover_done_) f |= SFA_TF_LINK_HOVER;
    if (land_done_) f |= SFA_TF_LINK_LAND;
    if (vel_active_) f |= SFA_TF_VEL_ACTIVE;
    if (bench_active_) f |= SFA_TF_BENCH;
    if (stick_active_) f |= SFA_TF_STICK_ACTIVE;
    if (stick_inhibit_) f |= SFA_TF_STICK_INHIBIT;
    return f;
}

}  // namespace sfa
