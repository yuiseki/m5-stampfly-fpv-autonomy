// Host unit tests for LinkCore (no ESP-IDF):  make -C firmware/app/test
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../link_core.hpp"

using sfa::LinkCore;

namespace {

struct Fake : LinkCore::Effects {
    std::vector<std::string> lines;
    struct V { float vx, vy, vz, vyaw; };
    std::vector<V> vels;
    std::vector<std::vector<uint8_t>> sent;
    bool ring_full = false;
    bool inject(const char* line) override
    {
        if (ring_full) return false;
        lines.emplace_back(line);
        return true;
    }
    void velocity(float vx, float vy, float vz, float vyaw) override { vels.push_back({vx, vy, vz, vyaw}); }
    void send(const uint8_t* p, size_t n) override { sent.emplace_back(p, p + n); }
    struct B { uint8_t motor_id; float duty; uint32_t duration_ms; };
    std::vector<B> benches;
    int bench_stops = 0;
    void bench_motor(uint8_t motor_id, float duty, uint32_t duration_ms) override
    {
        benches.push_back({motor_id, duty, duration_ms});
    }
    void bench_stop() override { bench_stops++; }
    struct S { float thr, climb, roll, pitch, yaw; };
    std::vector<S> sticks_out;
    std::vector<LinkCore::Mode> modes;
    void sticks(float thr, float climb, float roll, float pitch, float yaw) override { sticks_out.push_back({thr, climb, roll, pitch, yaw}); }
    void pilot_mode(LinkCore::Mode m) override { modes.push_back(m); }
};

const uint8_t kBridge[6] = {1, 2, 3, 4, 5, 6};
const uint8_t kOther[6] = {9, 9, 9, 9, 9, 9};

LinkCore::View flying(float alt = 0.5f) { return {5 /*FLYING*/, false, alt}; }
LinkCore::View ground() { return {1 /*IDLE_GROUND*/, false, 0.0f}; }

std::vector<uint8_t> vel(uint16_t seq, float vx, float vy, float vz, float yr)
{
    SfaVel v{};
    sfa_header(&v.h, SFA_T_VEL);
    v.seq = seq; v.vx = vx; v.vy = vy; v.vz = vz; v.yaw_rate = yr;
    sfa_seal(&v, sizeof v);
    auto* p = reinterpret_cast<uint8_t*>(&v);
    return {p, p + sizeof v};
}

std::vector<uint8_t> action(uint16_t seq, uint8_t a)
{
    SfaAction f{};
    sfa_header(&f.h, SFA_T_ACTION);
    f.seq = seq; f.action = a;
    sfa_seal(&f, sizeof f);
    auto* p = reinterpret_cast<uint8_t*>(&f);
    return {p, p + sizeof f};
}

std::vector<uint8_t> text(uint16_t seq, const char* s)
{
    uint8_t buf[SFA_MAX_FRAME];
    auto* t = reinterpret_cast<SfaTextHead*>(buf);
    sfa_header(&t->h, SFA_T_TEXT);
    t->seq = seq;
    t->len = static_cast<uint8_t>(std::strlen(s));
    std::memcpy(t->text, s, t->len);
    size_t n = sizeof(SfaHeader) + 3 + t->len + 2;
    sfa_seal(buf, n);
    return {buf, buf + n};
}

std::vector<uint8_t> ping(uint16_t seq, uint32_t host_us)
{
    SfaPing f{};
    sfa_header(&f.h, SFA_T_PING);
    f.seq = seq; f.host_us = host_us;
    sfa_seal(&f, sizeof f);
    auto* p = reinterpret_cast<uint8_t*>(&f);
    return {p, p + sizeof f};
}

std::vector<uint8_t> bench(uint16_t seq, uint8_t motor, uint8_t duty, uint16_t ms)
{
    SfaBench f{};
    sfa_header(&f.h, SFA_T_BENCH);
    f.seq = seq; f.motor = motor; f.duty_pct = duty; f.duration_ms = ms;
    sfa_seal(&f, sizeof f);
    auto* p = reinterpret_cast<uint8_t*>(&f);
    return {p, p + sizeof f};
}

std::vector<uint8_t> stick(uint16_t seq, float thr, float roll, float pitch, float yaw)
{
    SfaStick f{};
    sfa_header(&f.h, SFA_T_STICK);
    f.seq = seq; f.throttle = thr; f.roll = roll; f.pitch = pitch; f.yaw = yaw;
    sfa_seal(&f, sizeof f);
    auto* p = reinterpret_cast<uint8_t*>(&f);
    return {p, p + sizeof f};
}

LinkCore::View armed_ground() { return {2 /*ARMED*/, true, 0.0f}; }
LinkCore::View taking_off() { return {4 /*TAKEOFF*/, true, 0.1f}; }

LinkCore::Config cfg()
{
    LinkCore::Config c;
    c.hover_ms = 300; c.land_ms = 2000;
    c.vmax_h = 0.4f; c.vmax_up = 0.5f; c.vmax_down = 0.5f; c.yaw_rate_max = 1.0f; c.alt_ceiling_m = 1.2f;
    return c;
}

void feed(LinkCore& core, Fake& fx, const std::vector<uint8_t>& f, uint32_t t_us, LinkCore::View v,
          const uint8_t* mac = kBridge)
{
    core.on_frame(mac, f.data(), f.size(), t_us, v, fx);
}

const SfaAck* last_ack(const Fake& fx)
{
    for (auto it = fx.sent.rbegin(); it != fx.sent.rend(); ++it)
        if (it->size() == sizeof(SfaAck) && (*it)[3] == SFA_T_ACK) return reinterpret_cast<const SfaAck*>(it->data());
    return nullptr;
}

// ---------------------------------------------------------------- tests

void test_velocity_is_passed_through_in_si_units_when_flying()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, vel(1, 0.2f, -0.1f, 0.05f, 0.3f), 1000, flying());
    assert(fx.vels.size() == 1);
    assert(fx.vels[0].vx == 0.2f && fx.vels[0].vy == -0.1f && fx.vels[0].vz == 0.05f && fx.vels[0].vyaw == 0.3f);
    assert(core.last_cmd_seq() == 1);
}

void test_velocity_is_clamped_to_the_stock_rc_limits()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, vel(1, 5.0f, -5.0f, 9.0f, -7.0f), 1000, flying());
    assert(fx.vels[0].vx == 0.4f && fx.vels[0].vy == -0.4f && fx.vels[0].vz == 0.5f && fx.vels[0].vyaw == -1.0f);
    feed(core, fx, vel(2, 0, 0, -9.0f, 0), 2000, flying());
    assert(fx.vels[1].vz == -0.5f);
}

void test_velocity_rejects_nan()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, vel(1, NAN, 0, 0, 0), 1000, flying());
    assert(fx.vels.empty());
}

void test_climb_is_dropped_at_the_altitude_ceiling()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, vel(1, 0.1f, 0, 0.3f, 0), 1000, flying(1.25f));
    assert(fx.vels[0].vz == 0.0f && fx.vels[0].vx == 0.1f);
    feed(core, fx, vel(2, 0, 0, -0.3f, 0), 2000, flying(1.25f));
    assert(fx.vels[1].vz == -0.3f);  // descending is still allowed
}

void test_velocity_is_ignored_unless_flying()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, vel(1, 0.2f, 0, 0, 0), 1000, ground());
    assert(fx.vels.empty());
}

void test_takeoff_enters_sdk_mode_then_takes_off_and_acks()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, action(7, SFA_ACT_TAKEOFF), 1000, ground());
    assert((fx.lines == std::vector<std::string>{"command", "takeoff"}));
    const SfaAck* a = last_ack(fx);
    assert(a && a->ref_type == SFA_T_ACTION && a->ref_seq == 7 && a->result == SFA_ACK_OK);
}

void test_land_emergency_hover_actions()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, action(1, SFA_ACT_LAND), 1000, flying());
    feed(core, fx, action(2, SFA_ACT_EMERGENCY), 2000, flying());
    assert((fx.lines == std::vector<std::string>{"command", "land", "command", "emergency"}));
    feed(core, fx, action(3, SFA_ACT_HOVER), 3000, flying());
    assert(fx.vels.size() == 1 && fx.vels[0].vx == 0 && fx.vels[0].vz == 0 && fx.vels[0].vyaw == 0);
    // then the stock `stop`: a position+heading target at the current pose (velocity mode holds no heading)
    assert((fx.lines == std::vector<std::string>{"command", "land", "command", "emergency", "command", "stop"}));
}

void test_unknown_action_is_bad_arg_and_full_ring_is_busy()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, action(1, 99), 1000, flying());
    assert(last_ack(fx)->result == SFA_ACK_BAD_ARG);
    fx.ring_full = true;
    feed(core, fx, action(2, SFA_ACT_LAND), 2000, flying());
    assert(last_ack(fx)->result == SFA_ACK_BUSY);
}

void test_text_is_injected_verbatim()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, text(4, "go 50 0 0 30"), 1000, flying());
    assert(fx.lines.back() == "go 50 0 0 30");
    assert(last_ack(fx)->ref_type == SFA_T_TEXT && last_ack(fx)->result == SFA_ACK_OK);
}

void test_text_with_control_characters_is_rejected()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, text(4, "land\nemergency"), 1000, flying());
    assert(fx.lines.empty() && last_ack(fx)->result == SFA_ACK_BAD_ARG);
}

void test_ping_answers_pong_with_device_time()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, ping(5, 424242), 777000, ground());
    assert(fx.sent.size() == 1 && fx.sent[0].size() == sizeof(SfaPong));
    assert(sfa_check(fx.sent[0].data(), fx.sent[0].size()) == SFA_T_PONG);
    const auto* p = reinterpret_cast<const SfaPong*>(fx.sent[0].data());
    assert(p->seq == 5 && p->host_us == 424242 && p->dev_rx_us == 777000);
}

void test_corrupt_frames_are_ignored()
{
    LinkCore core(cfg()); Fake fx;
    auto f = vel(1, 0.2f, 0, 0, 0);
    f[8] ^= 0x40;
    feed(core, fx, f, 1000, flying());
    assert(fx.vels.empty() && fx.sent.empty());
}

void test_first_sender_is_bound_and_others_ignored()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, vel(1, 0.1f, 0, 0, 0), 1000, flying());
    feed(core, fx, vel(2, 0.3f, 0, 0, 0), 2000, flying(), kOther);
    assert(fx.vels.size() == 1);
    assert(std::memcmp(core.peer(), kBridge, 6) == 0 && core.has_peer());
}

void test_rebind_only_when_disarmed_and_old_peer_silent()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, ping(1, 0), 1000000, ground());
    feed(core, fx, ping(2, 0), 3000000, ground(), kOther);           // old peer silent 2 s: still bound
    assert(std::memcmp(core.peer(), kBridge, 6) == 0);
    feed(core, fx, ping(3, 0), 7000000, ground(), kOther);           // silent > 5 s while on the ground
    assert(std::memcmp(core.peer(), kOther, 6) == 0);
    LinkCore core2(cfg()); Fake fx2;
    feed(core2, fx2, ping(1, 0), 1000000, flying());
    feed(core2, fx2, ping(2, 0), 9000000, flying(), kOther);          // never rebind in the air
    assert(std::memcmp(core2.peer(), kBridge, 6) == 0);
}

void test_failsafe_hovers_after_300ms_then_lands_after_2s()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, vel(1, 0.3f, 0, 0, 0), 1000000, flying());
    core.tick(1299000, flying(), fx);
    assert(fx.vels.size() == 1 && !(core.flags() & SFA_TF_LINK_HOVER));
    core.tick(1300000, flying(), fx);
    assert(fx.vels.size() == 2 && fx.vels[1].vx == 0.0f && (core.flags() & SFA_TF_LINK_HOVER));
    assert((fx.lines == std::vector<std::string>{"command", "stop"})); // and hold the heading too
    core.tick(1500000, flying(), fx);
    assert(fx.vels.size() == 2 && fx.lines.size() == 2);             // hover issued once
    core.tick(2999000, flying(), fx);
    assert(fx.lines.size() == 2);
    core.tick(3000000, flying(), fx);
    assert((fx.lines == std::vector<std::string>{"command", "stop", "land"}) && (core.flags() & SFA_TF_LINK_LAND));
    core.tick(3500000, flying(), fx);
    assert(fx.lines.size() == 3);                                    // not repeated within a second
    // no motor stop in any failsafe stage
    for (auto& l : fx.lines) assert(l != "emergency");
}

void test_land_is_repeated_every_second_while_still_flying()
{
    // sf_api_inject_line() drops silently when its ring is full, so "issued" is never certain
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, vel(1, 0, 0, 0, 0), 1000000, flying());
    auto lands = [&] { return std::count(fx.lines.begin(), fx.lines.end(), std::string("land")); };
    core.tick(3000000, flying(), fx);
    core.tick(3999000, flying(), fx);
    assert(lands() == 1);
    core.tick(4000000, flying(), fx);
    assert(lands() == 2);
    core.tick(5500000, {6 /*LANDING*/, true, 0.2f}, fx);              // landing: stop repeating
    assert(lands() == 2);
}

void test_any_host_frame_keeps_the_link_alive()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, vel(1, 0.3f, 0, 0, 0), 1000000, flying());
    feed(core, fx, ping(2, 0), 1250000, flying());
    core.tick(1500000, flying(), fx);
    assert(!(core.flags() & SFA_TF_LINK_HOVER));
}

void test_failsafe_is_rearmed_by_a_new_frame()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, vel(1, 0.3f, 0, 0, 0), 1000000, flying());
    core.tick(1400000, flying(), fx);
    assert(core.flags() & SFA_TF_LINK_HOVER);
    feed(core, fx, vel(2, 0.1f, 0, 0, 0), 1500000, flying());
    assert(!(core.flags() & SFA_TF_LINK_HOVER));
    core.tick(1900000, flying(), fx);
    assert(core.flags() & SFA_TF_LINK_HOVER);                         // second loss: hover again
}

void test_failsafe_does_nothing_on_the_ground_or_without_a_peer()
{
    LinkCore core(cfg()); Fake fx;
    core.tick(10000000, flying(), fx);                                // never heard from a host
    assert(fx.vels.empty() && fx.lines.empty());
    feed(core, fx, ping(1, 0), 1000000, ground());
    core.tick(9000000, ground(), fx);
    assert(fx.vels.empty() && fx.lines.empty());
}

void test_land_is_retried_when_the_ring_is_full()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, vel(1, 0, 0, 0, 0), 1000000, flying());
    fx.ring_full = true;
    core.tick(3100000, flying(), fx);
    assert(fx.lines.empty() && !(core.flags() & SFA_TF_LINK_LAND));
    fx.ring_full = false;
    core.tick(3120000, flying(), fx);
    assert((fx.lines == std::vector<std::string>{"land"})); // landing already due: no stop first
}

void test_land_waits_while_taking_off()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, action(1, SFA_ACT_TAKEOFF), 1000000, ground());
    fx.lines.clear();
    core.tick(4000000, {4 /*TAKEOFF*/, true, 0.3f}, fx);
    assert(fx.lines.empty());
    core.tick(4100000, flying(), fx);
    assert((fx.lines == std::vector<std::string>{"land"}));
}

void test_cmd_age_saturates()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, vel(1, 0, 0, 0, 0), 1000000, ground());
    assert(core.cmd_age_ms(1021000) == 21);
    assert(core.cmd_age_ms(1000000 + 100000000u) == 65535);
}

void test_vel_active_flag_follows_the_stream()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, vel(1, 0.2f, 0, 0, 0), 1000000, flying());
    assert(core.flags() & SFA_TF_VEL_ACTIVE);
    core.tick(1400000, flying(), fx);
    assert(!(core.flags() & SFA_TF_VEL_ACTIVE));
}

}  // namespace


void test_bench_starts_on_the_ground_and_acks()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, bench(3, SFA_BENCH_ALL, 30, 20000), 1000, ground());
    assert(fx.benches.size() == 1);
    assert(fx.benches[0].motor_id == 0xFF && fx.benches[0].duty == 0.30f && fx.benches[0].duration_ms == 20000);
    assert(last_ack(fx)->ref_type == SFA_T_BENCH && last_ack(fx)->ref_seq == 3 && last_ack(fx)->result == SFA_ACK_OK);
    assert(core.flags() & SFA_TF_BENCH);
    feed(core, fx, bench(4, 2, 60, 1000), 2000, ground());
    assert(fx.benches[1].motor_id == 1); // M2 -> index 1, like the stock CLI
}

void test_bench_is_refused_when_armed_flying_or_taking_off()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, bench(1, SFA_BENCH_ALL, 30, 1000), 1000, armed_ground());
    assert(last_ack(fx)->result == SFA_ACK_REJECTED_STATE);
    feed(core, fx, bench(2, SFA_BENCH_ALL, 30, 1000), 2000, flying());
    assert(last_ack(fx)->result == SFA_ACK_REJECTED_STATE);
    feed(core, fx, bench(3, SFA_BENCH_ALL, 30, 1000), 3000, taking_off());
    assert(last_ack(fx)->result == SFA_ACK_REJECTED_STATE);
    assert(fx.benches.empty() && !(core.flags() & SFA_TF_BENCH));
}

void test_bench_bad_arguments_and_duration_clamp()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, bench(1, SFA_BENCH_ALL, 101, 1000), 1000, ground());
    assert(last_ack(fx)->result == SFA_ACK_BAD_ARG);
    feed(core, fx, bench(2, 5, 30, 1000), 2000, ground());
    assert(last_ack(fx)->result == SFA_ACK_BAD_ARG);
    assert(fx.benches.empty());
    feed(core, fx, bench(3, 1, 30, 65000), 3000, ground());
    assert(fx.benches.back().duration_ms == SFA_BENCH_MAX_MS);
    feed(core, fx, bench(4, 1, 30, 10), 4000, ground());
    assert(fx.benches.back().duration_ms == SFA_BENCH_MIN_MS);
}

void test_bench_motor_zero_stops()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, bench(1, SFA_BENCH_ALL, 30, 5000), 1000, ground());
    feed(core, fx, bench(2, 0, 0, 0), 2000, ground());
    assert(fx.bench_stops == 1 && last_ack(fx)->result == SFA_ACK_OK);
    assert(!(core.flags() & SFA_TF_BENCH));
}

void test_bench_stops_when_the_link_goes_silent()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, bench(1, SFA_BENCH_ALL, 30, 20000), 0, ground());
    core.tick(299000, ground(), fx);
    assert(fx.bench_stops == 0);
    core.tick(300000, ground(), fx);
    assert(fx.bench_stops == 1 && !(core.flags() & SFA_TF_BENCH));
    core.tick(400000, ground(), fx);
    assert(fx.bench_stops == 1); // once
}

void test_bench_kept_alive_by_pings_and_ends_by_itself()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, bench(1, SFA_BENCH_ALL, 30, 1000), 0, ground());
    for (uint32_t t = 100000; t <= 1200000; t += 100000) {
        feed(core, fx, ping(static_cast<uint16_t>(t / 1000), 0), t, ground());
        core.tick(t + 1, ground(), fx);
    }
    assert(fx.bench_stops == 0);              // the vehicle's own expiry ends it; nothing to stop
    assert(!(core.flags() & SFA_TF_BENCH));   // flag cleared after the duration
}

void test_emergency_also_stops_a_bench_test()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, bench(1, SFA_BENCH_ALL, 30, 5000), 1000, ground());
    feed(core, fx, action(2, SFA_ACT_EMERGENCY), 2000, ground());
    assert(fx.bench_stops == 1 && !(core.flags() & SFA_TF_BENCH));
    assert(!fx.lines.empty() && fx.lines.back() == "emergency");
}

void test_end_of_a_vel_stream_holds_position_and_heading()
{
    // Found on hardware 2026-12-04: after a VEL stream the target stays in velocity mode, which holds no
    // heading (yaw drifted +6 -> +16 deg in 3 s). When the stream ends with the link still alive, hand over
    // to the stock `stop` (position + heading at the current pose).
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, vel(1, 0.1f, 0, 0, 0), 1000000, flying());
    feed(core, fx, ping(2, 0), 1200000, flying());       // heartbeat keeps the link alive
    core.tick(1299000, flying(), fx);
    assert(fx.lines.empty());
    core.tick(1300000, flying(), fx);
    assert((fx.lines == std::vector<std::string>{"command", "stop"}));
    assert(!(core.flags() & SFA_TF_VEL_ACTIVE) && !(core.flags() & SFA_TF_LINK_HOVER));
    feed(core, fx, ping(3, 0), 1400000, flying());
    core.tick(1500000, flying(), fx);
    assert(fx.lines.size() == 2);                         // once per stream
    feed(core, fx, vel(4, 0.1f, 0, 0, 0), 1600000, flying());
    feed(core, fx, ping(5, 0), 1800000, flying());
    core.tick(1900000, flying(), fx);
    assert(fx.lines.size() == 4);                         // a new stream ends with a new stop
}

void test_failsafe_hover_does_not_stop_twice_when_the_stream_ends_with_the_link()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, vel(1, 0.1f, 0, 0, 0), 1000000, flying());
    core.tick(1300000, flying(), fx);                     // stream end and link silence at the same tick
    assert((fx.lines == std::vector<std::string>{"command", "stop"}));
}

void test_no_stop_unless_flying()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, vel(1, 0.1f, 0, 0, 0), 1000000, flying());
    feed(core, fx, ping(2, 0), 1200000, flying());
    core.tick(1300000, LinkCore::View{6 /*LANDING*/, true, 0.3f}, fx);
    assert(fx.lines.empty());
}

void test_stop_is_retried_when_the_ring_was_full()
{
    LinkCore core(cfg()); Fake fx;
    fx.ring_full = true;
    feed(core, fx, action(1, SFA_ACT_HOVER), 1000000, flying());
    assert(fx.lines.empty() && fx.vels.size() == 1);   // braked at once
    fx.ring_full = false;
    core.tick(1020000, flying(), fx);
    assert((fx.lines == std::vector<std::string>{"command", "stop"}));
    core.tick(1040000, flying(), fx);
    assert(fx.lines.size() == 2);
}

// ---------------------------------------------------------------- sticks (Angle mode from the link)

bool near(float a, float b) { return std::fabs(a - b) < 1e-5f; }

// Feed STICK frames every 20 ms with a tick after each, from t_us for n frames. Returns the time after the last.
uint32_t stream_sticks(LinkCore& core, Fake& fx, uint32_t t_us, int n, float thr, float roll, float pitch, float yaw,
                       LinkCore::View v = flying())
{
    static uint16_t seq = 100;
    for (int i = 0; i < n; i++) {
        feed(core, fx, stick(seq++, thr, roll, pitch, yaw), t_us, v);
        core.tick(t_us + 1000, v, fx);
        t_us += 20000;
    }
    return t_us;
}

void test_stick_is_ignored_unless_flying()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, stick(1, 0.6f, 0, 0, 0), 1000000, ground());
    feed(core, fx, stick(2, 0.6f, 0, 0, 0), 1020000, taking_off());
    core.tick(1040000, ground(), fx);
    assert(fx.sticks_out.empty() && fx.modes.empty() && !(core.flags() & SFA_TF_STICK_ACTIVE));
}

void test_first_sticks_prime_the_mode_switch_before_taking_over()
{
    // The stock StateTask applies a mode switch on its EDGE only, and its memory starts at STABILIZE: the
    // "position hold" switch must be seen first, or the later "STABILIZE" is no edge. So the first frames only
    // publish neutral sticks with the switch at position hold; the host's sticks follow after stick_prime_ms.
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, stick(1, 0.6f, 0.5f, 0, 0), 1000000, flying());
    core.tick(1001000, flying(), fx);
    assert(!(core.flags() & SFA_TF_STICK_ACTIVE));
    assert(!fx.modes.empty() && fx.modes.back() == LinkCore::Mode::PosHold);
    assert(!fx.sticks_out.empty() && near(fx.sticks_out.back().thr, 0) && near(fx.sticks_out.back().roll, 0));
    feed(core, fx, stick(2, 0.6f, 0.5f, 0, 0), 1040000, flying());
    assert(!(core.flags() & SFA_TF_STICK_ACTIVE));              // 40 ms < stick_prime_ms (60)
    feed(core, fx, stick(3, 0.6f, 0.5f, 0, 0), 1060000, flying());
    assert(core.flags() & SFA_TF_STICK_ACTIVE);
    assert(fx.modes.back() == LinkCore::Mode::Stabilize);
    assert(near(fx.sticks_out.back().thr, 0.6f));
}

void test_sticks_get_the_stock_deadband_and_are_clamped()
{
    LinkCore core(cfg()); Fake fx;
    uint32_t t = stream_sticks(core, fx, 1000000, 5, 0.6f, 0, 0, 0);
    feed(core, fx, stick(1, 0.6f, 0.04f, -0.04f, 0.525f), t, flying());
    auto s = fx.sticks_out.back();
    assert(near(s.roll, 0) && near(s.pitch, 0) && near(s.yaw, 0.5f)); // (0.525 - 0.05) / 0.95
    feed(core, fx, stick(2, 1.7f, -3.0f, 2.0f, -1.0f), t + 20000, flying());
    s = fx.sticks_out.back();
    assert(near(s.thr, 1.0f) && near(s.roll, -1.0f) && near(s.pitch, 1.0f) && near(s.yaw, -1.0f));
    feed(core, fx, stick(3, -0.2f, 0, 0, 0), t + 40000, flying());
    assert(near(fx.sticks_out.back().thr, 0.0f));
}

void test_stick_rejects_nan_without_leaving_stick_mode()
{
    LinkCore core(cfg()); Fake fx;
    uint32_t t = stream_sticks(core, fx, 1000000, 5, 0.6f, 0, 0, 0);
    const size_t n = fx.sticks_out.size();
    feed(core, fx, stick(1, NAN, 0, 0, 0), t, flying());
    assert(fx.sticks_out.size() == n && (core.flags() & SFA_TF_STICK_ACTIVE));
}

void test_stick_stream_end_returns_to_position_hold()
{
    // 100 ms without a STICK frame (link still alive): neutral sticks, the switch back to position hold, and
    // the stock `stop` (hold position and heading here) once the mode switch has been applied.
    LinkCore core(cfg()); Fake fx;
    uint32_t t = stream_sticks(core, fx, 1000000, 6, 0.6f, 0.3f, 0, 0); // last frame at t - 20 ms
    feed(core, fx, ping(1, 0), t + 60000, flying());
    core.tick(t + 79000, flying(), fx);                                 // 99 ms after the last STICK
    assert(core.flags() & SFA_TF_STICK_ACTIVE);
    core.tick(t + 80000, flying(), fx);                                 // 100 ms
    assert(!(core.flags() & SFA_TF_STICK_ACTIVE));
    // roll, pitch and yaw go neutral at once; the throttle stays where it was until the stock StateTask has
    // applied the switch (a zero throttle would still act in STABILIZE: the vehicle sank at every handback in SILS)
    assert(fx.modes.back() == LinkCore::Mode::PosHold && near(fx.sticks_out.back().thr, 0.6f) && near(fx.sticks_out.back().roll, 0));
    assert(fx.lines.empty());                                           // not yet: the mode switch comes first
    feed(core, fx, ping(2, 0), t + 150000, flying());
    core.tick(t + 179000, flying(), fx);
    assert(near(fx.sticks_out.back().thr, 0.6f));
    core.tick(t + 180000, flying(), fx);                                // stick_stop_delay_ms (100) later
    assert(near(fx.sticks_out.back().thr, 0.0f));
    assert((fx.lines == std::vector<std::string>{"command", "stop"}));
    core.tick(t + 200000, flying(), fx);
    assert(fx.lines.size() == 2);
}

void test_neutral_sticks_keep_flowing_after_stick_mode_was_used()
{
    // The stock failsafe raises COMM_LOST when command_setpoint stops being refreshed, once it has seen one.
    // After the first use the app refreshes it with neutral sticks on every tick, link or no link.
    LinkCore core(cfg()); Fake fx;
    uint32_t t = stream_sticks(core, fx, 1000000, 6, 0.6f, 0, 0, 0);
    core.tick(t + 200000, flying(), fx);
    size_t n = fx.sticks_out.size();
    core.tick(t + 220000, flying(), fx);
    core.tick(t + 240000, ground(), fx);
    assert(fx.sticks_out.size() == n + 2 && near(fx.sticks_out.back().thr, 0));
}

void test_no_neutral_sticks_before_stick_mode_is_ever_used()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, vel(1, 0.1f, 0, 0, 0), 1000000, flying());
    core.tick(1020000, flying(), fx);
    assert(fx.sticks_out.empty() && fx.modes.empty());
}

void test_hover_action_leaves_stick_mode()
{
    LinkCore core(cfg()); Fake fx;
    uint32_t t = stream_sticks(core, fx, 1000000, 6, 0.6f, 0.3f, 0, 0);
    feed(core, fx, action(1, SFA_ACT_HOVER), t, flying());
    assert(!(core.flags() & SFA_TF_STICK_ACTIVE) && fx.modes.back() == LinkCore::Mode::PosHold);
    assert(last_ack(fx)->result == SFA_ACK_OK);
    assert(fx.lines.empty());                                // `stop` waits for the mode switch
    core.tick(t + 100000, flying(), fx);
    assert((fx.lines == std::vector<std::string>{"command", "stop"}));
}

void test_vel_frame_leaves_stick_mode()
{
    LinkCore core(cfg()); Fake fx;
    uint32_t t = stream_sticks(core, fx, 1000000, 6, 0.6f, 0.3f, 0, 0);
    feed(core, fx, vel(1, 0.1f, 0, 0, 0), t, flying());
    assert(!(core.flags() & SFA_TF_STICK_ACTIVE) && fx.modes.back() == LinkCore::Mode::PosHold);
    assert(fx.vels.size() == 1 && (core.flags() & SFA_TF_VEL_ACTIVE));
}

void test_land_and_emergency_leave_stick_mode_first()
{
    LinkCore core(cfg()); Fake fx;
    uint32_t t = stream_sticks(core, fx, 1000000, 6, 0.6f, 0, 0, 0);
    feed(core, fx, action(1, SFA_ACT_LAND), t, flying());
    assert(!(core.flags() & SFA_TF_STICK_ACTIVE) && fx.modes.back() == LinkCore::Mode::PosHold);
    assert(fx.lines.back() == "land");
    core.tick(t + 200000, LinkCore::View{6 /*LANDING*/, true, 0.3f}, fx);
    assert(fx.lines.back() == "land");                       // no `stop` on top of the landing
}

void test_stick_mode_ends_at_the_height_limits_and_stays_out_until_hover()
{
    LinkCore core(cfg()); Fake fx;
    uint32_t t = stream_sticks(core, fx, 1000000, 6, 0.6f, 0, 0, 0);
    feed(core, fx, stick(1, 0.9f, 0, 0, 0), t, flying(1.61f));          // above stick_ceiling_m (1.6)
    assert(!(core.flags() & SFA_TF_STICK_ACTIVE) && (core.flags() & SFA_TF_STICK_INHIBIT));
    assert(fx.modes.back() == LinkCore::Mode::PosHold && near(fx.sticks_out.back().thr, 0.6f));   // the last accepted throttle
    const size_t n = fx.sticks_out.size();
    feed(core, fx, stick(2, 0.6f, 0, 0, 0), t + 20000, flying(1.0f));   // back in range: still refused
    assert(!(core.flags() & SFA_TF_STICK_ACTIVE) && fx.sticks_out.size() == n);
    feed(core, fx, action(3, SFA_ACT_HOVER), t + 40000, flying(1.0f));
    assert(!(core.flags() & SFA_TF_STICK_INHIBIT));
    feed(core, fx, stick(4, 0.6f, 0, 0, 0), t + 60000, flying(1.0f));   // primed long ago: active at once
    assert(core.flags() & SFA_TF_STICK_ACTIVE);
}

// Streams sticks every 20 ms for ms at an estimated height. Returns the time after it.
uint32_t sticks_at(LinkCore& core, Fake& fx, uint32_t t, uint32_t ms, float height)
{
    for (uint32_t i = 0; i < ms / 20; i++, t += 20000) {
        feed(core, fx, stick(static_cast<uint16_t>(100 + i), 0.6f, 0, 0, 0), t, flying(height));
        core.tick(t + 1000, flying(height), fx);
    }
    return t;
}

void test_a_pass_over_a_table_does_not_end_stick_mode_but_staying_low_does()
{
    LinkCore core(cfg()); Fake fx;
    uint32_t t = stream_sticks(core, fx, 1000000, 6, 0.6f, 0, 0, 0);
    t = sticks_at(core, fx, t, 1200, 0.1f);                              // below stick_floor_m (0.2) for 1.2 s
    assert(core.flags() & SFA_TF_STICK_ACTIVE);
    t = sticks_at(core, fx, t, 100, 0.6f);                               // the floor again: the count starts anew
    t = sticks_at(core, fx, t, 1200, 0.1f);
    assert(core.flags() & SFA_TF_STICK_ACTIVE);
    sticks_at(core, fx, t, 400, 0.1f);                                   // 1.6 s without a break
    assert(!(core.flags() & SFA_TF_STICK_ACTIVE) && (core.flags() & SFA_TF_STICK_INHIBIT));
}

void test_stick_mode_ends_above_the_speed_limit_and_stays_out_until_hover()
{
    LinkCore core(cfg()); Fake fx;
    uint32_t t = stream_sticks(core, fx, 1000000, 6, 0.6f, 0, 0.3f, 0);
    feed(core, fx, stick(1, 0.6f, 0, 0.3f, 0), t, LinkCore::View{5, true, 0.8f, 1.9f});   // below stick_max_speed (2.0)
    assert(core.flags() & SFA_TF_STICK_ACTIVE);
    feed(core, fx, stick(2, 0.6f, 0, 0.3f, 0), t + 20000, LinkCore::View{5, true, 0.8f, 2.1f});
    assert(!(core.flags() & SFA_TF_STICK_ACTIVE) && (core.flags() & SFA_TF_STICK_INHIBIT));
    assert(fx.modes.back() == LinkCore::Mode::PosHold && near(fx.sticks_out.back().pitch, 0));
    feed(core, fx, stick(3, 0.6f, 0, 0.3f, 0), t + 40000, LinkCore::View{5, true, 0.8f, 0.5f});  // slow again: refused
    assert(!(core.flags() & SFA_TF_STICK_ACTIVE));
    feed(core, fx, action(4, SFA_ACT_HOVER), t + 60000, flying());
    assert(!(core.flags() & SFA_TF_STICK_INHIBIT));
}

void test_hover_action_keeps_the_throttle_until_the_mode_switch_is_through()
{
    LinkCore core(cfg()); Fake fx;
    uint32_t t = stream_sticks(core, fx, 1000000, 6, 0.55f, 0.3f, -0.2f, 0);
    feed(core, fx, action(1, SFA_ACT_HOVER), t, flying());
    const auto& s = fx.sticks_out.back();
    assert(near(s.thr, 0.55f) && near(s.roll, 0) && near(s.pitch, 0) && fx.modes.back() == LinkCore::Mode::PosHold);
    core.tick(t + 50000, flying(), fx);
    assert(near(fx.sticks_out.back().thr, 0.55f));
    core.tick(t + 100000, flying(), fx);
    assert(near(fx.sticks_out.back().thr, 0.0f));
    feed(core, fx, stick(2, 0.7f, 0, 0, 0), t + 120000, flying());      // sticks again: the new throttle
    assert((core.flags() & SFA_TF_STICK_ACTIVE) && near(fx.sticks_out.back().thr, 0.7f));
}

void test_emergency_and_leaving_flight_drop_the_throttle_at_once()
{
    LinkCore core(cfg()); Fake fx;
    uint32_t t = stream_sticks(core, fx, 1000000, 6, 0.55f, 0, 0, 0);
    feed(core, fx, action(1, SFA_ACT_EMERGENCY), t, flying());
    assert(near(fx.sticks_out.back().thr, 0.0f));
    core.tick(t + 20000, ground(), fx);
    assert(near(fx.sticks_out.back().thr, 0.0f));
}

void test_link_silence_in_stick_mode_holds_then_lands()
{
    LinkCore core(cfg()); Fake fx;
    uint32_t t = stream_sticks(core, fx, 1000000, 6, 0.6f, 0.3f, 0, 0);
    const uint32_t last = t - 20000;                                    // the last frame of any kind
    core.tick(last + 100000, flying(), fx);
    assert(!(core.flags() & SFA_TF_STICK_ACTIVE) && fx.modes.back() == LinkCore::Mode::PosHold);
    core.tick(last + 300000, flying(), fx);
    assert(core.flags() & SFA_TF_LINK_HOVER);
    assert((fx.lines == std::vector<std::string>{"command", "stop"}));
    core.tick(last + 2000000, flying(), fx);
    assert(fx.lines.back() == "land");
}

void test_stick_mode_ends_when_the_vehicle_stops_flying()
{
    LinkCore core(cfg()); Fake fx;
    uint32_t t = stream_sticks(core, fx, 1000000, 6, 0.6f, 0, 0, 0);
    core.tick(t, ground(), fx);                                          // e.g. the stock impact disarm
    assert(!(core.flags() & SFA_TF_STICK_ACTIVE) && near(fx.sticks_out.back().thr, 0) && fx.modes.back() == LinkCore::Mode::PosHold);
    assert(fx.lines.empty());
}

void test_stick_updates_cmd_seq()
{
    LinkCore core(cfg()); Fake fx;
    feed(core, fx, stick(77, 0.6f, 0, 0, 0), 1000000, flying());
    assert(core.last_cmd_seq() == 77 && core.cmd_age_ms(1030000) == 30);
}

// ---------------------------------------------------------------- guidance (tilt, and a climb rate the vehicle holds)

std::vector<uint8_t> guide(uint16_t seq, float climb, float roll, float pitch, float yaw)
{
    SfaGuide f{};
    sfa_header(&f.h, SFA_T_GUIDE);
    f.seq = seq; f.climb = climb; f.roll = roll; f.pitch = pitch; f.yaw = yaw;
    sfa_seal(&f, sizeof f);
    auto* p = reinterpret_cast<uint8_t*>(&f);
    return {p, p + sizeof f};
}

uint32_t stream_guide(LinkCore& core, Fake& fx, uint32_t t_us, int n, float climb)
{
    for (int i = 0; i < n; i++, t_us += 20000) {
        feed(core, fx, guide(static_cast<uint16_t>(500 + i), climb, 0.3f, 0, 0), t_us, flying());
        core.tick(t_us + 1000, flying(), fx);
    }
    return t_us;
}

void test_guide_flies_in_altitude_hold_with_a_climb_rate()
{
    LinkCore core(cfg()); Fake fx;
    uint32_t t = stream_guide(core, fx, 1000000, 6, 0.25f);
    assert((core.flags() & SFA_TF_STICK_ACTIVE) && fx.modes.back() == LinkCore::Mode::AltHold);
    assert(near(fx.sticks_out.back().climb, 0.55f));                    // deadzone 0.1, then half of the rest
    assert(fx.sticks_out.back().roll > 0.2f && core.last_cmd_seq() == 505);
    feed(core, fx, guide(1, -3.0f, 0, 0, 0), t, flying());
    assert(near(fx.sticks_out.back().climb, -1.0f));
    feed(core, fx, guide(2, 0.0f, 0, 0, 0), t + 20000, flying());       // zero climb is not "hold this height over the floor"
    assert(fx.sticks_out.back().climb > 0.1f && fx.sticks_out.back().climb < 0.102f);
    feed(core, fx, guide(3, NAN, 0, 0, 0), t + 40000, flying());
    assert(fx.sticks_out.back().climb < 0.102f && (core.flags() & SFA_TF_STICK_ACTIVE));
}

void test_guide_ends_like_stick_mode()
{
    LinkCore core(cfg()); Fake fx;
    uint32_t t = stream_guide(core, fx, 1000000, 6, 0.25f);
    core.tick(t + 80000, flying(), fx);
    assert(!(core.flags() & SFA_TF_STICK_ACTIVE) && fx.modes.back() == LinkCore::Mode::PosHold);
    assert(near(fx.sticks_out.back().climb, 0) && near(fx.sticks_out.back().roll, 0));
}

void test_never_zero_thrust_should_the_vehicle_be_in_stabilize_during_guide()
{
    LinkCore core(cfg()); Fake fx;
    stream_guide(core, fx, 1000000, 6, -0.5f);
    assert(fx.sticks_out.back().thr > 0.6f);
}

// ---- the cases of docs/SIMULATION_PLAN.ja.md, by their numbers. Times in ms after the last good command, on a clock that may wrap (L07)

struct Vehicle {     // flying on sticks at 50 Hz; `last`: when the last frame of any kind came [us]
    LinkCore core{LinkCore::Config{}};
    Fake fx;
    uint32_t last = 0;
    uint16_t seq = 0;
    explicit Vehicle(uint32_t start_us, LinkCore::View v = flying(0.8f))
    {
        for (int i = 0; i < 10; i++) sticks(start_us + static_cast<uint32_t>(i) * 20000u, v);
        assert(core.flags() & SFA_TF_STICK_ACTIVE);
        fx.lines.clear(); fx.vels.clear(); fx.modes.clear(); fx.sticks_out.clear();
    }
    void sticks(uint32_t t_us, LinkCore::View v) { feed(core, fx, stick(++seq, 0.6f, 0.2f, 0.0f, 0.0f), t_us, v); last = t_us; }
    void tick(float ms, LinkCore::View v = flying(0.8f)) { core.tick(last + static_cast<uint32_t>(ms * 1000.0f), v, fx); }
    long lands() const { return std::count(fx.lines.begin(), fx.lines.end(), std::string("land")); }
    bool on_sticks() const { return core.flags() & SFA_TF_STICK_ACTIVE; }
};

const uint32_t kStarts[] = {1000000u, 0xFFFFFFFFu - 180000u - 50000u};    // L07: the clock wraps 50 ms after the last command

void test_L01_sticks_99_ms_apart_go_on()
{
    for (uint32_t start : kStarts) {
        Vehicle v(start);
        for (int ms = 1; ms <= 99; ms++) v.tick(static_cast<float>(ms));
        assert(v.on_sticks() && v.fx.modes.empty());
        v.sticks(v.last + 99000u, flying(0.8f));
        assert(v.on_sticks() && v.fx.modes.back() == LinkCore::Mode::Stabilize);
    }
}

void test_L02_L04_L07_silence_holds_then_lands()
{
    for (uint32_t start : kStarts) {
        Vehicle v(start);
        v.tick(99.999f);
        assert(v.on_sticks());
        v.tick(100);
        assert(!v.on_sticks() && v.fx.modes.back() == LinkCore::Mode::PosHold && v.lands() == 0);
        assert(v.fx.sticks_out.back().roll == 0.0f && v.fx.sticks_out.back().pitch == 0.0f);
        for (int ms = 101; ms < 2000; ms++) v.tick(static_cast<float>(ms));
        assert(v.lands() == 0 && !v.on_sticks());
        assert(std::count(v.fx.lines.begin(), v.fx.lines.end(), std::string("stop")) >= 1);
        v.tick(2000);
        assert(v.lands() == 1);
    }
}

void test_L03_L07_an_old_velocity_does_not_go_on()
{
    for (uint32_t start : kStarts) {
        Vehicle v(start);
        v.last += 20000u;
        feed(v.core, v.fx, vel(99, 0.3f, 0.0f, 0.0f, 0.0f), v.last, flying(0.8f));
        v.tick(299);
        assert(v.fx.vels.size() == 1 && (v.core.flags() & SFA_TF_VEL_ACTIVE));
        v.tick(300);
        assert(v.fx.vels.size() == 2 && v.fx.vels[1].vx == 0.0f && v.fx.vels[1].vyaw == 0.0f && !(v.core.flags() & SFA_TF_VEL_ACTIVE));
        for (int ms = 301; ms < 1999; ms++) v.tick(static_cast<float>(ms));
        for (size_t i = 1; i < v.fx.vels.size(); i++) assert(v.fx.vels[i].vx == 0.0f);
    }
}

void test_L05_L06_land_until_it_lands()
{
    for (uint32_t start : kStarts) {
        Vehicle v(start);
        for (int ms = 20; ms < 2000; ms += 20) v.tick(static_cast<float>(ms));
        v.fx.ring_full = true;
        v.tick(2000);
        assert(v.lands() == 0 && !(v.core.flags() & SFA_TF_LINK_LAND));
        v.fx.ring_full = false;
        v.tick(2020);                                                 // L05: at the next tick
        assert(v.lands() == 1);
        v.tick(3019);
        assert(v.lands() == 1);
        v.tick(3020);                                                 // L06: a second later, still flying
        assert(v.lands() == 2);
        const LinkCore::View landing = {6 /*LANDING*/, true, 0.5f};
        for (int ms = 3040; ms < 8000; ms += 20) v.tick(static_cast<float>(ms), landing);
        assert(v.lands() == 2);
    }
}

void test_L08_staying_low_ends_the_sticks_until_a_hover()
{
    Vehicle v(1000000u);
    const uint32_t t0 = v.last + 20000u;
    v.sticks(t0, flying(0.19f));
    while (v.last + 20000u < t0 + 1500000u) { v.sticks(v.last + 20000u, flying(0.19f)); assert(v.on_sticks()); }
    v.sticks(t0 + 1500000u, flying(0.19f));
    assert(!v.on_sticks() && (v.core.flags() & SFA_TF_STICK_INHIBIT));
    for (int i = 0; i < 100; i++) v.sticks(v.last + 20000u, flying(0.8f));
    assert(!v.on_sticks() && (v.core.flags() & SFA_TF_STICK_INHIBIT));
    feed(v.core, v.fx, action(200, SFA_ACT_HOVER), v.last + 20000u, flying(0.8f));
    v.sticks(v.last + 40000u, flying(0.8f));
    assert(v.on_sticks() && !(v.core.flags() & SFA_TF_STICK_INHIBIT));
}

void test_L09_L10_limits_of_height_and_speed()
{
    const float nan = std::nanf(""), inf = INFINITY;
    struct { float alt, speed; bool allowed; } cases[] = {{1.6f, 0.0f, true}, {0.8f, 2.0f, true}, {1.601f, 0.0f, false}, {0.8f, 2.001f, false},
                                                          {nan, 0.0f, false}, {0.8f, nan, false}, {inf, 0.0f, false}, {-inf, 0.0f, false}, {0.8f, inf, false}};
    for (auto& c : cases) {
        Vehicle v(1000000u);
        v.sticks(v.last + 20000u, {5, true, c.alt, c.speed});
        assert(v.on_sticks() == c.allowed && !(v.core.flags() & SFA_TF_STICK_INHIBIT) == c.allowed);
        v.sticks(v.last + 20000u, flying(0.8f));
        assert(v.on_sticks() == c.allowed);                           // good values alone do not give it back
        feed(v.core, v.fx, action(200, SFA_ACT_HOVER), v.last + 20000u, flying(0.8f));
        v.sticks(v.last + 40000u, flying(0.8f));
        assert(v.on_sticks());
        for (auto& s : v.fx.sticks_out) assert(std::isfinite(s.thr) && std::isfinite(s.climb) && std::isfinite(s.roll) && std::isfinite(s.pitch) && std::isfinite(s.yaw));
        for (auto& x : v.fx.vels) assert(std::isfinite(x.vx) && std::isfinite(x.vy) && std::isfinite(x.vz) && std::isfinite(x.vyaw));
    }
}

void test_L10_unknown_height_ends_the_sticks_at_the_next_frame()
{
    for (auto bad : {LinkCore::View{5, true, std::nanf(""), 0.0f}, LinkCore::View{5, true, 0.8f, std::nanf("")}}) {
        Vehicle v(1000000u);
        for (int ms = 1; ms < 20; ms++) v.tick(static_cast<float>(ms), bad);
        v.sticks(v.last + 20000u, bad);
        assert(!v.on_sticks() && v.fx.modes.back() == LinkCore::Mode::PosHold);
    }
}

void test_a_height_that_the_range_contradicts_does_not_end_the_sticks()
{   // {estimated height, speed, range} and whether the sticks go on
    struct { float alt, range; bool goes_on; } cases[] = {{1.61f, 0.89f, true}, {1.61f, 1.03f, true},          // the third flight on the corners; the simulator
                                                          {1.61f, 1.15f, true}, {1.61f, 1.25f, true},          // 2027-01-02: 1.69 by its own, 1.11 by the range
                                                          {1.61f, 1.35f, false}, {1.61f, 1.6f, false},         // over a bed, over the floor: so high
                                                          {1.61f, 0.0f, false}, {1.61f, 0.05f, false},         // no range, a stray one
                                                          {1.61f, std::nanf(""), false}, {2.41f, 0.82f, true},     // 2027-01-02 16:06: 0.85 m up, "2.4"
                                                          {4.9f, 0.89f, true}, {5.1f, 0.89f, false}};
    for (auto& c : cases) {
        Vehicle v(1000000u);
        v.sticks(v.last + 20000u, {5, true, c.alt, 0.0f, c.range});
        assert(v.on_sticks() == c.goes_on && !(v.core.flags() & SFA_TF_STICK_INHIBIT) == c.goes_on);
    }
    struct { int missing; bool goes_on; } gaps[] = {{1, true}, {18, true}, {45, true}, {60, false}};      // rows of 20 ms without a range in between, as behind a gate's stool
    for (auto& c : gaps) {
        Vehicle v(1000000u);
        for (int i = 0; i < 10; i++) v.sticks(v.last + 20000u, {5, true, 1.7f, 0.0f, 0.9f});
        for (int i = 0; i < c.missing; i++) v.sticks(v.last + 20000u, {5, true, 1.7f, 0.0f, i % 2 ? 0.0f : 0.05f});
        v.sticks(v.last + 20000u, {5, true, 1.7f, 0.0f, 0.9f});
        assert(v.on_sticks() == c.goes_on);
    }
    for (float range : {0.9f, 0.19f, 0.0f}) {                                  // low by its own estimate for 2 s
        Vehicle v(1000000u);
        for (int i = 0; i < 100; i++) v.sticks(v.last + 20000u, {5, true, 0.15f, 0.0f, range});
        assert(v.on_sticks() == (range > 0.2f));
    }
}

int main()
{
    test_velocity_is_passed_through_in_si_units_when_flying();
    test_velocity_is_clamped_to_the_stock_rc_limits();
    test_velocity_rejects_nan();
    test_climb_is_dropped_at_the_altitude_ceiling();
    test_velocity_is_ignored_unless_flying();
    test_takeoff_enters_sdk_mode_then_takes_off_and_acks();
    test_land_emergency_hover_actions();
    test_unknown_action_is_bad_arg_and_full_ring_is_busy();
    test_text_is_injected_verbatim();
    test_text_with_control_characters_is_rejected();
    test_ping_answers_pong_with_device_time();
    test_corrupt_frames_are_ignored();
    test_first_sender_is_bound_and_others_ignored();
    test_rebind_only_when_disarmed_and_old_peer_silent();
    test_failsafe_hovers_after_300ms_then_lands_after_2s();
    test_land_is_repeated_every_second_while_still_flying();
    test_any_host_frame_keeps_the_link_alive();
    test_failsafe_is_rearmed_by_a_new_frame();
    test_failsafe_does_nothing_on_the_ground_or_without_a_peer();
    test_land_is_retried_when_the_ring_is_full();
    test_land_waits_while_taking_off();
    test_cmd_age_saturates();
    test_vel_active_flag_follows_the_stream();
    test_bench_starts_on_the_ground_and_acks();
    test_bench_is_refused_when_armed_flying_or_taking_off();
    test_bench_bad_arguments_and_duration_clamp();
    test_bench_motor_zero_stops();
    test_bench_stops_when_the_link_goes_silent();
    test_bench_kept_alive_by_pings_and_ends_by_itself();
    test_emergency_also_stops_a_bench_test();
    test_end_of_a_vel_stream_holds_position_and_heading();
    test_failsafe_hover_does_not_stop_twice_when_the_stream_ends_with_the_link();
    test_no_stop_unless_flying();
    test_stop_is_retried_when_the_ring_was_full();
    test_stick_is_ignored_unless_flying();
    test_first_sticks_prime_the_mode_switch_before_taking_over();
    test_sticks_get_the_stock_deadband_and_are_clamped();
    test_stick_rejects_nan_without_leaving_stick_mode();
    test_stick_stream_end_returns_to_position_hold();
    test_neutral_sticks_keep_flowing_after_stick_mode_was_used();
    test_no_neutral_sticks_before_stick_mode_is_ever_used();
    test_hover_action_leaves_stick_mode();
    test_vel_frame_leaves_stick_mode();
    test_land_and_emergency_leave_stick_mode_first();
    test_stick_mode_ends_at_the_height_limits_and_stays_out_until_hover();
    test_a_pass_over_a_table_does_not_end_stick_mode_but_staying_low_does();
    test_stick_mode_ends_above_the_speed_limit_and_stays_out_until_hover();
    test_hover_action_keeps_the_throttle_until_the_mode_switch_is_through();
    test_emergency_and_leaving_flight_drop_the_throttle_at_once();
    test_link_silence_in_stick_mode_holds_then_lands();
    test_stick_mode_ends_when_the_vehicle_stops_flying();
    test_stick_updates_cmd_seq();
    test_guide_flies_in_altitude_hold_with_a_climb_rate();
    test_guide_ends_like_stick_mode();
    test_never_zero_thrust_should_the_vehicle_be_in_stabilize_during_guide();
    test_L01_sticks_99_ms_apart_go_on();
    test_L02_L04_L07_silence_holds_then_lands();
    test_L03_L07_an_old_velocity_does_not_go_on();
    test_L05_L06_land_until_it_lands();
    test_L08_staying_low_ends_the_sticks_until_a_hover();
    test_L09_L10_limits_of_height_and_speed();
    test_L10_unknown_height_ends_the_sticks_at_the_next_frame();
    test_a_height_that_the_range_contradicts_does_not_end_the_sticks();
    std::printf("link_core tests OK\n");
    return 0;
}
