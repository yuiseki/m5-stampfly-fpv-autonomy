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
    std::printf("link_core tests OK\n");
    return 0;
}
