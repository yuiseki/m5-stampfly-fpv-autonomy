// The floor under the vehicle is not always the one it started from. Over a stool the downward range falls from 0.7 to 0.25 m;
// taken for a movement, that is a fall at 2 m/s, and the climb-rate loop answered with full thrust: 16 to 31 cm up in four
// flights through a gate on a stool (2026-12-27).
//
// The range does not jump. The sensor sees a wide spot, and the edge of a stool passes through it in 0.1 to 0.2 s, 3 to 11 cm from
// sample to sample, so the estimate, which trusts the range far more than the accelerometers, goes along all the way and never
// disagrees with it by much. This keeps a height of its own that listens to the accelerometers first and to the range slowly
// (kFollow). When the two part, the floor has changed: from then on the range is not used, the estimate is put back to the own
// height and climb rate without what the range did to them in the last kUndoUs, and when the range is steady again the new floor is
// where the range says it is. Is it back where the floor it knows would be, that is the floor, at once.
//
// predict() with every IMU sample, update() with every range sample. Host-testable: no ESP-IDF here.
// Applied to the upstream estimator by firmware/patches/floor-step.patch.
#pragma once
#include <cmath>
#include <cstdint>

namespace sfa {

class FloorStep {
public:
    static constexpr float kFollow = 2.0f;      // [rad/s] how fast the own height follows the range
    static constexpr float kStep = 0.08f;       // [m] so far from the own height: the floor, not the vehicle
    static constexpr uint32_t kUndoUs = 300000; // an edge was already passing before it was noticed: for so long at most
    static constexpr float kAgree = 0.05f;      // [m] they have to have agreed this well before
    static constexpr float kAgreeS = 0.5f;      // [s]     for so long: never during the take-off
    static constexpr float kMinHeight = 0.30f;  // [m] and at this height at least
    static constexpr float kSettle = 0.04f;     // [m] a change of the floor by this much means "still crossing the edge"
    static constexpr uint32_t kCoastUs = 200000;      // without the range until it has been steady for this long
    static constexpr uint32_t kCoastMaxUs = 600000;   // but no longer than this in all: a floor does not go on changing, a vehicle does
    static constexpr float kBack = 0.08f, kDrift = 0.15f;  // [m], [m/s] back on a floor it knows: within this, and this for the time without
    static constexpr int kBackSamples = 3;
    static constexpr float kSame = 0.15f;       // [m] so near to the floor it started from: it is that one

    // dv: the change of the climb rate by the accelerometers [m/s] in dt [s]
    void predict(float dv, float dt)
    {
        v_ += dv + b_ * dt;
        h_ += v_ * dt;
    }

    // range: straight down [m]; height, climb: the estimate [m], [m/s]. Returns the height to correct the estimate with, or a
    // negative number: none this time, set the estimate to height() and climb() instead.
    float update(float range, float height, float climb, uint32_t now_us)
    {
        const float dt = have_ ? std::fmin((now_us - last_us_) * 1e-6f, 0.1f) : 0.0f;
        if (dt > 0.0f) slope_ += 0.3f * ((range - last_) / dt - slope_);
        last_us_ = now_us;
        last_ = range;
        if (!have_) {
            have_ = true;
            h_ = height;
            v_ = climb;
        }
        if (coasting_) return coast(range, now_us);
        const float off = range + floor_ - h_;
        if (agreed_ >= kAgreeS && height > kMinHeight && std::fabs(off) > kStep) {
            undo(now_us);
            coasting_ = true;
            back_ = 0;
            edge_ = h_ - range;
            since_us_ = moved_us_ = now_us;
            return -1.0f;
        }
        if (std::fabs(off) < kAgree) agreed_ = std::fmin(agreed_ + dt, kAgreeS);
        else if (agreed_ < kAgreeS) agreed_ = 0.0f;  // once agreed it stands: this may be the beginning of a step
        const Fix f{now_us, 3.0f * kFollow * dt * off, 3.0f * kFollow * kFollow * dt * off, kFollow * kFollow * kFollow * dt * off};
        h_ += f.h;
        v_ += f.v;
        b_ += f.b;
        fix_[next_] = f;
        next_ = (next_ + 1) % kFixes;
        return range + floor_;
    }

    void reset() { *this = FloorStep{}; }
    float height() const { return h_; }
    float climb() const { return v_; }
    float floor() const { return floor_; } // [m] above the one it started from
    bool coasting() const { return coasting_; }
    // What the optical flow sees is this far away: while an edge is being crossed only the range itself tells.
    float below(float height) const { return coasting_ ? last_ : height - floor_; }

private:
    struct Fix { uint32_t t; float h, v, b; };
    static constexpr int kFixes = 32;   // 0.3 s at up to 100 a second

    float coast(float range, uint32_t now_us)
    {
        if (std::fabs(h_ - range - edge_) > kSettle) {
            edge_ = h_ - range;
            moved_us_ = now_us;
        }
        const float without = (now_us - since_us_) * 1e-6f;
        const float to_old = range + floor_ - h_, to_start = range - h_;
        const float off = std::fabs(to_old) < std::fabs(to_start) ? to_old : to_start;
        back_ = std::fabs(off) < kBack + kDrift * without ? back_ + 1 : 0;
        if (back_ >= kBackSamples) {                // on a floor it knows: what is off is what the accelerometers made of it
            if (off == to_start) floor_ = 0.0f;
            v_ += off / std::fmax(without, 0.3f);
        } else if (now_us - moved_us_ >= kCoastUs || without > kCoastMaxUs * 1e-6f) {
            floor_ = h_ - range;
            if (floor_ < kSame) floor_ = 0.0f;      // nor is there a pit
            if (without > kCoastMaxUs * 1e-6f) {    // it does not know: the range is right until they agree again
                agreed_ = 0.0f;
                v_ = std::fmax(-1.0f, std::fmin(1.0f, slope_));
            }
        } else {
            return -1.0f;
        }
        coasting_ = false;
        for (Fix& f : fix_) f = {};
        h_ = range + floor_;
        return -1.0f;
    }

    void undo(uint32_t now_us)
    {
        for (Fix& f : fix_) {
            const uint32_t ago = now_us - f.t;
            if (ago < kUndoUs) {
                h_ -= f.h + f.v * ago * 1e-6f;
                v_ -= f.v;
                b_ -= f.b;
            }
            f = {};
        }
    }

    Fix fix_[kFixes] = {};
    int next_ = 0, back_ = 0;
    float h_ = 0.0f, v_ = 0.0f, b_ = 0.0f;  // own height, climb rate, and what the accelerometers read too little [m/s^2]
    float floor_ = 0.0f, last_ = 0.0f, slope_ = 0.0f, edge_ = 0.0f, agreed_ = 0.0f;
    bool have_ = false, coasting_ = false;
    uint32_t last_us_ = 0, since_us_ = 0, moved_us_ = 0;
};

}  // namespace sfa
