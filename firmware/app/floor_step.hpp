// The floor under the vehicle is not always the one it started from. Over a stool the downward range drops from 0.7 to 0.3 m within
// 0.1 s; taken for a movement, that is a fall at 2 m/s, and the climb-rate loop answered with full thrust: 16 to 31 cm up
// in three flights through a gate on a stool (2026-12-27). Here a sudden change of the range that the accelerometers know nothing of is
// a change of the floor's height. While the range is changing it is not used at all, the vehicle coasts on its accelerometers
// for a quarter of a second, and then the new floor is where the range says it is.
//
// Called with every range sample while the estimator runs. Host-testable: no ESP-IDF here.
// Applied to the upstream estimator by firmware/patches/floor-step.patch.
#pragma once
#include <cmath>
#include <cstdint>

namespace sfa {

class FloorStep {
public:
    static constexpr float kStep = 0.12f;       // [m] off the estimate by this much at once: the floor, not the vehicle
    static constexpr float kAgree = 0.08f;      // [m] the estimate has to have followed the range this well before
    static constexpr int kAgreeSamples = 10;    //     for so many samples: never during the take-off, when it does not yet
    static constexpr float kMinHeight = 0.30f;  // [m] and at this height at least
    static constexpr float kSettle = 0.04f;     // [m] a change from sample to sample that means "still crossing the edge"
    static constexpr uint32_t kCoastUs = 250000;     // without the range for this long after the last such change
    static constexpr uint32_t kCoastMaxUs = 800000;  // but no longer than this in all
    static constexpr float kSame = 0.15f;       // [m] so near to the floor it started from: it is that one

    // range: straight down [m]; height: the estimate [m]. Returns the height to use, or a negative number: use none this time.
    float update(float range, float height, uint32_t now_us)
    {
        const bool jump = have_last_ && std::fabs(range - last_) > kSettle;
        last_ = range;
        have_last_ = true;
        if (coasting_) {
            if (jump) last_jump_us_ = now_us;
            if (now_us - last_jump_us_ < kCoastUs && now_us - since_us_ < kCoastMaxUs) return -1.0f;
            coasting_ = false;
            floor_ = height - range;
            if (floor_ < kSame) floor_ = 0.0f; // nor is there a pit
            agreed_ = kAgreeSamples;
            return range + floor_;
        }
        const float off = std::fabs(range + floor_ - height);
        if (agreed_ >= kAgreeSamples && height > kMinHeight && off > kStep) {
            coasting_ = true;
            since_us_ = last_jump_us_ = now_us;
            return -1.0f;
        }
        if (off < kAgree) agreed_ += agreed_ < kAgreeSamples;
        else if (off > kStep) agreed_ = 0; // in between: perhaps the beginning of a step, so what was agreed stands
        return range + floor_;
    }

    void reset() { *this = FloorStep{}; }
    float floor() const { return floor_; } // [m] above the one it started from
    bool coasting() const { return coasting_; }
    // What the optical flow sees is this far away: while an edge is being crossed only the range itself tells.
    float below(float height) const { return coasting_ ? last_ : height - floor_; }

private:
    float floor_ = 0.0f, last_ = 0.0f;
    bool have_last_ = false, coasting_ = false;
    int agreed_ = 0;
    uint32_t since_us_ = 0, last_jump_us_ = 0;
};

}  // namespace sfa
