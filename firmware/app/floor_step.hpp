// The floor under the vehicle is not always the one it started from. Over a stool the downward range falls from 0.7 to 0.25 m;
// taken for a movement, that is a fall at 2 m/s, and the climb-rate loop answered with full thrust: 16 to 31 cm up in four
// flights through a gate on a stool (2026-12-27).
//
// This keeps a height of its own from the accelerometers, corrected by the range, and asks of every sample one question: can the
// vehicle have moved like that since the last one? The accelerometers and the range agree on that to 3 cm in 30 ms (13 real flights, 2026-12-27 and 28). If it can, the
// floor is the same and the range corrects height and climb rate. If it cannot, the floor has changed by the difference. An edge
// passes through the sensor's wide spot in 0.1 to 0.2 s, 3 to 11 cm from sample to sample; a stray reading is a floor that comes and
// goes. Neither moves the vehicle. No number of edges in a row makes it lose its climb rate, since any flat floor shows that again.
//
// The version before compared the range with the heights of the floors it knew. A stool's edge passes through those heights too: after
// a treadmill's hood, a gap and a stool it was off by 0.4 m/s, gave up, believed the range, and two readings of 14 and 6 cm from
// nowhere became a fall at 2.5 m/s (2026-12-28: full thrust, up and into the wall).
//
// predict() with every IMU sample, update() with every range sample. Host-testable: no ESP-IDF here.
// Applied to the upstream estimator by firmware/patches/floor-step.patch.
#pragma once
#include <cmath>
#include <cstdint>

namespace sfa {

class FloorStep {
public:
    static constexpr float kFollow = 2.5f;      // [rad/s] how fast the own height follows the range
    static constexpr float kNoise = 0.015f;     // [m] a change between two samples this much, and this much per second between them,
    static constexpr float kEdge = 0.06f;       // [m] from here on it is an edge at once, below only
    static constexpr float kPart = 0.05f;       // [m] nor may the range part from the own height by more than this,
    static constexpr int kParts = 5;            // ... so many times with less than this between them
    static constexpr uint32_t kPartsUs = 600000;
    static constexpr int kDoubts = 2;           // ... after so many samples that say the same
    static constexpr float kUnsure = 0.30f;     // [m/s] ... away from the own movement is still the same floor
    static constexpr float kAgree = 0.05f;      // [m] range and estimate have to have agreed this well before
    static constexpr float kAgreeS = 0.5f;      // [s]     for so long: never during the take-off
    static constexpr float kMinHeight = 0.30f;  // [m] and at this height at least
    static constexpr int kSteady = 2;           // samples on the same floor before the range counts again
    static constexpr int kStanding = 6;         // samples on the same floor before it may be the one it started from
    static constexpr float kBias = 1.0f;        // [m/s^2] the accelerometers read no more than this too little
    static constexpr float kAlike = 0.6f;       // [m/s] so many differences in a row as like as this are no edge
    static constexpr int kAlikeN = 10;
    static constexpr float kTooNear = 0.10f;    // [m]
    static constexpr float kSame = 0.15f;       // [m] so near to that one: it is that one

    // dv: the change of the climb rate by the accelerometers [m/s] in dt [s]
    void predict(float dv, float dt)
    {
        v_ += dv + b_ * dt;
        h_ += v_ * dt;
        moved_ += v_ * dt;
    }

    // range: straight down [m]; height, climb: the estimate [m], [m/s]. Returns the height to correct the estimate with, or a
    // negative number: none this time, set the estimate to height() and climb() instead.
    float update(float range, float height, float climb, uint32_t now_us)
    {
        if (!have_) {
            have_ = true;
            h_ = height;
            v_ = climb;
            last_us_ = now_us;
            sure(range, now_us);
            return range;
        }
        const float dt = std::fmin((now_us - last_us_) * 1e-6f, 0.1f);
        last_us_ = now_us;
        last_ = range;
        if (range >= kTooNear) before_ = range;
        const float since = std::fmax((now_us - sure_us_) * 1e-6f, 1e-3f);
        const float jump = range - sure_ - moved_;          // since the last sample it was sure of
        if (!flying_) {
            const float off = range - h_;
            agreed_ = std::fabs(off) < kAgree ? agreed_ + dt : 0.0f;
            flying_ = agreed_ >= kAgreeS && height > kMinHeight;
            follow(off, dt);
            sure(range, now_us);
            return range;
        }
        // Noise and the first centimetres of an edge look alike: leave such a sample out and let the next ones tell.
        if (std::fabs(jump) > kNoise + kUnsure * since && std::fabs(jump) < kEdge && doubts_ < kDoubts) {
            doubts_++;
            return -1.0f;
        }
        if (std::fabs(jump) > kNoise + kUnsure * since) {
            floor_ -= jump;
            steady_ = 0;
            // An edge changes from sample to sample and is over soon. The same difference every time is the own climb rate, gone wrong.
            const float rate = jump / since;
            alike_ = std::fabs(rate - rate_) < kAlike ? alike_ + 1 + doubts_ : 0;
            rate_ += (rate - rate_) / (alike_ > 0 ? 2.0f : 1.0f);
            sure(range, now_us);
            if (alike_ >= kAlikeN) {
                v_ += rate_;
                b_ = 0.0f;
                alike_ = 0;
            }
            return -1.0f;
        }
        // An edge crossed slowly passes for a movement from sample to sample, but the own movement does not go along with it. If they
        // go on parting it is no edge but the own climb rate, and the range is to put that right.
        const float parted = range + floor_ - h_;
        if (now_us - parted_us_ > kPartsUs) parts_ = 0;
        if (std::fabs(parted) > kPart && parts_ < kParts) {
            floor_ -= parted;
            parts_++;
            parted_us_ = now_us;
            steady_ = 0;
            sure(range, now_us);
            return -1.0f;
        }
        sure(range, now_us);
        alike_ = 0;
        if (steady_ < kStanding) steady_++;
        if (steady_ < kSteady) return -1.0f;
        if (steady_ == kStanding && floor_ < kSame && floor_ != 0.0f) {      // nor is there a pit
            h_ -= floor_;
            floor_ = 0.0f;
            return -1.0f;                       // the height is put right, the climb rate was
        }
        follow(range + floor_ - h_, dt);
        return h_;                              // smoother than the range: the estimator makes a climb rate of every centimetre
    }

    void reset() { *this = FloorStep{}; }
    float height() const { return h_; }
    float climb() const { return v_; }
    float floor() const { return floor_; } // [m] above the one it started from
    bool coasting() const { return flying_ && steady_ < kSteady; }
    // What the optical flow sees is this far away: while an edge is being crossed only the range itself tells. A range of a few
    // centimetres is a stray reading or too near for the flow anyway: then what was below before it. Taken as it was, it made the
    // flow of a flight at 1 m/s one of nothing (2026-12-28).
    float below(float height) const { return last_ < kTooNear && flying_ ? before_ : coasting() ? last_ : height - floor_; }

private:
    void sure(float range, uint32_t now_us)
    {
        sure_ = range;
        sure_us_ = now_us;
        moved_ = 0.0f;
        doubts_ = 0;
    }

    void follow(float off, float dt)
    {
        h_ += 3.0f * kFollow * dt * off;
        v_ += 3.0f * kFollow * kFollow * dt * off;
        b_ = std::fmax(-kBias, std::fmin(kBias, b_ + kFollow * kFollow * kFollow * dt * off));
    }

    float h_ = 0.0f, v_ = 0.0f, b_ = 0.0f;  // own height, climb rate, and what the accelerometers read too little [m/s^2]
    float moved_ = 0.0f;                    // own movement since the last sample it was sure of
    float floor_ = 0.0f, last_ = 0.0f, before_ = 0.0f, sure_ = 0.0f, agreed_ = 0.0f, rate_ = 0.0f;
    int steady_ = kStanding, alike_ = 0, doubts_ = 0, parts_ = 0;
    bool have_ = false, flying_ = false;
    uint32_t last_us_ = 0, sure_us_ = 0, parted_us_ = 0;
};

}  // namespace sfa
