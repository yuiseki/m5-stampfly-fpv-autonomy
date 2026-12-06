// BatteryMute — silence the buzzer while no battery is connected (USB power only), header-only so it is
// unit-tested on the host (test/test_battery_mute.cpp).
//
// Without a battery the power monitor reads 1.7-2.0 V, which the stock failsafe reports as a critical battery and
// beeps about forever. A real LiPo is never that low in use, so: below kAbsentV for kHoldUs -> mute, above
// kPresentV for kHoldUs -> unmute. Between the two nothing changes, so a sagging real battery keeps its warnings.
// update() returns a change only when the decision changes (the stock mute command writes NVS each time).
// The first decision after boot is always returned, which also overrides a mute saved earlier (e.g. `sound off`).
#pragma once
#include <cstdint>

namespace sfa {

class BatteryMute {
public:
    enum Change { kNone, kMute, kUnmute };
    static constexpr float kAbsentV = 2.5f;
    static constexpr float kPresentV = 3.0f;
    static constexpr uint32_t kHoldUs = 1000000;

    Change update(float volts, uint32_t now_us)
    {
        const int side = volts < kAbsentV ? -1 : (volts > kPresentV ? 1 : 0);
        if (side != side_) {
            side_ = side;
            since_us_ = now_us;
        }
        if (side == 0 || now_us - since_us_ < kHoldUs) return kNone;
        const bool want_mute = side < 0;
        if (decided_ && want_mute == muted_) return kNone;
        decided_ = true;
        muted_ = want_mute;
        return muted_ ? kMute : kUnmute;
    }
    bool muted() const { return decided_ && muted_; }

private:
    int side_ = 2; // none yet
    uint32_t since_us_ = 0;
    bool decided_ = false;
    bool muted_ = false;
};

}  // namespace sfa
