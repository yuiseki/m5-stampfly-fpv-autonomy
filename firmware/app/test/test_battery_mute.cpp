// Host tests for BatteryMute (battery_mute.hpp):  make -C firmware/app/test test
#include <cassert>
#include <cstdio>

#include "../battery_mute.hpp"

using sfa::BatteryMute;

int main()
{
    { // first decision is always reported, so the buzzer's saved mute state is brought in line at boot
        BatteryMute m;
        assert(m.update(1.7f, 0) == BatteryMute::kNone);  // needs 1 s of evidence
        assert(m.update(1.7f, 999000) == BatteryMute::kNone);
        assert(m.update(1.7f, 1000000) == BatteryMute::kMute);
        assert(m.update(1.7f, 5000000) == BatteryMute::kNone); // no repeat: each change writes NVS once
    }
    { // a battery present at boot: unmute is reported once
        BatteryMute m;
        m.update(3.9f, 0);
        assert(m.update(3.9f, 1000000) == BatteryMute::kUnmute);
        assert(m.update(3.9f, 2000000) == BatteryMute::kNone);
    }
    { // battery plugged in, then pulled out
        BatteryMute m;
        m.update(1.8f, 0);
        assert(m.update(1.8f, 1000000) == BatteryMute::kMute);
        assert(m.update(4.1f, 2000000) == BatteryMute::kNone);
        assert(m.update(4.1f, 3000000) == BatteryMute::kUnmute);
        assert(m.update(1.9f, 4000000) == BatteryMute::kNone);
        assert(m.update(1.9f, 5000000) == BatteryMute::kMute);
    }
    { // hysteresis: a sagging battery between 2.5 and 3.0 V changes nothing (its warnings must still sound)
        BatteryMute m;
        m.update(3.9f, 0);
        assert(m.update(3.9f, 1000000) == BatteryMute::kUnmute);
        for (uint32_t t = 1100000; t < 10000000; t += 100000) assert(m.update(2.7f, t) == BatteryMute::kNone);
        assert(!m.muted());
    }
    { // a brief dip below 2.5 V (motor load) does not mute
        BatteryMute m;
        m.update(3.7f, 0);
        m.update(3.7f, 1000000);
        assert(m.update(2.3f, 2000000) == BatteryMute::kNone);
        assert(m.update(3.6f, 2500000) == BatteryMute::kNone);
        assert(m.update(2.3f, 2600000) == BatteryMute::kNone);
        assert(m.update(2.3f, 3500000) == BatteryMute::kNone); // only 0.9 s below
        assert(!m.muted());
    }
    std::printf("battery_mute tests OK\n");
    return 0;
}
