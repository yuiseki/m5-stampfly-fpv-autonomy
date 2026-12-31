// What gives way when a motor would need more than it has, or less than nothing: first the yaw torque (down to yaw_keep of it), then
// the thrust, which is lowered, or raised (then it climbs a little: the price; Lean: LeanRigidBodyDynamics, raised_feasible);
// roll and pitch stay whole. The stock mixer cuts the motor off at its limit instead, and the vehicle tips over: in the
// simulation 6 of 160 flights ended that way, none with this (docs/sim/gate-state.md). Away from the limit nothing changes.
// Applied to the upstream mixer by firmware/patches/mixer-priority.patch. Mirrored in sim/stampfly_fpv/vehicle.py.
#pragma once
#include <algorithm>

namespace sfa {

// thrust [N] in total; rp, yaw: what roll and pitch, and yaw, add to each motor [N]; top: the most a motor gives [N].
inline void mixer_priority(float thrust, const float rp[4], const float yaw[4], float top, float out[4], float yaw_keep = 0.5f)
{
    float k = 1.0f;
    for (int i = 0; i < 4; i++) {
        const float level = thrust * 0.25f + rp[i];
        if (yaw[i] > 0.0f) k = std::min(k, std::max(top - level, 0.0f) / yaw[i]);
        if (yaw[i] < 0.0f) k = std::min(k, std::max(level, 0.0f) / -yaw[i]);
    }
    k = std::max(k, yaw_keep);
    float part[4], most = -1e9f, least = 1e9f;
    for (int i = 0; i < 4; i++) {
        part[i] = rp[i] + k * yaw[i];
        most = std::max(most, part[i]);
        least = std::min(least, part[i]);
    }
    const float each = std::max(std::min(thrust * 0.25f, top - most), -least);
    for (int i = 0; i < 4; i++) out[i] = each + part[i];
}

}  // namespace sfa
