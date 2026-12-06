// Host tests for RawAccum (raw_accum.hpp):  make -C firmware/app/test test
#include <cassert>
#include <cmath>
#include <cstdio>

#include "../raw_accum.hpp"

using sfa::RawAccum;

int main()
{
    { // flow counts are summed (they are increments), gyro is averaged, the lowest squal is kept
        RawAccum a;
        a.add_flow(10, -3, 120);
        a.add_flow(5, 4, 90);
        a.add_gyro(0.2f, -0.4f);
        a.add_gyro(0.4f, 0.0f);
        const RawAccum::Out o = a.take();
        assert(o.flow_dx == 15 && o.flow_dy == 1 && o.flow_n == 2 && o.flow_squal == 90);
        assert(o.gyro_n == 2 && std::fabs(o.gyro_avg[0] - 0.3f) < 1e-6f && std::fabs(o.gyro_avg[1] + 0.2f) < 1e-6f);
    }
    { // take() starts a new interval; an empty one reports zeros, not stale values
        RawAccum a;
        a.add_flow(7, 7, 200);
        a.add_gyro(1.0f, 1.0f);
        a.take();
        const RawAccum::Out o = a.take();
        assert(o.flow_dx == 0 && o.flow_dy == 0 && o.flow_n == 0 && o.flow_squal == 0);
        assert(o.gyro_n == 0 && o.gyro_avg[0] == 0.0f && o.gyro_avg[1] == 0.0f);
    }
    { // sums saturate instead of wrapping when the task stalls
        RawAccum a;
        for (int i = 0; i < 20; i++) a.add_flow(30000, -30000, 100);
        const RawAccum::Out o = a.take();
        assert(o.flow_dx == 32767 && o.flow_dy == -32768 && o.flow_n == 20);
    }
    { // sample counters saturate at 255
        RawAccum a;
        for (int i = 0; i < 300; i++) a.add_gyro(0.1f, 0.1f);
        const RawAccum::Out o = a.take();
        assert(o.gyro_n == 255 && std::fabs(o.gyro_avg[0] - 0.1f) < 1e-5f);
    }
    { // vertical accel: mean, population standard deviation, min and max of every 400 Hz sample (vibration)
        RawAccum a;
        a.add_accel(0.0f, 0.0f, -9.0f);
        a.add_accel(0.0f, 0.0f, -10.0f);
        a.add_accel(0.0f, 0.0f, -11.0f);
        a.add_accel(0.0f, 0.0f, -10.0f);
        const RawAccum::Out o = a.take();
        assert(o.accel_n == 4 && std::fabs(o.accel_z_avg + 10.0f) < 1e-5f);
        assert(std::fabs(o.accel_z_std - std::sqrt(0.5f)) < 1e-5f);
        assert(o.accel_z_min == -11.0f && o.accel_z_max == -9.0f);
    }
    { // horizontal accel: mean and population standard deviation of x and y (does the vibration shift them too?)
        RawAccum a;
        a.add_accel(1.0f, -2.0f, -9.8f);
        a.add_accel(3.0f, -2.0f, -9.8f);
        a.add_accel(1.0f, 2.0f, -9.8f);
        a.add_accel(3.0f, 2.0f, -9.8f);
        const RawAccum::Out o = a.take();
        assert(std::fabs(o.accel_xy_avg[0] - 2.0f) < 1e-5f && std::fabs(o.accel_xy_avg[1]) < 1e-5f);
        assert(std::fabs(o.accel_xy_std[0] - 1.0f) < 1e-5f && std::fabs(o.accel_xy_std[1] - 2.0f) < 1e-5f);
    }
    { // an interval without accel samples reports zeros
        RawAccum a;
        a.add_accel(0.5f, 0.5f, -9.8f);
        a.take();
        const RawAccum::Out o = a.take();
        assert(o.accel_n == 0 && o.accel_z_avg == 0.0f && o.accel_z_std == 0.0f && o.accel_z_min == 0.0f && o.accel_z_max == 0.0f);
        assert(o.accel_xy_avg[0] == 0.0f && o.accel_xy_avg[1] == 0.0f && o.accel_xy_std[0] == 0.0f && o.accel_xy_std[1] == 0.0f);
    }
    std::printf("raw_accum tests OK\n");
    return 0;
}
