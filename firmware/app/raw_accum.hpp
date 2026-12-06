// RawAccum — raw optical flow and gyro gathered between two TELEM frames, header-only so it is unit-tested on the
// host (test/test_raw_accum.cpp).
//
// The flow sensor reports count increments at 100 Hz and the gyro rates at 400 Hz, while TELEM goes out at 50 Hz.
// Flow counts are summed (every sample counts: a dropped one is distance lost), the gyro is averaged, and the lowest
// surface quality is kept. Sums and counters saturate rather than wrap. take() returns the interval and starts the next.
// Used to split where the flow velocity is lost on the start of a leg (room-camera comparison, 2026-12-04).
// The raw vertical accel (400 Hz) is reduced to its mean, standard deviation, min and max, to see the vibration that
// the 50 Hz single sample hides: the ESKF's vz began to spike when the XIAO went on board (2026-12-05). x and y are
// reduced to their mean and standard deviation: without gravity on them, a vibration that saturates somewhere shifts
// only z, while a sensor that bends every axis the same way shifts x and y too.
#pragma once
#include <cmath>
#include <cstdint>

namespace sfa {

class RawAccum {
public:
    struct Out {
        int16_t flow_dx, flow_dy;
        uint8_t flow_n, flow_squal;
        float gyro_avg[2];
        uint8_t gyro_n;
        float accel_z_avg, accel_z_std, accel_z_min, accel_z_max;  // [m/s^2] raw, body FRD
        float accel_xy_avg[2], accel_xy_std[2];                    // [m/s^2] raw x, y, body FRD
        uint8_t accel_n;
    };

    void add_flow(int16_t dx, int16_t dy, uint8_t squal)
    {
        dx_ += dx;
        dy_ += dy;
        if (flow_n_ == 0 || squal < squal_) squal_ = squal;
        flow_n_++;
    }

    void add_gyro(float gx, float gy)
    {
        gx_ += gx;
        gy_ += gy;
        gyro_n_++;
    }

    void add_accel(float ax, float ay, float az)
    {
        ax_sum_ += ax;
        ay_sum_ += ay;
        ax_sq_ += static_cast<double>(ax) * ax;
        ay_sq_ += static_cast<double>(ay) * ay;
        if (accel_n_ == 0 || az < az_min_) az_min_ = az;
        if (accel_n_ == 0 || az > az_max_) az_max_ = az;
        az_sum_ += az;
        az_sq_ += static_cast<double>(az) * az;
        accel_n_++;
    }

    Out take()
    {
        Out o{};
        o.flow_dx = sat16(dx_);
        o.flow_dy = sat16(dy_);
        o.flow_n = sat8(flow_n_);
        o.flow_squal = flow_n_ ? squal_ : 0;
        if (gyro_n_) {
            o.gyro_avg[0] = static_cast<float>(gx_ / gyro_n_);
            o.gyro_avg[1] = static_cast<float>(gy_ / gyro_n_);
        }
        o.gyro_n = sat8(gyro_n_);
        if (accel_n_) {
            const double mean = az_sum_ / accel_n_;
            o.accel_z_avg = static_cast<float>(mean);
            o.accel_z_std = stdev(az_sq_, mean, accel_n_);
            o.accel_z_min = az_min_;
            o.accel_z_max = az_max_;
            const double mx = ax_sum_ / accel_n_, my = ay_sum_ / accel_n_;
            o.accel_xy_avg[0] = static_cast<float>(mx);
            o.accel_xy_avg[1] = static_cast<float>(my);
            o.accel_xy_std[0] = stdev(ax_sq_, mx, accel_n_);
            o.accel_xy_std[1] = stdev(ay_sq_, my, accel_n_);
        }
        o.accel_n = sat8(accel_n_);
        *this = RawAccum();
        return o;
    }

private:
    static int16_t sat16(int32_t v) { return static_cast<int16_t>(v > 32767 ? 32767 : (v < -32768 ? -32768 : v)); }
    static uint8_t sat8(uint32_t v) { return static_cast<uint8_t>(v > 255 ? 255 : v); }
    static float stdev(double sum_sq, double mean, uint32_t n)
    { // population standard deviation from the sum of squares
        const double var = sum_sq / n - mean * mean;
        return static_cast<float>(std::sqrt(var > 0.0 ? var : 0.0));
    }

    int32_t dx_ = 0, dy_ = 0;
    uint32_t flow_n_ = 0, gyro_n_ = 0;
    uint8_t squal_ = 0;
    double gx_ = 0.0, gy_ = 0.0;
    uint32_t accel_n_ = 0;
    double az_sum_ = 0.0, az_sq_ = 0.0;
    double ax_sum_ = 0.0, ay_sum_ = 0.0, ax_sq_ = 0.0, ay_sq_ = 0.0;
    float az_min_ = 0.0f, az_max_ = 0.0f;
};

}  // namespace sfa
