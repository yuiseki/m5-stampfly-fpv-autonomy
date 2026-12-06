/* Host unit tests for sfa_link.h:  make -C protocol/test  (also prints golden frames for the Python tests) */
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../sfa_link.h"

static void test_sizes(void)
{
    assert(sizeof(SfaHeader) == 4);
    assert(sizeof(SfaVel) == 24);
    assert(sizeof(SfaAction) == 9);
    assert(sizeof(SfaPing) == 12);
    assert(sizeof(SfaPong) == 20);
    assert(sizeof(SfaAck) == 12);
    assert(sizeof(SfaBench) == 12);
    assert(sizeof(SfaStick) == 24);
    assert(sizeof(SfaTelem) <= SFA_MAX_FRAME);
    assert(sizeof(SfaBridge) <= SFA_MAX_FRAME);
}

static void test_crc_known_vector(void)
{
    assert(sfa_crc16((const uint8_t*)"123456789", 9) == 0x29B1);
}

static void test_check_accepts_sealed_and_rejects_corruption(void)
{
    SfaVel v;
    memset(&v, 0, sizeof v);
    sfa_header(&v.h, SFA_T_VEL);
    v.seq = 7;
    v.vx = 0.25f;
    sfa_seal(&v, sizeof v);
    assert(sfa_check(&v, sizeof v) == SFA_T_VEL);
    assert(sfa_check(&v, sizeof v - 1) == -1); /* wrong length */
    ((uint8_t*)&v)[8] ^= 0x01;
    assert(sfa_check(&v, sizeof v) == -1);     /* bit flip */
    uint8_t stock[14] = {0};
    assert(sfa_check(stock, sizeof stock) == -1); /* stock ControlPacket is never mistaken for ours */
}

static void test_text_frame(void)
{
    uint8_t buf[SFA_MAX_FRAME];
    SfaTextHead* t = (SfaTextHead*)buf;
    const char* line = "go 50 0 0 30";
    sfa_header(&t->h, SFA_T_TEXT);
    t->seq = 3;
    t->len = (uint8_t)strlen(line);
    memcpy(t->text, line, t->len);
    size_t n = sizeof(SfaHeader) + 3 + t->len + 2;
    sfa_seal(buf, n);
    assert(sfa_check(buf, n) == SFA_T_TEXT);
    t->len = SFA_TEXT_MAX + 1;
    assert(sfa_check(buf, n) == -1);
}

static void test_cobs_roundtrip(void)
{
    srand(1);
    uint8_t in[600], enc[700], dec[700];
    for (int trial = 0; trial < 2000; trial++) {
        size_t n = (size_t)(rand() % 600);
        for (size_t i = 0; i < n; i++) in[i] = (rand() % 4 == 0) ? 0 : (uint8_t)rand();
        if (trial % 7 == 0) memset(in, 0x11, n); /* long zero-free runs cross the 254 boundary */
        size_t e = sfa_cobs_encode(in, n, enc);
        for (size_t i = 0; i < e; i++) assert(enc[i] != 0);
        assert(e <= n + n / 254 + 1);
        size_t d = sfa_cobs_decode(enc, e, dec);
        assert(d == n && memcmp(in, dec, n) == 0);
    }
    uint8_t bad[3] = {5, 1, 2}; /* claims 4 data bytes but only 2 follow */
    assert(sfa_cobs_decode(bad, 3, dec) == 0);
}

static void golden(void)
{ /* one sealed frame per type, hex, for host/tests (Python must produce/parse the same bytes) */
    SfaVel v = {0};
    sfa_header(&v.h, SFA_T_VEL);
    v.seq = 513; v.vx = 0.5f; v.vy = -0.25f; v.vz = 0.125f; v.yaw_rate = -1.0f;
    sfa_seal(&v, sizeof v);
    SfaAction a = {0};
    sfa_header(&a.h, SFA_T_ACTION);
    a.seq = 2; a.action = SFA_ACT_LAND;
    sfa_seal(&a, sizeof a);
    SfaBench b = {0};
    sfa_header(&b.h, SFA_T_BENCH);
    b.seq = 7; b.motor = SFA_BENCH_ALL; b.duty_pct = 30; b.duration_ms = 20000;
    sfa_seal(&b, sizeof b);
    SfaStick k = {0};
    sfa_header(&k.h, SFA_T_STICK);
    k.seq = 11; k.throttle = 0.625f; k.roll = -0.25f; k.pitch = 0.5f; k.yaw = -0.125f;
    sfa_seal(&k, sizeof k);
    SfaTelem t = {0};
    sfa_header(&t.h, SFA_T_TELEM);
    t.seq = 9; t.t_us = 123456789u; t.state = 3; t.mode = 2; t.flags = SFA_TF_ARMED | SFA_TF_FLYING;
    t.battery_pct = 87; t.battery_mv = 4012; t.last_cmd_seq = 513; t.cmd_age_ms = 21;
    for (int i = 0; i < 3; i++) { t.pos[i] = 0.1f * (i + 1); t.vel[i] = -0.01f * (i + 1); t.att[i] = 0.02f * i;
        t.gyro[i] = 0.5f * i; t.accel[i] = (i == 2) ? -9.8f : 0.0f; }
    t.tof_bottom_mm = 512; t.motor[0] = 400; t.motor[1] = 410; t.motor[2] = 420; t.motor[3] = 430; t.rssi = -48;
    t.arm_block = 7; t.guid_mode = 1; t.ctrl_bits = 3; t.guid_alt_m = 0.5f; t.throttle_axis = -0.25f;
    t.thrust_n = 0.375f; t.ctrl_vz_up = 0.125f;
    t.flow_dx = -37; t.flow_dy = 12; t.flow_n = 2; t.flow_squal = 150;
    t.gyro_avg[0] = 0.25f; t.gyro_avg[1] = -0.5f; t.gyro_n = 8;
    t.accel_z_avg = -9.75f; t.accel_z_std = 1.5f; t.accel_z_min = -14.0f; t.accel_z_max = -6.5f; t.accel_n = 8;
    t.accel_bias_z = 0.125f;
    t.accel_xy_avg[0] = 0.25f; t.accel_xy_avg[1] = -0.75f; t.accel_xy_std[0] = 2.5f; t.accel_xy_std[1] = 1.25f;
    sfa_seal(&t, sizeof t);
    const struct { const char* name; const void* p; size_t n; } g[] = {
        {"vel", &v, sizeof v}, {"action", &a, sizeof a}, {"telem", &t, sizeof t}, {"bench", &b, sizeof b},
        {"stick", &k, sizeof k}};
    for (size_t k = 0; k < sizeof g / sizeof g[0]; k++) {
        printf("%s ", g[k].name);
        for (size_t i = 0; i < g[k].n; i++) printf("%02x", ((const uint8_t*)g[k].p)[i]);
        printf("\n");
    }
}

int main(int argc, char** argv)
{
    if (argc > 1 && strcmp(argv[1], "--golden") == 0) { golden(); return 0; }
    test_sizes();
    test_crc_known_vector();
    test_check_accepts_sealed_and_rejects_corruption();
    test_text_frame();
    test_cobs_roundtrip();
    printf("protocol tests OK (telem %zu bytes)\n", sizeof(SfaTelem));
    return 0;
}
