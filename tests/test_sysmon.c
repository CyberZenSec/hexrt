#include "hexrt/sysmon.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

/*
 * Exit-code contract for hexrt tests:
 *   0  = PASS
 *   77 = SKIP (missing hardware, missing skel, busy CDSP, missing model)
 *   1  = FAIL (real regression)
 * HEXRT_HIL_STRICT=1 turns every SKIP into a FAIL so HIL-only environments
 * can demand real hardware execution in CI.
 */
static int skip_or_fail(const char *why) {
    if (getenv("HEXRT_HIL_STRICT")) {
        fprintf(stderr, "FAIL: %s\n", why);
        return 1;
    }
    fprintf(stderr, "SKIP: %s\n", why);
    return 77;
}

static int pct_ok(float v) { return v >= 0.0f && v <= 100.0f; }

int main(void) {
    if (access("/dev/fastrpc-cdsp", F_OK) != 0)
        return skip_or_fail("/dev/fastrpc-cdsp missing (no CDSP device node)");

    hexrt_sysmon_t *ctx = hexrt_sysmon_open();
    if (ctx == NULL)
        return skip_or_fail("hexrt_sysmon_open() returned NULL (FastRPC sysmon init failed)");

    usleep(120000);

    hexrt_sysmon_sample_t s;
    int rc = hexrt_sysmon_read(ctx, &s);
    if (rc != 0) {
        hexrt_sysmon_close(ctx);
        return skip_or_fail("hexrt_sysmon_read() failed (FastRPC sysmonquery unavailable?)");
    }

    if (!s.cdsp_running) {
        hexrt_sysmon_close(ctx);
        return skip_or_fail("CDSP remoteproc not running");
    }
    if (!s.sysmon_active) {
        hexrt_sysmon_close(ctx);
        return skip_or_fail("sysmon telemetry inactive: CDSP busy? check fuser /dev/fastrpc-cdsp");
    }

    /* Sysmon is live: from here on, impossible values are real failures. */
    int bad = 0;
    if (!(s.cdsp_clk_khz > 100000u)) {
        fprintf(stderr, "FAIL: cdsp_clk_khz=%u (expected > 100000)\n", s.cdsp_clk_khz);
        bad = 1;
    }
    if (!pct_ok(s.npu_busy_pct)) {
        fprintf(stderr, "FAIL: npu_busy_pct=%.1f outside [0,100]\n", s.npu_busy_pct);
        bad = 1;
    }
    if (!pct_ok(s.hvx_busy_pct)) {
        fprintf(stderr, "FAIL: hvx_busy_pct=%.1f outside [0,100]\n", s.hvx_busy_pct);
        bad = 1;
    }
    if (!pct_ok(s.hmx_busy_pct)) {
        fprintf(stderr, "FAIL: hmx_busy_pct=%.1f outside [0,100]\n", s.hmx_busy_pct);
        bad = 1;
    }
    if (s.nsp_sensor_count < 1) {
        fprintf(stderr, "FAIL: nsp_sensor_count=%d (expected >= 1)\n", s.nsp_sensor_count);
        bad = 1;
    }
    if (isnan(s.nsp_temp_c) || !(s.nsp_temp_c > 10.0f) || !(s.nsp_temp_c < 120.0f)) {
        fprintf(stderr, "FAIL: nsp_temp_c=%.1f outside (10,120) C\n", s.nsp_temp_c);
        bad = 1;
    }

    if (!bad) {
        printf("[PASS] test_sysmon: %s | NPU=%.1f%% HVX=%.1f%% HMX=%.1f%% clk=%.1fMHz NSP=%.1fC PWR=%.2fW\n",
               hexrt_sysmon_device_name(ctx), s.npu_busy_pct, s.hvx_busy_pct, s.hmx_busy_pct,
               (double)s.cdsp_clk_khz / 1000.0, s.nsp_temp_c, s.battery_power_w);
    }

    hexrt_sysmon_close(ctx);
    return bad;
}
