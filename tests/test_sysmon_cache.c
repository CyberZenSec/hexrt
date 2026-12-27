#define _GNU_SOURCE
#include "hexrt/sysmon.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* Must match src/sysmon/sysmon.c */
#define HEXRT_SYSMON_CACHE_MAGIC   0x4858534Du
#define HEXRT_SYSMON_CACHE_VERSION 1u

typedef struct {
    uint32_t magic;
    uint32_t version;
    int64_t  timestamp_us;
    int32_t  leader_pid;
    uint32_t cdsp_clk_khz;
    uint32_t raw_metric2;
    float    npu_busy_pct;
    float    hvx_busy_pct;
    float    hmx_busy_pct;
} test_cache_t;

static int64_t mono_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000LL + (int64_t)(ts.tv_nsec / 1000);
}

static int write_cache_file(const char *path, const test_cache_t *c) {
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    ssize_t n = write(fd, c, sizeof(*c));
    close(fd);
    return (n == (ssize_t)sizeof(*c)) ? 0 : -1;
}

int main(void) {
    char dir_tmpl[] = "/tmp/hexrt-sysmon-unit-XXXXXX";
    char *dir = mkdtemp(dir_tmpl);
    if (!dir) {
        perror("mkdtemp");
        return 1;
    }

    int failures = 0;
    char lock_path[320];
    char cache_path[320];
    snprintf(lock_path, sizeof(lock_path), "%s/hexrt-sysmon.lock", dir);
    snprintf(cache_path, sizeof(cache_path), "%s/hexrt-sysmon.cache", dir);

    setenv("XDG_RUNTIME_DIR", dir, 1);
    unsetenv("HEXRT_SYSMON_NO_CACHE");

    /* Hold the leader flock so hexrt_sysmon_open() runs in follower mode on every host (with or without CDSP). */
    int lfd = open(lock_path, O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (lfd < 0 || flock(lfd, LOCK_EX | LOCK_NB) != 0) {
        fprintf(stderr, "FAIL: unable to hold test leader lock\n");
        if (lfd >= 0) close(lfd);
        rmdir(dir);
        return 1;
    }

    hexrt_sysmon_t *ctx = hexrt_sysmon_open();
    if (!ctx) {
        fprintf(stderr, "FAIL: hexrt_sysmon_open returned NULL\n");
        failures++;
        goto cleanup;
    }

    /* 1. Fresh valid cache sample should be served to follower with clamped values. */
    test_cache_t c;
    memset(&c, 0, sizeof(c));
    c.magic        = HEXRT_SYSMON_CACHE_MAGIC;
    c.version      = HEXRT_SYSMON_CACHE_VERSION;
    c.timestamp_us = mono_us();
    c.leader_pid   = (int32_t)getpid();
    c.cdsp_clk_khz = 1305600u;
    c.raw_metric2  = 42u;
    c.npu_busy_pct = 67.5f;
    c.hvx_busy_pct = 125.0f; /* clamps to 100.0 */
    c.hmx_busy_pct = -5.0f;  /* clamps to 0.0 */

    if (write_cache_file(cache_path, &c) != 0) {
        fprintf(stderr, "FAIL: write_cache_file fresh\n");
        failures++;
        goto cleanup;
    }

    hexrt_sysmon_sample_t s;
    if (hexrt_sysmon_read(ctx, &s) != 0 || !s.sysmon_active ||
        fabsf(s.npu_busy_pct - 67.5f) > 0.01f ||
        fabsf(s.hvx_busy_pct - 100.0f) > 0.01f ||
        fabsf(s.hmx_busy_pct - 0.0f) > 0.01f ||
        s.cdsp_clk_khz != 1305600u ||
        s.raw_metric2 != 42u) {
        fprintf(stderr, "FAIL: fresh follower read mismatch (active=%d npu=%.1f hvx=%.1f hmx=%.1f clk=%u)\n",
                s.sysmon_active, s.npu_busy_pct, s.hvx_busy_pct, s.hmx_busy_pct, s.cdsp_clk_khz);
        failures++;
    }

    /* 2. Stale cache (>6s TTL) must be rejected. */
    c.timestamp_us = mono_us() - 10000000LL;
    write_cache_file(cache_path, &c);
    if (hexrt_sysmon_read(ctx, &s) != 0 || s.sysmon_active) {
        fprintf(stderr, "FAIL: stale cache was unexpectedly accepted\n");
        failures++;
    }

    /* 3. Bad magic must be rejected. */
    c.timestamp_us = mono_us();
    c.magic = 0xDEADBEEFu;
    write_cache_file(cache_path, &c);
    if (hexrt_sysmon_read(ctx, &s) != 0 || s.sysmon_active) {
        fprintf(stderr, "FAIL: corrupt magic cache was unexpectedly accepted\n");
        failures++;
    }

    /* 4. Dead/invalid leader PID must be rejected. */
    c.magic = HEXRT_SYSMON_CACHE_MAGIC;
    c.leader_pid = 0;
    write_cache_file(cache_path, &c);
    if (hexrt_sysmon_read(ctx, &s) != 0 || s.sysmon_active) {
        fprintf(stderr, "FAIL: invalid leader_pid=0 cache was unexpectedly accepted\n");
        failures++;
    }

    hexrt_sysmon_close(ctx);

cleanup:
    unlink(cache_path);
    flock(lfd, LOCK_UN);
    close(lfd);
    unlink(lock_path);
    rmdir(dir);

    if (failures == 0) {
        printf("[PASS] test_sysmon_cache: fresh hit, clamping, stale TTL, bad magic, invalid PID\n");
    }
    return failures ? 1 : 0;
}
