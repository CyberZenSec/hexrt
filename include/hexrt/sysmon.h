#ifndef HEXRT_SYSMON_H
#define HEXRT_SYSMON_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hexrt_sysmon hexrt_sysmon_t;

typedef struct hexrt_sysmon_sample {
    int64_t  timestamp_us;      /* monotonic clock in microseconds */
    bool     cdsp_running;      /* /sys/class/remoteproc/<cdsp>/state == "running" */
    bool     adsp_running;      /* /sys/class/remoteproc/<adsp>/state == "running" */
    bool     sysmon_active;     /* true when live FastRPC sysmonquery telemetry succeeded */

    float    npu_busy_pct;      /* Total Hexagon CDSP active utilization [0..100] */
    float    hvx_busy_pct;      /* Hexagon Vector eXtensions (HVX) utilization [0..100] */
    float    hmx_busy_pct;      /* Hexagon Matrix eXtensions (HMX) utilization [0..100] */
    uint32_t cdsp_clk_khz;      /* Current CDSP core clock in kHz */
    uint32_t raw_metric2;       /* Reserved / firmware metric[2] */

    float    nsp_temp_c;        /* Max NSP die temperature in deg C (NaN if unavailable) */
    float    nsp_temps_c[8];    /* Per-sensor NSP temperatures in deg C */
    int      nsp_sensor_count;  /* Number of populated entries in nsp_temps_c */

    float    gpu_temp_c;        /* Max Adreno GPUSS thermal sensor in deg C */
    float    cpu_temp_c;        /* Max Oryon CPU thermal sensor in deg C */
    float    battery_power_w;   /* System battery power in Watts (abs(power_now)/1e6) */
    char     battery_status[24];/* Charging / Discharging / Full / Not charging */
    int      battery_capacity;  /* Battery percentage [0..100], -1 if unavailable */
} hexrt_sysmon_sample_t;

/* Create and initialize a Hexagon CDSP sysmon handle.
 * Never returns NULL unless out of memory; if FastRPC sysmonquery is unavailable,
 * handle degrades gracefully to sysfs-only telemetry (remoteproc + thermals + power). */
hexrt_sysmon_t *hexrt_sysmon_open(void);

/* Sample live NPU/DSP telemetry. Returns 0 on success. */
int hexrt_sysmon_read(hexrt_sysmon_t *ctx, hexrt_sysmon_sample_t *out);

/* Returns static chip/NPU marketing name detected from device tree / sysfs. */
const char *hexrt_sysmon_device_name(const hexrt_sysmon_t *ctx);

/* Cleanly deinit sysmonquery, close FastRPC session, and free handle. */
void hexrt_sysmon_close(hexrt_sysmon_t *ctx);

#ifdef __cplusplus
}
#endif

#endif /* HEXRT_SYSMON_H */
