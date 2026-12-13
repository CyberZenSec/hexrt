#include "hexrt/sysmon.h"

#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

static std::atomic<bool> g_stop{false};

static void on_sig(int) {
    g_stop.store(true);
}

static void print_json(const hexrt_sysmon_t *ctx, const hexrt_sysmon_sample_t &s) {
    printf("{\"device\":\"%s\",\"cdsp_running\":%s,\"adsp_running\":%s,\"sysmon_active\":%s,"
           "\"npu_busy_pct\":%.2f,\"hvx_busy_pct\":%.2f,\"hmx_busy_pct\":%.2f,"
           "\"cdsp_clk_mhz\":%.1f,\"nsp_temp_c\":%.1f,\"gpu_temp_c\":%.1f,"
           "\"cpu_temp_c\":%.1f,\"battery_power_w\":%.3f,\"battery_status\":\"%s\","
           "\"battery_capacity\":%d}\n",
           hexrt_sysmon_device_name(ctx),
           s.cdsp_running ? "true" : "false",
           s.adsp_running ? "true" : "false",
           s.sysmon_active ? "true" : "false",
           s.npu_busy_pct, s.hvx_busy_pct, s.hmx_busy_pct,
           (double)s.cdsp_clk_khz / 1000.0,
           std::isnan(s.nsp_temp_c) ? -1.0 : (double)s.nsp_temp_c,
           std::isnan(s.gpu_temp_c) ? -1.0 : (double)s.gpu_temp_c,
           std::isnan(s.cpu_temp_c) ? -1.0 : (double)s.cpu_temp_c,
           std::isnan(s.battery_power_w) ? -1.0 : (double)s.battery_power_w,
           s.battery_status, s.battery_capacity);
    fflush(stdout);
}

static void print_human(const hexrt_sysmon_t *ctx, const hexrt_sysmon_sample_t &s, bool header) {
    if (header) {
        printf("Device: %s (CDSP=%s ADSP=%s SysMon=%s)\n",
               hexrt_sysmon_device_name(ctx),
               s.cdsp_running ? "ON" : "OFF",
               s.adsp_running ? "ON" : "OFF",
               s.sysmon_active ? "LIVE" : "SYSFS");
        printf("%-7s %-7s %-7s %-10s %-8s %-8s %-8s %-9s\n",
               "NPU%", "HVX%", "HMX%", "CLK(MHz)", "NSP(C)", "GPU(C)", "CPU(C)", "PWR(W)");
    }
    printf("%6.1f%% %6.1f%% %6.1f%% %10.1f %7.1fC %7.1fC %7.1fC %7.2fW\n",
           s.npu_busy_pct, s.hvx_busy_pct, s.hmx_busy_pct,
           (double)s.cdsp_clk_khz / 1000.0,
           std::isnan(s.nsp_temp_c) ? 0.0 : (double)s.nsp_temp_c,
           std::isnan(s.gpu_temp_c) ? 0.0 : (double)s.gpu_temp_c,
           std::isnan(s.cpu_temp_c) ? 0.0 : (double)s.cpu_temp_c,
           std::isnan(s.battery_power_w) ? 0.0 : (double)s.battery_power_w);
    fflush(stdout);
}

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [options] [-- <cmd args...>]\n"
            "  --once              Read one warmed sample and exit\n"
            "  --json              Emit JSON lines\n"
            "  --interval <ms>     Polling interval in ms (default: 500)\n"
            "  --count <n>         Stop after n samples (default: unlimited)\n"
            "  --bench -- <cmd>    Profile command and print NPU/power summary\n",
            prog);
}

int main(int argc, char **argv) {
    bool json = false;
    bool once = false;
    bool bench = false;
    int interval_ms = 500;
    int count = 0;
    int cmd_idx = -1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--json") == 0) {
            json = true;
        } else if (strcmp(argv[i], "--once") == 0) {
            once = true;
            count = 1;
        } else if (strcmp(argv[i], "--bench") == 0) {
            bench = true;
        } else if (strcmp(argv[i], "--interval") == 0 && i + 1 < argc) {
            interval_ms = atoi(argv[++i]);
            if (interval_ms < 50) interval_ms = 50;
        } else if (strcmp(argv[i], "--count") == 0 && i + 1 < argc) {
            count = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--") == 0) {
            cmd_idx = i + 1;
            break;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else {
            usage(argv[0]);
            return 2;
        }
    }

    signal(SIGINT, on_sig);
    signal(SIGTERM, on_sig);

    if (bench && cmd_idx > 0 && cmd_idx < argc) {
        if (interval_ms == 500) interval_ms = 100;
        /* Fork BEFORE opening FastRPC so the child never inherits our CDSP fd! */
        pid_t pid = fork();
        if (pid == 0) {
            execvp(argv[cmd_idx], &argv[cmd_idx]);
            perror("execvp");
            _exit(127);
        }
        hexrt_sysmon_t *ctx = hexrt_sysmon_open();
        if (!ctx) {
            fprintf(stderr, "hexstat: failed to initialize sysmon\n");
            waitpid(pid, nullptr, 0);
            return 1;
        }
        usleep(80000);
        double sum_npu = 0, max_npu = 0, sum_hvx = 0, max_hvx = 0, sum_hmx = 0, max_hmx = 0;
        double sum_w = 0, max_w = 0, max_nsp = 0;
        uint32_t max_clk = 0;
        int n = 0;
        int64_t t0 = 0, t1 = 0;
        int status = 0;
        while (waitpid(pid, &status, WNOHANG) == 0 && !g_stop.load()) {
            hexrt_sysmon_sample_t s{};
            hexrt_sysmon_read(ctx, &s);
            if (n == 0) t0 = s.timestamp_us;
            t1 = s.timestamp_us;
            sum_npu += s.npu_busy_pct; if (s.npu_busy_pct > max_npu) max_npu = s.npu_busy_pct;
            sum_hvx += s.hvx_busy_pct; if (s.hvx_busy_pct > max_hvx) max_hvx = s.hvx_busy_pct;
            sum_hmx += s.hmx_busy_pct; if (s.hmx_busy_pct > max_hmx) max_hmx = s.hmx_busy_pct;
            if (!std::isnan(s.battery_power_w)) {
                sum_w += s.battery_power_w;
                if (s.battery_power_w > max_w) max_w = s.battery_power_w;
            }
            if (!std::isnan(s.nsp_temp_c) && s.nsp_temp_c > max_nsp) max_nsp = s.nsp_temp_c;
            if (s.cdsp_clk_khz > max_clk) max_clk = s.cdsp_clk_khz;
            n++;
            usleep((useconds_t)interval_ms * 1000u);
        }
        waitpid(pid, &status, 0);
        double sec = (t1 > t0) ? (double)(t1 - t0) / 1e6 : 0.0;
        double avg_w = n > 0 ? sum_w / n : 0.0;
        double joules = avg_w * sec;
        if (json) {
            printf("{\"wall_s\":%.3f,\"samples\":%d,\"npu_avg_pct\":%.2f,\"npu_peak_pct\":%.2f,"
                   "\"hvx_avg_pct\":%.2f,\"hvx_peak_pct\":%.2f,\"hmx_avg_pct\":%.2f,\"hmx_peak_pct\":%.2f,"
                   "\"clk_peak_mhz\":%.1f,\"nsp_peak_c\":%.1f,\"power_avg_w\":%.3f,\"power_peak_w\":%.3f,"
                   "\"energy_j\":%.2f,\"exit_code\":%d}\n",
                   sec, n,
                   n ? sum_npu / n : 0.0, max_npu,
                   n ? sum_hvx / n : 0.0, max_hvx,
                   n ? sum_hmx / n : 0.0, max_hmx,
                   (double)max_clk / 1000.0, max_nsp, avg_w, max_w, joules,
                   WIFEXITED(status) ? WEXITSTATUS(status) : -1);
        } else {
            fprintf(stderr,
                    "\n[hexstat] wall=%.2fs | NPU avg=%.1f%% peak=%.1f%% | HVX avg=%.1f%% peak=%.1f%% | "
                    "HMX avg=%.1f%% peak=%.1f%% | clk=%.1f MHz | NSP peak=%.1fC | pwr avg=%.2fW peak=%.2fW (%.1f J)\n",
                    sec, n ? sum_npu / n : 0.0, max_npu,
                    n ? sum_hvx / n : 0.0, max_hvx,
                    n ? sum_hmx / n : 0.0, max_hmx,
                    (double)max_clk / 1000.0, max_nsp, avg_w, max_w, joules);
        }
        hexrt_sysmon_close(ctx);
        return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
    }

    hexrt_sysmon_t *ctx = hexrt_sysmon_open();
    if (!ctx) {
        fprintf(stderr, "hexstat: failed to initialize sysmon\n");
        return 1;
    }

    /* Wait a brief delta window after priming read so sample 1 reflects real window */
    usleep(once ? 120000 : 100000);

    int iter = 0;
    while (!g_stop.load()) {
        hexrt_sysmon_sample_t s{};
        hexrt_sysmon_read(ctx, &s);
        if (json) {
            print_json(ctx, s);
        } else {
            print_human(ctx, s, iter == 0);
        }
        iter++;
        if (count > 0 && iter >= count) break;
        usleep((useconds_t)interval_ms * 1000u);
    }

    hexrt_sysmon_close(ctx);
    return 0;
}
