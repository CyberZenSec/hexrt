#define _GNU_SOURCE
#include "hexrt/sysmon.h"

#include <ctype.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

/* Minimal FastRPC definitions so cdsp_sysmon has zero hard compile/link deps */
typedef uint64_t remote_handle64_t;
typedef struct {
    void  *pv;
    size_t nLen;
} remote_buf_t;

typedef union {
    remote_buf_t buf;
    uint32_t     h;
    uint64_t     h64;
    struct {
        int32_t  fd;
        uint32_t offset;
        uint32_t len;
    } dma;
} remote_arg_t;

#define HEX_REMOTE_SCALARS_MAKEX(nAttr, nMethod, nIn, nOut, noIn, noOut) \
    ((((uint32_t)(nAttr) & 0x7u) << 29) |                                \
     (((uint32_t)(nMethod) & 0x1fu) << 24) |                             \
     (((uint32_t)(nIn) & 0xffu) << 16) |                                 \
     (((uint32_t)(nOut) & 0xffu) << 8) |                                 \
     (((uint32_t)(noIn) & 0xfu) << 4) |                                  \
      ((uint32_t)(noOut) & 0xfu))

typedef int (*fn_remote_handle64_open)(const char *name, remote_handle64_t *ph);
typedef int (*fn_remote_handle64_invoke)(remote_handle64_t h, uint32_t sc, remote_arg_t *pra);
typedef int (*fn_remote_handle64_close)(remote_handle64_t h);

typedef union {
    uint32_t u;
    float    f;
} u32f_t;

#define MAX_ZONES 16
#define PATH_CAP  320

#define HEXRT_SYSMON_CACHE_MAGIC   0x4858534Du /* "HXSM" */
#define HEXRT_SYSMON_CACHE_VERSION 1u
#define HEXRT_SYSMON_CACHE_TTL_US  6000000LL   /* 6.0 s freshness window for followers */
#define HEXRT_SYSMON_RETRY_US      3000000LL   /* 3.0 s backoff after FastRPC open failure */

#define HEXRT_DODGE_READY_MS       1500
#define HEXRT_DODGE_HOLD_MS        2000
#define HEXRT_DODGE_REAP_MS        500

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
} hexrt_sysmon_cache_t;

struct hexrt_sysmon {
    void *dl_handle;
    fn_remote_handle64_open   rpc_open;
    fn_remote_handle64_invoke rpc_invoke;
    fn_remote_handle64_close  rpc_close;

    remote_handle64_t handle;
    bool              sysmon_inited;
    bool              primed;

    bool              use_cache;
    int               leader_lock_fd;
    int64_t           next_retry_us;
    int               consecutive_rpc_errs;
    char              lock_path[PATH_CAP];
    char              cache_path[PATH_CAP];

    char cdsp_state_path[PATH_CAP];
    char adsp_state_path[PATH_CAP];
    char nsp_temp_paths[8][PATH_CAP];
    int  nsp_sensor_count;
    char gpu_temp_paths[8][PATH_CAP];
    int  gpu_sensor_count;
    char cpu_temp_paths[MAX_ZONES][PATH_CAP];
    int  cpu_sensor_count;

    char bat_power_path[PATH_CAP];
    char bat_status_path[PATH_CAP];
    char bat_cap_path[PATH_CAP];
    char device_name[128];
};

static int64_t monotonic_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000LL + (int64_t)(ts.tv_nsec / 1000);
}

static bool read_line_trimmed(const char *path, char *buf, size_t len) {
    if (!path || !path[0]) return false;
    FILE *f = fopen(path, "r");
    if (!f) return false;
    bool ok = fgets(buf, (int)len, f) != NULL;
    fclose(f);
    if (!ok) return false;
    size_t n = strlen(buf);
    while (n > 0 && (buf[n - 1] == '\n' || buf[n - 1] == '\r' || isspace((unsigned char)buf[n - 1]))) {
        buf[--n] = '\0';
    }
    return true;
}

static bool read_int64_file(const char *path, int64_t *val) {
    char buf[64];
    if (!read_line_trimmed(path, buf, sizeof(buf))) return false;
    char *end = NULL;
    long long v = strtoll(buf, &end, 10);
    if (end == buf) return false;
    *val = (int64_t)v;
    return true;
}

static float clamp_pct(float v) {
    if (!isfinite(v) || v < 0.0f) return 0.0f;
    if (v > 100.0f) return 100.0f;
    return v;
}

static void poll_fd_bounded(int fd, int timeout_ms) {
    int64_t deadline = monotonic_us() + (int64_t)timeout_ms * 1000LL;
    for (;;) {
        int64_t rem_us = deadline - monotonic_us();
        if (rem_us <= 0) return;
        struct pollfd pfd = { .fd = fd, .events = POLLIN, .revents = 0 };
        int rc = poll(&pfd, 1, (int)((rem_us + 999LL) / 1000LL));
        if (rc < 0 && errno == EINTR) continue;
        if (rc > 0 && (pfd.revents & POLLIN)) {
            char sig = 0;
            ssize_t r = read(fd, &sig, 1);
            (void)r;
        }
        return;
    }
}

static void reap_child_bounded(pid_t pid, int timeout_ms) {
    if (pid <= 0) return;
    int64_t deadline = monotonic_us() + (int64_t)timeout_ms * 1000LL;
    for (;;) {
        pid_t w = waitpid(pid, NULL, WNOHANG);
        if (w == pid || (w < 0 && errno == ECHILD)) return;
        if (monotonic_us() >= deadline) break;
        usleep(10000);
    }
    (void)kill(pid, SIGKILL);
    int64_t kill_deadline = monotonic_us() + 500000LL;
    for (;;) {
        pid_t w = waitpid(pid, NULL, WNOHANG);
        if (w == pid || (w < 0 && errno == ECHILD)) return;
        if (monotonic_us() >= kill_deadline) return;
        usleep(10000);
    }
}

static void discover_sysfs(hexrt_sysmon_t *ctx) {
    /* Discover remoteproc cdsp / adsp */
    DIR *d = opendir("/sys/class/remoteproc");
    if (d) {
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strncmp(ent->d_name, "remoteproc", 10) != 0) continue;
            char name_path[PATH_CAP], name_val[64];
            snprintf(name_path, sizeof(name_path), "/sys/class/remoteproc/%s/name", ent->d_name);
            if (!read_line_trimmed(name_path, name_val, sizeof(name_val))) continue;
            if (strstr(name_val, "cdsp") != NULL) {
                snprintf(ctx->cdsp_state_path, sizeof(ctx->cdsp_state_path),
                         "/sys/class/remoteproc/%s/state", ent->d_name);
            } else if (strstr(name_val, "adsp") != NULL) {
                snprintf(ctx->adsp_state_path, sizeof(ctx->adsp_state_path),
                         "/sys/class/remoteproc/%s/state", ent->d_name);
            }
        }
        closedir(d);
    }

    /* Discover NSP, GPUSS, and CPU thermal zones */
    d = opendir("/sys/class/thermal");
    if (d) {
        struct dirent *ent;
        while ((ent = readdir(d)) != NULL) {
            if (strncmp(ent->d_name, "thermal_zone", 12) != 0) continue;
            char type_path[PATH_CAP], type_val[64];
            snprintf(type_path, sizeof(type_path), "/sys/class/thermal/%s/type", ent->d_name);
            if (!read_line_trimmed(type_path, type_val, sizeof(type_val))) continue;
            if ((strncmp(type_val, "nsp", 3) == 0 || strncmp(type_val, "npu", 3) == 0 ||
                 strncmp(type_val, "cdsp", 4) == 0) && ctx->nsp_sensor_count < 8) {
                snprintf(ctx->nsp_temp_paths[ctx->nsp_sensor_count++], PATH_CAP,
                         "/sys/class/thermal/%s/temp", ent->d_name);
            } else if ((strncmp(type_val, "gpuss", 5) == 0 || strncmp(type_val, "gpu", 3) == 0) &&
                       ctx->gpu_sensor_count < 8) {
                snprintf(ctx->gpu_temp_paths[ctx->gpu_sensor_count++], PATH_CAP,
                         "/sys/class/thermal/%s/temp", ent->d_name);
            } else if (strncmp(type_val, "cpu", 3) == 0 && ctx->cpu_sensor_count < MAX_ZONES) {
                snprintf(ctx->cpu_temp_paths[ctx->cpu_sensor_count++], PATH_CAP,
                         "/sys/class/thermal/%s/temp", ent->d_name);
            }
        }
        closedir(d);
    }

    /* Discover battery power supply (prefer qcom-battmgr-bat, fallback any BAT*) */
    if (access("/sys/class/power_supply/qcom-battmgr-bat/power_now", R_OK) == 0) {
        snprintf(ctx->bat_power_path, sizeof(ctx->bat_power_path),
                 "/sys/class/power_supply/qcom-battmgr-bat/power_now");
        snprintf(ctx->bat_status_path, sizeof(ctx->bat_status_path),
                 "/sys/class/power_supply/qcom-battmgr-bat/status");
        snprintf(ctx->bat_cap_path, sizeof(ctx->bat_cap_path),
                 "/sys/class/power_supply/qcom-battmgr-bat/capacity");
    } else {
        d = opendir("/sys/class/power_supply");
        if (d) {
            struct dirent *ent;
            while ((ent = readdir(d)) != NULL) {
                if (ent->d_name[0] == '.') continue;
                char p[PATH_CAP];
                snprintf(p, sizeof(p), "/sys/class/power_supply/%s/power_now", ent->d_name);
                if (access(p, R_OK) == 0) {
                    snprintf(ctx->bat_power_path, sizeof(ctx->bat_power_path), "%s", p);
                    snprintf(ctx->bat_status_path, sizeof(ctx->bat_status_path),
                             "/sys/class/power_supply/%s/status", ent->d_name);
                    snprintf(ctx->bat_cap_path, sizeof(ctx->bat_cap_path),
                             "/sys/class/power_supply/%s/capacity", ent->d_name);
                    break;
                }
            }
            closedir(d);
        }
    }

    /* Device / NPU friendly name */
    char dt_compat[512] = {0};
    FILE *f = fopen("/sys/firmware/devicetree/base/compatible", "rb");
    if (f) {
        size_t n = fread(dt_compat, 1, sizeof(dt_compat) - 1, f);
        fclose(f);
        for (size_t i = 0; i < n; i++) {
            if (dt_compat[i] == '\0') dt_compat[i] = ' ';
        }
    }
    char soc_id[64] = {0};
    char chip_id[64] = {0};
    char machine[64] = {0};
    read_line_trimmed("/sys/devices/soc0/soc_id", soc_id, sizeof(soc_id));
    read_line_trimmed("/sys/devices/soc0/chip_id", chip_id, sizeof(chip_id));
    read_line_trimmed("/sys/devices/soc0/machine", machine, sizeof(machine));
    if (strstr(dt_compat, "qcom,glymur") || strstr(dt_compat, "qcom,x2e") ||
        strstr(dt_compat, "qcom,x2p") || strcmp(soc_id, "662") == 0 ||
        strstr(machine, "X2E") || strstr(machine, "X2P") || strstr(machine, "Glymur")) {
        snprintf(ctx->device_name, sizeof(ctx->device_name), "Hexagon HTP v81 (80 TOPS)");
    } else if (strstr(dt_compat, "qcom,sm8750") || strcmp(soc_id, "618") == 0 ||
               strcmp(chip_id, "SM8750") == 0 || strcmp(chip_id, "SM8750P") == 0) {
        snprintf(ctx->device_name, sizeof(ctx->device_name), "Hexagon HTP v79");
    } else if (strstr(dt_compat, "qcom,sm8650") || strstr(dt_compat, "qcom,qcs8650") ||
               strcmp(soc_id, "557") == 0 || strcmp(soc_id, "640") == 0) {
        snprintf(ctx->device_name, sizeof(ctx->device_name), "Hexagon HTP v75");
    } else if (strstr(dt_compat, "x1p42100") || strstr(dt_compat, "x1e80100") ||
               strstr(dt_compat, "x1p") || strstr(dt_compat, "x1e") ||
               strstr(dt_compat, "hamoa") || strstr(dt_compat, "purwa") ||
               strcmp(soc_id, "603") == 0 || strcmp(soc_id, "605") == 0 ||
               strcmp(soc_id, "635") == 0 || strcmp(soc_id, "636") == 0 ||
               strcmp(soc_id, "643") == 0 || strcmp(soc_id, "647") == 0 ||
               strstr(machine, "X1E") || strstr(machine, "X1P") ||
               ctx->nsp_sensor_count >= 4) {
        snprintf(ctx->device_name, sizeof(ctx->device_name), "Hexagon HTP v73 (45 TOPS)");
    } else {
        snprintf(ctx->device_name, sizeof(ctx->device_name), "Qualcomm Hexagon NPU");
    }
}

static void ensure_dsp_lib_path(void) {
    static const char *const candidates[] = {
        "/usr/lib/dsp/cdsp",
        "/usr/share/qcom/dsp/cdsp",
        "/usr/lib/rfsa/adsp",
        "/dsp/cdsp"
    };
    static const char *const env_keys[] = { "ADSP_LIBRARY_PATH", "DSP_LIBRARY_PATH" };
    for (size_t k = 0; k < sizeof(env_keys) / sizeof(env_keys[0]); k++) {
        const char *cur = getenv(env_keys[k]);
        char merged[1024];
        size_t len = 0;
        bool changed = false;
        if (cur && cur[0]) {
            len = (size_t)snprintf(merged, sizeof(merged), "%s", cur);
            if (len >= sizeof(merged)) len = sizeof(merged) - 1;
        } else {
            merged[0] = '\0';
        }
        for (size_t i = 0; i < sizeof(candidates) / sizeof(candidates[0]); i++) {
            if (access(candidates[i], R_OK | X_OK) != 0) continue;
            if (strstr(merged, candidates[i]) != NULL) continue;
            int added = snprintf(merged + len, sizeof(merged) - len, "%s%s",
                                 len > 0 ? ";" : "", candidates[i]);
            if (added > 0 && len + (size_t)added < sizeof(merged)) {
                len += (size_t)added;
                changed = true;
            }
        }
        if (changed && len > 0) {
            setenv(env_keys[k], merged, 1);
        }
    }
}

static void init_cache_paths(hexrt_sysmon_t *ctx) {
    ctx->leader_lock_fd = -1;
    const char *no_cache = getenv("HEXRT_SYSMON_NO_CACHE");
    ctx->use_cache = !(no_cache && no_cache[0] && strcmp(no_cache, "0") != 0);
    if (!ctx->use_cache) return;

    const char *xdg = getenv("XDG_RUNTIME_DIR");
    if (xdg && xdg[0] == '/' && access(xdg, W_OK | X_OK) == 0) {
        snprintf(ctx->lock_path, sizeof(ctx->lock_path), "%s/hexrt-sysmon.lock", xdg);
        snprintf(ctx->cache_path, sizeof(ctx->cache_path), "%s/hexrt-sysmon.cache", xdg);
    } else {
        unsigned uid = (unsigned)getuid();
        snprintf(ctx->lock_path, sizeof(ctx->lock_path), "/tmp/hexrt-sysmon-%u.lock", uid);
        snprintf(ctx->cache_path, sizeof(ctx->cache_path), "/tmp/hexrt-sysmon-%u.cache", uid);
    }
}

static bool try_acquire_leader_lock(hexrt_sysmon_t *ctx) {
    if (!ctx->use_cache || !ctx->lock_path[0]) return true;
    if (ctx->leader_lock_fd >= 0) return true;

    int fd = open(ctx->lock_path, O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return false;

    if (flock(fd, LOCK_EX | LOCK_NB) == 0) {
        ctx->leader_lock_fd = fd;
        return true;
    }

    close(fd);
    return false;
}

static void release_leader_lock(hexrt_sysmon_t *ctx, bool unlink_cache) {
    if (unlink_cache && ctx->leader_lock_fd >= 0 && ctx->cache_path[0]) {
        unlink(ctx->cache_path);
    }
    if (ctx->leader_lock_fd >= 0) {
        flock(ctx->leader_lock_fd, LOCK_UN);
        close(ctx->leader_lock_fd);
        ctx->leader_lock_fd = -1;
    }
}

static void write_cache_sample(const hexrt_sysmon_t *ctx, const hexrt_sysmon_sample_t *s) {
    if (!ctx->use_cache || !ctx->cache_path[0]) return;

    hexrt_sysmon_cache_t c;
    memset(&c, 0, sizeof(c));
    c.magic        = HEXRT_SYSMON_CACHE_MAGIC;
    c.version      = HEXRT_SYSMON_CACHE_VERSION;
    c.timestamp_us = s->timestamp_us;
    c.leader_pid   = (int32_t)getpid();
    c.cdsp_clk_khz = s->cdsp_clk_khz;
    c.raw_metric2  = s->raw_metric2;
    c.npu_busy_pct = s->npu_busy_pct;
    c.hvx_busy_pct = s->hvx_busy_pct;
    c.hmx_busy_pct = s->hmx_busy_pct;

    char tmp[PATH_CAP + 32];
    snprintf(tmp, sizeof(tmp), "%s.%d.tmp", ctx->cache_path, (int)getpid());
    int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) return;
    ssize_t n = write(fd, &c, sizeof(c));
    close(fd);
    if (n == (ssize_t)sizeof(c)) {
        if (rename(tmp, ctx->cache_path) != 0) unlink(tmp);
    } else {
        unlink(tmp);
    }
}

static bool read_cache_sample(const hexrt_sysmon_t *ctx, int64_t now_us, hexrt_sysmon_cache_t *out_c) {
    if (!ctx->use_cache || !ctx->cache_path[0]) return false;

    int fd = open(ctx->cache_path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return false;
    hexrt_sysmon_cache_t c;
    ssize_t n = read(fd, &c, sizeof(c));
    close(fd);
    if (n != (ssize_t)sizeof(c)) return false;

    if (c.magic != HEXRT_SYSMON_CACHE_MAGIC || c.version != HEXRT_SYSMON_CACHE_VERSION) return false;
    if (now_us < c.timestamp_us || (now_us - c.timestamp_us) > HEXRT_SYSMON_CACHE_TTL_US) return false;
    if (c.leader_pid <= 0) return false;
    if (kill((pid_t)c.leader_pid, 0) != 0 && errno == ESRCH) return false;

    *out_c = c;
    return true;
}

static void close_fastrpc_session(hexrt_sysmon_t *ctx) {
    if (ctx->sysmon_inited && ctx->handle && ctx->rpc_invoke) {
        uint32_t in_deinit[1] = { 0 };
        remote_arg_t pra[1] = { { .buf = { in_deinit, sizeof(in_deinit) } } };
        (void)ctx->rpc_invoke(ctx->handle, HEX_REMOTE_SCALARS_MAKEX(0, 4, 1, 0, 0, 0), pra);
    }
    if (ctx->handle && ctx->rpc_close) {
        (void)ctx->rpc_close(ctx->handle);
    }
    ctx->handle = 0;
    ctx->sysmon_inited = false;
    ctx->primed = false;
    ctx->consecutive_rpc_errs = 0;
}

static bool init_fastrpc_sysmon(hexrt_sysmon_t *ctx) {
    if (access("/dev/fastrpc-cdsp", R_OK | W_OK) != 0) return false;
    ensure_dsp_lib_path();

    const char *uri = "file:///libsysmonquery_skel.so?sysmonquery_skel_handle_invoke&_modver=1.0&_dom=cdsp";

    /* Snapdragon X (X1P-42-100 / X1E80100) FastRPC context-bank quirk:
     * slot 0 has >=512MB contiguous IOVA, slot 1 has only 256MB, slots 2+ have >=1024MB.
     * If a long-lived monitor takes slot 0, the next LLM/NPU workload lands on slot 1 and
     * fails fastrpc_mmap(>256MB). Briefly holding slot 0 in a short-lived helper child
     * parks sysmonquery (which needs 0 DMA IOVA) onto slot 1 and frees slot 0 immediately.
     * Only fork before libcdsprpc.so has ever been loaded in this process. */
    int p2c[2] = { -1, -1 };
    int c2p[2] = { -1, -1 };
    pid_t dodge_pid = -1;
    if (!ctx->dl_handle && pipe(p2c) == 0) {
        if (pipe(c2p) == 0) {
            dodge_pid = fork();
            if (dodge_pid == 0) {
                signal(SIGPIPE, SIG_IGN);
                if (ctx->leader_lock_fd >= 0) close(ctx->leader_lock_fd);
                close(p2c[1]);
                close(c2p[0]);
                void *dl = dlopen("libcdsprpc.so.1", RTLD_LAZY | RTLD_LOCAL);
                if (!dl) dl = dlopen("libcdsprpc.so", RTLD_LAZY | RTLD_LOCAL);
                remote_handle64_t ch = 0;
                fn_remote_handle64_open c_open = NULL;
                fn_remote_handle64_close c_close = NULL;
                if (dl) {
                    void *so = dlsym(dl, "remote_handle64_open");
                    void *sc = dlsym(dl, "remote_handle64_close");
                    memcpy(&c_open, &so, sizeof(so));
                    memcpy(&c_close, &sc, sizeof(sc));
                    if (c_open) (void)c_open(uri, &ch);
                }
                char sig = 1;
                ssize_t w = write(c2p[1], &sig, 1);
                (void)w;
                /* Wait for parent to close p2c[1] (EOF/POLLHUP) or bounded hold timeout. */
                poll_fd_bounded(p2c[0], HEXRT_DODGE_HOLD_MS);
                close(p2c[0]);
                close(c2p[1]);
                if (ch && c_close) c_close(ch);
                if (dl) dlclose(dl);
                _exit(0);
            } else if (dodge_pid > 0) {
                close(p2c[0]); p2c[0] = -1;
                close(c2p[1]); c2p[1] = -1;
                poll_fd_bounded(c2p[0], HEXRT_DODGE_READY_MS);
            } else {
                close(p2c[0]); close(p2c[1]);
                close(c2p[0]); close(c2p[1]);
                p2c[0] = p2c[1] = c2p[0] = c2p[1] = -1;
            }
        } else {
            close(p2c[0]); close(p2c[1]);
            p2c[0] = p2c[1] = -1;
        }
    }

    if (!ctx->dl_handle) {
        ctx->dl_handle = dlopen("libcdsprpc.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (!ctx->dl_handle) ctx->dl_handle = dlopen("libcdsprpc.so", RTLD_LAZY | RTLD_LOCAL);
        if (ctx->dl_handle) {
            void *s_open   = dlsym(ctx->dl_handle, "remote_handle64_open");
            void *s_invoke = dlsym(ctx->dl_handle, "remote_handle64_invoke");
            void *s_close  = dlsym(ctx->dl_handle, "remote_handle64_close");
            memcpy(&ctx->rpc_open, &s_open, sizeof(s_open));
            memcpy(&ctx->rpc_invoke, &s_invoke, sizeof(s_invoke));
            memcpy(&ctx->rpc_close, &s_close, sizeof(s_close));
        }
    }

    bool opened = false;
    if (ctx->rpc_open && ctx->rpc_invoke && ctx->rpc_close) {
        if (ctx->rpc_open(uri, &ctx->handle) == 0) {
            opened = true;
        } else {
            ctx->handle = 0;
        }
    }

    if (p2c[1] >= 0) {
        close(p2c[1]);
        p2c[1] = -1;
    }
    if (c2p[0] >= 0) {
        close(c2p[0]);
        c2p[0] = -1;
    }
    if (dodge_pid > 0) {
        reap_child_bounded(dodge_pid, HEXRT_DODGE_REAP_MS);
    }

    /* When only 1 CDSP context bank is free, dodge_pid temporarily held it and caused
     * the parent open above to fail with 0x8000054d. Retry directly now that dodge_pid exited. */
    if (!opened && dodge_pid > 0 && ctx->rpc_open && ctx->rpc_invoke && ctx->rpc_close) {
        if (ctx->rpc_open(uri, &ctx->handle) == 0) {
            opened = true;
        } else {
            ctx->handle = 0;
        }
    }

    if (!opened) return false;

    uint32_t in_init[1] = { 0 };
    remote_arg_t pra_init[1] = { { .buf = { in_init, sizeof(in_init) } } };
    if (ctx->rpc_invoke(ctx->handle, HEX_REMOTE_SCALARS_MAKEX(0, 2, 1, 0, 0, 0), pra_init) != 0) {
        ctx->rpc_close(ctx->handle);
        ctx->handle = 0;
        return false;
    }

    ctx->sysmon_inited = true;
    ctx->consecutive_rpc_errs = 0;

    /* Perform one priming query so firmware initializes its delta window
     * (sample 0 always returns clk=1 and a stale startup utilization sentinel). */
    u32f_t prof[64];
    memset(prof, 0, sizeof(prof));
    uint32_t in_get[2] = { (uint32_t)sizeof(prof), 0u };
    uint32_t no_metrics = 0;
    remote_arg_t pra_get[3] = {
        { .buf = { in_get, sizeof(in_get) } },
        { .buf = { &no_metrics, sizeof(no_metrics) } },
        { .buf = { prof, sizeof(prof) } }
    };
    if (ctx->rpc_invoke(ctx->handle, HEX_REMOTE_SCALARS_MAKEX(0, 3, 1, 2, 0, 0), pra_get) == 0) {
        ctx->primed = true;
    }
    return true;
}

static bool try_become_leader(hexrt_sysmon_t *ctx) {
    if (!try_acquire_leader_lock(ctx)) return false;
    if (init_fastrpc_sysmon(ctx)) return true;

    release_leader_lock(ctx, false);
    ctx->next_retry_us = monotonic_us() + HEXRT_SYSMON_RETRY_US;
    return false;
}

hexrt_sysmon_t *hexrt_sysmon_open(void) {
    hexrt_sysmon_t *ctx = (hexrt_sysmon_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return NULL;
    discover_sysfs(ctx);
    init_cache_paths(ctx);
    try_become_leader(ctx);
    return ctx;
}

int hexrt_sysmon_read(hexrt_sysmon_t *ctx, hexrt_sysmon_sample_t *out) {
    if (!ctx || !out) return -EINVAL;
    memset(out, 0, sizeof(*out));
    out->timestamp_us = monotonic_us();
    out->nsp_temp_c = NAN;
    out->gpu_temp_c = NAN;
    out->cpu_temp_c = NAN;
    out->battery_power_w = NAN;
    out->battery_capacity = -1;

    char buf[64];
    if (read_line_trimmed(ctx->cdsp_state_path, buf, sizeof(buf))) {
        out->cdsp_running = (strcmp(buf, "running") == 0);
    }
    if (read_line_trimmed(ctx->adsp_state_path, buf, sizeof(buf))) {
        out->adsp_running = (strcmp(buf, "running") == 0);
    }

    /* NSP thermal sensors */
    float nsp_max = -1000.0f;
    out->nsp_sensor_count = ctx->nsp_sensor_count;
    for (int i = 0; i < ctx->nsp_sensor_count; i++) {
        int64_t mc = 0;
        if (read_int64_file(ctx->nsp_temp_paths[i], &mc)) {
            float c = (float)mc / 1000.0f;
            out->nsp_temps_c[i] = c;
            if (c > nsp_max) nsp_max = c;
        } else {
            out->nsp_temps_c[i] = NAN;
        }
    }
    if (nsp_max > -999.0f) out->nsp_temp_c = nsp_max;

    /* GPU thermal */
    float gpu_max = -1000.0f;
    for (int i = 0; i < ctx->gpu_sensor_count; i++) {
        int64_t mc = 0;
        if (read_int64_file(ctx->gpu_temp_paths[i], &mc)) {
            float c = (float)mc / 1000.0f;
            if (c > gpu_max) gpu_max = c;
        }
    }
    if (gpu_max > -999.0f) out->gpu_temp_c = gpu_max;

    /* CPU thermal */
    float cpu_max = -1000.0f;
    for (int i = 0; i < ctx->cpu_sensor_count; i++) {
        int64_t mc = 0;
        if (read_int64_file(ctx->cpu_temp_paths[i], &mc)) {
            float c = (float)mc / 1000.0f;
            if (c > cpu_max) cpu_max = c;
        }
    }
    if (cpu_max > -999.0f) out->cpu_temp_c = cpu_max;

    /* Battery power & capacity */
    int64_t uw = 0;
    if (read_int64_file(ctx->bat_power_path, &uw)) {
        out->battery_power_w = (float)llabs(uw) / 1e6f;
    }
    if (!read_line_trimmed(ctx->bat_status_path, out->battery_status, sizeof(out->battery_status))) {
        snprintf(out->battery_status, sizeof(out->battery_status), "Unknown");
    }
    int64_t cap = 0;
    if (read_int64_file(ctx->bat_cap_path, &cap)) {
        out->battery_capacity = (int)cap;
    }

    /* Live FastRPC sysmonquery telemetry (single leader publishes to shared cache;
     * followers read the fresh sample using 0 CDSP slots and promote if leader exits). */
    if (ctx->sysmon_inited && ctx->handle) {
        u32f_t prof[64];
        memset(prof, 0, sizeof(prof));
        uint32_t in_get[2] = { (uint32_t)sizeof(prof), 0u };
        uint32_t no_metrics = 0;
        remote_arg_t pra_get[3] = {
            { .buf = { in_get, sizeof(in_get) } },
            { .buf = { &no_metrics, sizeof(no_metrics) } },
            { .buf = { prof, sizeof(prof) } }
        };
        int rc = ctx->rpc_invoke(ctx->handle, HEX_REMOTE_SCALARS_MAKEX(0, 3, 1, 2, 0, 0), pra_get);
        if (rc == 0 && no_metrics >= 5) {
            ctx->consecutive_rpc_errs = 0;
            /* If clk <= 1, firmware hasn't completed first delta window yet; return 0% busy */
            if (prof[1].u <= 1u) {
                out->sysmon_active = true;
                out->npu_busy_pct  = 0.0f;
                out->hvx_busy_pct  = 0.0f;
                out->hmx_busy_pct  = 0.0f;
                out->cdsp_clk_khz  = 0u;
            } else {
                out->sysmon_active = true;
                out->npu_busy_pct  = clamp_pct(prof[0].f);
                out->cdsp_clk_khz  = prof[1].u;
                out->raw_metric2   = prof[2].u;
                out->hvx_busy_pct  = clamp_pct(prof[3].f);
                out->hmx_busy_pct  = clamp_pct(prof[4].f);
                write_cache_sample(ctx, out);
            }
        } else {
            ctx->consecutive_rpc_errs++;
            if (ctx->consecutive_rpc_errs >= 2) {
                /* CDSP or cdsprpcd likely reset; tear down so we reconnect cleanly. */
                close_fastrpc_session(ctx);
                release_leader_lock(ctx, true);
                ctx->next_retry_us = out->timestamp_us + HEXRT_SYSMON_RETRY_US;
            }
        }
    } else {
        hexrt_sysmon_cache_t cached;
        if (read_cache_sample(ctx, out->timestamp_us, &cached)) {
            out->sysmon_active = true;
            out->npu_busy_pct  = clamp_pct(cached.npu_busy_pct);
            out->hvx_busy_pct  = clamp_pct(cached.hvx_busy_pct);
            out->hmx_busy_pct  = clamp_pct(cached.hmx_busy_pct);
            out->cdsp_clk_khz  = cached.cdsp_clk_khz;
            out->raw_metric2   = cached.raw_metric2;
        } else if (out->timestamp_us >= ctx->next_retry_us) {
            if (try_become_leader(ctx)) {
                out->sysmon_active = true;
            }
        }
    }

    return 0;
}

const char *hexrt_sysmon_device_name(const hexrt_sysmon_t *ctx) {
    if (!ctx || !ctx->device_name[0]) return "Qualcomm Hexagon NPU";
    return ctx->device_name;
}

void hexrt_sysmon_close(hexrt_sysmon_t *ctx) {
    if (!ctx) return;
    close_fastrpc_session(ctx);
    release_leader_lock(ctx, true);
    if (ctx->dl_handle) {
        dlclose(ctx->dl_handle);
    }
    free(ctx);
}
