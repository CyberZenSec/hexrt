// SPDX-License-Identifier: GPL-2.0
/*
 * hex_ebpf_sensor.c — Least-Privilege CO-RE eBPF + Live DNS + Inotify Sensor & Control Daemon
 *
 * Loads hex_sentinel_lsm.bpf.o (BPF_LSM exec/cred_open/persist_write/connect/ptrace/kmod +
 * tracepoint memfd_create + kprobe raw UDP/53 DNS), runs a companion `resolvectl monitor`
 * live DNS stream and a Linux `inotify` watcher for high-risk drop zones, broadcasts NDJSON
 * telemetry over /run/hex-sentinel/events.sock, and serves a SO_PEERCRED-authenticated
 * containment control API over /run/hex-sentinel/control.sock managing BPF `blocked_pids`.
 *
 * File watcher design note (inotify vs fanotify):
 *   We intentionally use Linux `inotify` on targeted drop zones ($HOME/Downloads, /tmp,
 *   /dev/shm, or --watch-dir overrides) rather than `fanotify` FAN_MARK_MOUNT. FAN_MARK_MOUNT
 *   requires CAP_SYS_ADMIN, intercepts every write across an entire mountpoint/btrfs subvolume
 *   (causing high desktop overhead and mount-namespace edge cases), whereas `inotify` monitors
 *   only the configured directories cleanly, handles unprivileged user directories gracefully,
 *   and skips missing paths and transient compiler files with near-zero CPU overhead.
 */
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <bpf/bpf.h>
#include <bpf/libbpf.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/inotify.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define DEFAULT_SOCK_DIR       "/run/hex-sentinel"
#define DEFAULT_SOCK_PATH      "/run/hex-sentinel/events.sock"
#define DEFAULT_CTRL_SOCK_PATH "/run/hex-sentinel/control.sock"
#define MAX_CLIENTS            16
#define MAX_BPF_LINKS          16
#define MAX_WATCH_DIRS         16
#define MAX_BLOCKED_PIDS       1024
#define MAX_BLOCKED_IPS        512
#define DEFAULT_BLOCK_TTL_S    900u
#define MAX_BLOCK_TTL_S        86400u

enum hex_event_kind {
    HEX_EVT_EXEC          = 1,
    HEX_EVT_CRED_OPEN     = 2,
    HEX_EVT_CONNECT       = 3,
    HEX_EVT_RAW_DNS       = 4,
    HEX_EVT_PTRACE        = 5,
    HEX_EVT_KMOD          = 6,
    HEX_EVT_MEMFD         = 7,
    HEX_EVT_PERSIST_WRITE = 8,
};

struct hex_sec_event {
    uint64_t ts_ns;
    uint32_t kind;
    uint32_t pid;
    uint32_t ppid;
    uint32_t uid;
    uint32_t target_pid;
    uint16_t dport;
    uint16_t family;
    uint32_t dst_ipv4;
    uint32_t _pad;
    uint8_t  dst_ipv6[16];
    char     comm[16];
    char     path[128];
};

_Static_assert(sizeof(struct hex_sec_event) == 200, "hex_sec_event ABI size mismatch");
_Static_assert(__builtin_offsetof(struct hex_sec_event, target_pid) == 24, "target_pid offset");
_Static_assert(__builtin_offsetof(struct hex_sec_event, comm) == 56, "comm offset");
_Static_assert(__builtin_offsetof(struct hex_sec_event, path) == 72, "path offset");

struct blocked_entry {
    uint32_t pid;
    uint64_t expire_mono_ns;
};

struct blocked_ip_entry {
    char     ip[INET6_ADDRSTRLEN];
    bool     is_v6;
    uint64_t expire_mono_ns;
};

struct watch_config {
    const char *dirs[MAX_WATCH_DIRS];
    size_t count;
};

enum ctrl_cmd_kind {
    CTRL_CMD_INVALID = 0,
    CTRL_CMD_BLOCK_PID,
    CTRL_CMD_UNBLOCK_PID,
    CTRL_CMD_LIST_BLOCKED,
    CTRL_CMD_BLOCK_IP,
    CTRL_CMD_UNBLOCK_IP,
    CTRL_CMD_LIST_BLOCKED_IPS,
};

struct ctrl_request {
    enum ctrl_cmd_kind cmd;
    uint32_t pid;
    uint32_t ttl_s;
    char     ip[INET6_ADDRSTRLEN];
    bool     has_pid;
    bool     has_ttl;
    bool     has_ip;
};

static volatile sig_atomic_t g_stop = 0;
static pthread_mutex_t g_clients_mu = PTHREAD_MUTEX_INITIALIZER;
static int g_clients[MAX_CLIENTS];
static uid_t g_allowed_uid = 1000;
static volatile sig_atomic_t g_resolvectl_pid = -1;

static pthread_mutex_t g_blocked_mu = PTHREAD_MUTEX_INITIALIZER;
static struct blocked_entry g_blocked_table[MAX_BLOCKED_PIDS];
static size_t g_blocked_count = 0;
static int g_blocked_map_fd = -1;

static pthread_mutex_t g_blocked_ip_mu = PTHREAD_MUTEX_INITIALIZER;
static struct blocked_ip_entry g_blocked_ip_table[MAX_BLOCKED_IPS];
static size_t g_blocked_ip_count = 0;
static bool g_nft_exec_enabled = false;

static void on_sig(int sig) {
    (void)sig;
    g_stop = 1;
    pid_t rpid = (pid_t)g_resolvectl_pid;
    if (rpid > 0) {
        kill(rpid, SIGTERM);
    }
}

static double now_epoch(void) {
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static uint64_t now_mono_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static size_t json_escape_n(const char *src, size_t src_max, char *dst, size_t dst_sz) {
    size_t out = 0;
    if (!src || dst_sz < 2) {
        if (dst_sz > 0) dst[0] = '\0';
        return 0;
    }
    for (size_t i = 0; i < src_max && src[i] && out + 6 < dst_sz; i++) {
        unsigned char c = (unsigned char)src[i];
        if (c == '"' || c == '\\') {
            dst[out++] = '\\';
            dst[out++] = (char)c;
        } else if (c == '\n') {
            dst[out++] = '\\'; dst[out++] = 'n';
        } else if (c == '\r') {
            dst[out++] = '\\'; dst[out++] = 'r';
        } else if (c == '\t') {
            dst[out++] = '\\'; dst[out++] = 't';
        } else if (c < 0x20 || c == 0x7f) {
            dst[out++] = ' ';
        } else {
            dst[out++] = (char)c;
        }
    }
    dst[out] = '\0';
    return out;
}

static void broadcast_line(const char *line, size_t len) {
    pthread_mutex_lock(&g_clients_mu);
    for (int i = 0; i < MAX_CLIENTS; i++) {
        int fd = g_clients[i];
        if (fd < 0) continue;
        ssize_t n = send(fd, line, len, MSG_DONTWAIT | MSG_NOSIGNAL);
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK) {
            close(fd);
            g_clients[i] = -1;
        }
    }
    pthread_mutex_unlock(&g_clients_mu);
}

static bool send_all(int fd, const char *buf, size_t len) {
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = send(fd, buf + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static bool peer_uid_allowed(int fd) {
    struct ucred cred;
    socklen_t clen = sizeof(cred);
    if (getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &cred, &clen) != 0) {
        return false;
    }
    return (cred.uid == 0 || cred.uid == g_allowed_uid);
}

static int create_unix_server(const char *sock_path) {
    if (!sock_path || !sock_path[0]) {
        errno = EINVAL;
        return -1;
    }
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlen(sock_path) >= sizeof(addr.sun_path)) {
        errno = ENAMETOOLONG;
        return -1;
    }
    memcpy(addr.sun_path, sock_path, strlen(sock_path) + 1);

    if (strncmp(sock_path, DEFAULT_SOCK_DIR "/", strlen(DEFAULT_SOCK_DIR) + 1) == 0) {
        mkdir(DEFAULT_SOCK_DIR, 0755);
    }
    unlink(sock_path);

    int srv = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (srv < 0) return -1;

    if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        int saved = errno;
        close(srv);
        errno = saved;
        return -1;
    }
    chmod(sock_path, 0666); /* Peer UID strictly enforced in accept() via SO_PEERCRED */
    if (listen(srv, 16) != 0) {
        int saved = errno;
        close(srv);
        unlink(sock_path);
        errno = saved;
        return -1;
    }
    return srv;
}

static void read_proc_str(uint32_t pid, const char *file, char *out, size_t out_sz) {
    if (!out || out_sz == 0) return;
    out[0] = '\0';
    if (pid == 0) return;
    char p[64];
    snprintf(p, sizeof(p), "/proc/%u/%s", pid, file);
    int fd = open(p, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return;
    ssize_t n = read(fd, out, out_sz - 1);
    close(fd);
    if (n <= 0) {
        out[0] = '\0';
        return;
    }
    out[n] = '\0';
    for (ssize_t i = 0; i < n; i++) {
        if (out[i] == '\0' || out[i] == '\n') out[i] = ' ';
    }
    while (n > 0 && out[n - 1] == ' ') out[--n] = '\0';
}

static uint32_t read_proc_ppid(uint32_t pid) {
    if (pid == 0) return 0;
    char p[64];
    snprintf(p, sizeof(p), "/proc/%u/status", pid);
    int fd = open(p, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    char buf[512];
    ssize_t n = read(fd, buf, sizeof(buf) - 1);
    close(fd);
    if (n <= 0) return 0;
    buf[n] = '\0';
    const char *line = buf;
    while (line && *line) {
        if (strncmp(line, "PPid:", 5) == 0) {
            const char *q = line + 5;
            while (*q == ' ' || *q == '\t') q++;
            unsigned long val = strtoul(q, NULL, 10);
            return (val > 0 && val <= UINT32_MAX) ? (uint32_t)val : 0;
        }
        const char *nl = strchr(line, '\n');
        if (!nl) break;
        line = nl + 1;
    }
    return 0;
}

static int handle_ebpf_event(void *ctx, void *data, size_t data_sz) {
    (void)ctx;
    if (data_sz < sizeof(struct hex_sec_event)) return 0;
    const struct hex_sec_event *e = (const struct hex_sec_event *)data;

    char comm_e[48], path_e[300], pcomm_raw[32], pcomm_e[64], cmd_raw[512], cmd_e[1024];
    char exe_link[256] = "";
    char ip_str[INET6_ADDRSTRLEN] = "";
    char out[1792];

    json_escape_n(e->comm, sizeof(e->comm), comm_e, sizeof(comm_e));
    json_escape_n(e->path, sizeof(e->path), path_e, sizeof(path_e));

    int n = 0;
    double ts = now_epoch();

    if (e->kind == HEX_EVT_EXEC) {
        read_proc_str(e->ppid, "comm", pcomm_raw, sizeof(pcomm_raw));
        read_proc_str(e->pid, "cmdline", cmd_raw, sizeof(cmd_raw));
        if (e->path[0] == '\0'
            || strcmp(e->path, "/proc/self/exe") == 0
            || strcmp(e->path, "/proc/thread-self/exe") == 0
            || strncmp(e->path, "/dev/fd/", 8) == 0
            || strncmp(e->path, "/proc/self/fd/", 14) == 0) {
            char exe_p[64];
            snprintf(exe_p, sizeof(exe_p), "/proc/%u/exe", e->pid);
            ssize_t rl = readlink(exe_p, exe_link, sizeof(exe_link) - 1);
            if (rl > 0) {
                exe_link[rl] = '\0';
                json_escape_n(exe_link, sizeof(exe_link), path_e, sizeof(path_e));
            }
        }
        json_escape_n(pcomm_raw, sizeof(pcomm_raw), pcomm_e, sizeof(pcomm_e));
        if (cmd_raw[0])
            json_escape_n(cmd_raw, sizeof(cmd_raw), cmd_e, sizeof(cmd_e));
        else if (exe_link[0])
            json_escape_n(exe_link, sizeof(exe_link), cmd_e, sizeof(cmd_e));
        else
            json_escape_n(e->path, sizeof(e->path), cmd_e, sizeof(cmd_e));
        n = snprintf(
            out, sizeof(out),
            "{\"kind\":\"exec\",\"ts\":%.3f,\"pid\":%u,\"ppid\":%u,\"uid\":%u,"
            "\"comm\":\"%s\",\"pcomm\":\"%s\",\"exe\":\"%s\",\"cmdline\":\"%s\"}\n",
            ts, e->pid, e->ppid, e->uid, comm_e, pcomm_e, path_e, cmd_e);
    } else if (e->kind == HEX_EVT_CRED_OPEN) {
        char exe_p[64], exe_e[512] = "";
        read_proc_str(e->ppid, "comm", pcomm_raw, sizeof(pcomm_raw));
        json_escape_n(pcomm_raw, sizeof(pcomm_raw), pcomm_e, sizeof(pcomm_e));
        snprintf(exe_p, sizeof(exe_p), "/proc/%u/exe", e->pid);
        ssize_t rl = readlink(exe_p, exe_link, sizeof(exe_link) - 1);
        if (rl > 0) {
            exe_link[rl] = '\0';
            json_escape_n(exe_link, sizeof(exe_link), exe_e, sizeof(exe_e));
        }
        n = snprintf(
            out, sizeof(out),
            "{\"kind\":\"cred_open\",\"ts\":%.3f,\"pid\":%u,\"ppid\":%u,\"uid\":%u,"
            "\"comm\":\"%s\",\"pcomm\":\"%s\",\"exe\":\"%s\",\"path\":\"%s\"}\n",
            ts, e->pid, e->ppid, e->uid, comm_e, pcomm_e, exe_e, path_e);
    } else if (e->kind == HEX_EVT_CONNECT || e->kind == HEX_EVT_RAW_DNS) {
        if (e->family == AF_INET) {
            inet_ntop(AF_INET, &e->dst_ipv4, ip_str, sizeof(ip_str));
        } else if (e->family == AF_INET6) {
            inet_ntop(AF_INET6, e->dst_ipv6, ip_str, sizeof(ip_str));
        }
        const char *kname = (e->kind == HEX_EVT_RAW_DNS) ? "dns_raw" : "connect";
        n = snprintf(
            out, sizeof(out),
            "{\"kind\":\"%s\",\"ts\":%.3f,\"pid\":%u,\"ppid\":%u,\"uid\":%u,"
            "\"comm\":\"%s\",\"dst_ip\":\"%s\",\"dport\":%u}\n",
            kname, ts, e->pid, e->ppid, e->uid, comm_e, ip_str, (unsigned)e->dport);
    } else if (e->kind == HEX_EVT_PTRACE) {
        char exe_p[64], exe_e[512] = "";
        read_proc_str(e->ppid, "comm", pcomm_raw, sizeof(pcomm_raw));
        json_escape_n(pcomm_raw, sizeof(pcomm_raw), pcomm_e, sizeof(pcomm_e));
        snprintf(exe_p, sizeof(exe_p), "/proc/%u/exe", e->pid);
        ssize_t rl = readlink(exe_p, exe_link, sizeof(exe_link) - 1);
        if (rl > 0) {
            exe_link[rl] = '\0';
            json_escape_n(exe_link, sizeof(exe_link), exe_e, sizeof(exe_e));
        }
        uint32_t target_ppid = read_proc_ppid(e->target_pid);
        n = snprintf(
            out, sizeof(out),
            "{\"kind\":\"ptrace\",\"ts\":%.3f,\"pid\":%u,\"ppid\":%u,\"uid\":%u,"
            "\"comm\":\"%s\",\"pcomm\":\"%s\",\"exe\":\"%s\",\"target_pid\":%u,\"target_ppid\":%u,\"target_comm\":\"%s\"}\n",
            ts, e->pid, e->ppid, e->uid, comm_e, pcomm_e, exe_e, e->target_pid, target_ppid, path_e);
    } else if (e->kind == HEX_EVT_KMOD) {
        n = snprintf(
            out, sizeof(out),
            "{\"kind\":\"kmod\",\"ts\":%.3f,\"pid\":%u,\"ppid\":%u,\"uid\":%u,"
            "\"comm\":\"%s\",\"module\":\"%s\"}\n",
            ts, e->pid, e->ppid, e->uid, comm_e, path_e);
    } else if (e->kind == HEX_EVT_MEMFD) {
        n = snprintf(
            out, sizeof(out),
            "{\"kind\":\"memfd\",\"ts\":%.3f,\"pid\":%u,\"ppid\":%u,\"uid\":%u,"
            "\"comm\":\"%s\",\"name\":\"%s\"}\n",
            ts, e->pid, e->ppid, e->uid, comm_e, path_e);
    } else if (e->kind == HEX_EVT_PERSIST_WRITE) {
        n = snprintf(
            out, sizeof(out),
            "{\"kind\":\"persist_write\",\"ts\":%.3f,\"pid\":%u,\"ppid\":%u,\"uid\":%u,"
            "\"comm\":\"%s\",\"path\":\"%s\"}\n",
            ts, e->pid, e->ppid, e->uid, comm_e, path_e);
    }

    if (n > 0 && (size_t)n < sizeof(out)) {
        broadcast_line(out, (size_t)n);
    }
    return 0;
}

/* ============================================================================
 * Blocked PID BPF Map State + TTL Expiration + Control JSON Protocol
 * ============================================================================ */

static void expire_blocked_pids_locked(uint64_t now_ns) {
    size_t i = 0;
    while (i < g_blocked_count) {
        if (now_ns >= g_blocked_table[i].expire_mono_ns) {
            uint32_t pid = g_blocked_table[i].pid;
            if (g_blocked_map_fd >= 0) {
                (void)bpf_map_delete_elem(g_blocked_map_fd, &pid);
            }
            g_blocked_table[i] = g_blocked_table[g_blocked_count - 1];
            g_blocked_count--;
        } else {
            i++;
        }
    }
}

static void expire_blocked_pids(void) {
    pthread_mutex_lock(&g_blocked_mu);
    if (g_blocked_count > 0) {
        expire_blocked_pids_locked(now_mono_ns());
    }
    pthread_mutex_unlock(&g_blocked_mu);
}

static void clear_all_blocked_pids(void) {
    pthread_mutex_lock(&g_blocked_mu);
    g_blocked_count = 0;
    if (g_blocked_map_fd >= 0) {
        uint32_t key = 0, next_key = 0;
        for (size_t iter = 0; iter < MAX_BLOCKED_PIDS + 64; iter++) {
            if (bpf_map_get_next_key(g_blocked_map_fd, NULL, &next_key) != 0) {
                break;
            }
            key = next_key;
            if (bpf_map_delete_elem(g_blocked_map_fd, &key) != 0) {
                break;
            }
        }
    }
    pthread_mutex_unlock(&g_blocked_mu);
}

static bool is_protected_dns_ip(const char *canon) {
    static const char *const k_dns[] = {
        "1.1.1.1", "1.0.0.1", "8.8.8.8", "8.8.4.4", "9.9.9.9",
        "149.112.112.112", "208.67.222.222", "208.67.220.220",
        "2606:4700:4700::1111", "2606:4700:4700::1001",
        "2001:4860:4860::8888", "2001:4860:4860::8844",
    };
    for (size_t i = 0; i < sizeof(k_dns) / sizeof(k_dns[0]); i++) {
        if (strcmp(canon, k_dns[i]) == 0) return true;
    }
    return false;
}

static bool validate_and_canon_ip(
    const char *raw,
    char *canon,
    size_t canon_sz,
    bool *is_v6,
    const char **err_reason
) {
    if (!raw || !raw[0] || !canon || canon_sz < INET6_ADDRSTRLEN) {
        if (err_reason) *err_reason = "invalid_ip";
        return false;
    }
    struct in_addr v4;
    if (inet_pton(AF_INET, raw, &v4) == 1) {
        uint32_t h = ntohl(v4.s_addr);
        uint8_t a = (uint8_t)((h >> 24) & 0xffu);
        uint8_t b = (uint8_t)((h >> 16) & 0xffu);
        if (a == 127) {
            if (err_reason) *err_reason = "protected_loopback_ip";
            return false;
        }
        if (a == 0 || a == 10 || (a == 172 && (b >= 16 && b <= 31)) ||
            (a == 192 && b == 168) || (a == 100 && (b >= 64 && b <= 127)) ||
            (a == 169 && b == 254) || a >= 224) {
            if (err_reason) *err_reason = "protected_private_or_special_ip";
            return false;
        }
        if (!inet_ntop(AF_INET, &v4, canon, (socklen_t)canon_sz)) {
            if (err_reason) *err_reason = "invalid_ip";
            return false;
        }
        if (is_protected_dns_ip(canon)) {
            if (err_reason) *err_reason = "protected_dns_resolver_ip";
            return false;
        }
        if (is_v6) *is_v6 = false;
        return true;
    }

    struct in6_addr v6;
    if (inet_pton(AF_INET6, raw, &v6) == 1) {
        if (IN6_IS_ADDR_LOOPBACK(&v6)) {
            if (err_reason) *err_reason = "protected_loopback_ip";
            return false;
        }
        if (IN6_IS_ADDR_UNSPECIFIED(&v6) || IN6_IS_ADDR_MULTICAST(&v6) ||
            IN6_IS_ADDR_LINKLOCAL(&v6) || IN6_IS_ADDR_SITELOCAL(&v6) ||
            IN6_IS_ADDR_V4MAPPED(&v6) || ((v6.s6_addr[0] & 0xfeu) == 0xfcu)) {
            if (err_reason) *err_reason = "protected_private_or_special_ip";
            return false;
        }
        if (!inet_ntop(AF_INET6, &v6, canon, (socklen_t)canon_sz)) {
            if (err_reason) *err_reason = "invalid_ip";
            return false;
        }
        if (is_protected_dns_ip(canon)) {
            if (err_reason) *err_reason = "protected_dns_resolver_ip";
            return false;
        }
        if (is_v6) *is_v6 = true;
        return true;
    }

    if (err_reason) *err_reason = "invalid_ip";
    return false;
}

static bool run_nft_argv(char *const argv[]) {
    if (!g_nft_exec_enabled) return true;
    pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
        int devnull = open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            dup2(devnull, STDIN_FILENO);
            dup2(devnull, STDOUT_FILENO);
            dup2(devnull, STDERR_FILENO);
            if (devnull > 2) close(devnull);
        }
        execv("/usr/bin/nft", argv);
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno == EINTR) continue;
        return false;
    }
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

static bool nft_add_blocked_ip(const char *canon, bool is_v6, uint32_t ttl_s) {
    char elem[128];
    snprintf(elem, sizeof(elem), "{ %s timeout %us }", canon, ttl_s);
    char *const argv[] = {
        "/usr/bin/nft", "add", "element", "inet", "hex_sentinel",
        is_v6 ? "blocked_v6" : "blocked_v4", elem, NULL
    };
    return run_nft_argv(argv);
}

static bool nft_delete_blocked_ip(const char *canon, bool is_v6) {
    char elem[96];
    snprintf(elem, sizeof(elem), "{ %s }", canon);
    char *const argv[] = {
        "/usr/bin/nft", "delete", "element", "inet", "hex_sentinel",
        is_v6 ? "blocked_v6" : "blocked_v4", elem, NULL
    };
    return run_nft_argv(argv);
}

static void expire_blocked_ips_locked(uint64_t now_ns) {
    size_t i = 0;
    while (i < g_blocked_ip_count) {
        if (g_blocked_ip_table[i].expire_mono_ns <= now_ns) {
            g_blocked_ip_table[i] = g_blocked_ip_table[g_blocked_ip_count - 1];
            g_blocked_ip_count--;
        } else {
            i++;
        }
    }
}

static void expire_blocked_ips(void) {
    pthread_mutex_lock(&g_blocked_ip_mu);
    if (g_blocked_ip_count > 0) {
        expire_blocked_ips_locked(now_mono_ns());
    }
    pthread_mutex_unlock(&g_blocked_ip_mu);
}

static const char *skip_ws(const char *p) {
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
    return p;
}

static const char *parse_json_string(const char *p, char *out, size_t out_sz) {
    if (*p != '"') return NULL;
    p++;
    size_t pos = 0;
    while (*p && *p != '"') {
        char c = *p++;
        if (c == '\\') {
            if (!*p) return NULL;
            char esc = *p++;
            switch (esc) {
                case '"':  c = '"';  break;
                case '\\': c = '\\'; break;
                case '/':  c = '/';  break;
                case 'n':  c = '\n'; break;
                case 'r':  c = '\r'; break;
                case 't':  c = '\t'; break;
                default:   return NULL;
            }
        } else if ((unsigned char)c < 0x20) {
            return NULL;
        }
        if (out && pos + 1 < out_sz) {
            out[pos++] = c;
        }
    }
    if (*p != '"') return NULL;
    if (out && out_sz > 0) out[pos] = '\0';
    return p + 1;
}

static const char *parse_json_u32(const char *p, uint32_t *out_val) {
    if (!isdigit((unsigned char)*p)) return NULL;
    uint64_t val = 0;
    while (isdigit((unsigned char)*p)) {
        val = val * 10u + (uint64_t)(*p - '0');
        if (val > UINT32_MAX) return NULL;
        p++;
    }
    if (*p == '.' || *p == 'e' || *p == 'E') return NULL;
    *out_val = (uint32_t)val;
    return p;
}

static const char *skip_json_scalar(const char *p) {
    if (*p == '"') {
        return parse_json_string(p, NULL, 0);
    }
    if (*p == '-' || isdigit((unsigned char)*p)) {
        if (*p == '-') p++;
        if (!isdigit((unsigned char)*p)) return NULL;
        while (isdigit((unsigned char)*p)) p++;
        if (*p == '.') {
            p++;
            if (!isdigit((unsigned char)*p)) return NULL;
            while (isdigit((unsigned char)*p)) p++;
        }
        return p;
    }
    if (strncmp(p, "true", 4) == 0) return p + 4;
    if (strncmp(p, "false", 5) == 0) return p + 5;
    if (strncmp(p, "null", 4) == 0) return p + 4;
    return NULL;
}

static bool parse_ctrl_json(const char *line, struct ctrl_request *req) {
    if (!line || !req) return false;
    memset(req, 0, sizeof(*req));

    const char *p = skip_ws(line);
    if (*p != '{') return false;
    p = skip_ws(p + 1);
    if (*p == '}') return false; /* empty object missing cmd */

    bool seen_cmd = false;
    while (*p) {
        char key[32];
        p = parse_json_string(p, key, sizeof(key));
        if (!p) return false;
        p = skip_ws(p);
        if (*p != ':') return false;
        p = skip_ws(p + 1);

        if (strcmp(key, "cmd") == 0) {
            char val[32];
            p = parse_json_string(p, val, sizeof(val));
            if (!p) return false;
            seen_cmd = true;
            if (strcmp(val, "block_pid") == 0) req->cmd = CTRL_CMD_BLOCK_PID;
            else if (strcmp(val, "unblock_pid") == 0) req->cmd = CTRL_CMD_UNBLOCK_PID;
            else if (strcmp(val, "list_blocked") == 0) req->cmd = CTRL_CMD_LIST_BLOCKED;
            else if (strcmp(val, "block_ip") == 0) req->cmd = CTRL_CMD_BLOCK_IP;
            else if (strcmp(val, "unblock_ip") == 0) req->cmd = CTRL_CMD_UNBLOCK_IP;
            else if (strcmp(val, "list_blocked_ips") == 0) req->cmd = CTRL_CMD_LIST_BLOCKED_IPS;
            else req->cmd = CTRL_CMD_INVALID;
        } else if (strcmp(key, "pid") == 0) {
            p = parse_json_u32(p, &req->pid);
            if (!p) return false;
            req->has_pid = true;
        } else if (strcmp(key, "ttl_s") == 0) {
            p = parse_json_u32(p, &req->ttl_s);
            if (!p) return false;
            req->has_ttl = true;
        } else if (strcmp(key, "ip") == 0) {
            p = parse_json_string(p, req->ip, sizeof(req->ip));
            if (!p) return false;
            req->has_ip = true;
        } else {
            p = skip_json_scalar(p);
            if (!p) return false;
        }

        p = skip_ws(p);
        if (*p == ',') {
            p = skip_ws(p + 1);
            if (*p == '}') return false; /* trailing comma */
            continue;
        }
        if (*p == '}') {
            p = skip_ws(p + 1);
            if (*p != '\0') return false;
            break;
        }
        return false;
    }

    if (!seen_cmd || req->cmd == CTRL_CMD_INVALID) return false;
    if (req->cmd == CTRL_CMD_BLOCK_PID) {
        if (!req->has_pid) return false;
        if (!req->has_ttl) req->ttl_s = DEFAULT_BLOCK_TTL_S;
    } else if (req->cmd == CTRL_CMD_UNBLOCK_PID) {
        if (!req->has_pid) return false;
    } else if (req->cmd == CTRL_CMD_BLOCK_IP) {
        if (!req->has_ip || !req->ip[0]) return false;
        if (!req->has_ttl) req->ttl_s = DEFAULT_BLOCK_TTL_S;
    } else if (req->cmd == CTRL_CMD_UNBLOCK_IP) {
        if (!req->has_ip || !req->ip[0]) return false;
    }
    return true;
}

static size_t handle_ctrl_command_at(const char *line, uint64_t now_ns, char *resp, size_t resp_sz) {
    struct ctrl_request req;
    if (!parse_ctrl_json(line, &req)) {
        int n = snprintf(resp, resp_sz, "{\"ok\":false,\"error\":\"invalid_command\"}\n");
        return (n > 0 && (size_t)n < resp_sz) ? (size_t)n : 0;
    }

    if (req.cmd == CTRL_CMD_BLOCK_PID) {
        if (req.pid <= 1 || req.pid == (uint32_t)getpid()) {
            int n = snprintf(resp, resp_sz, "{\"ok\":false,\"error\":\"invalid_pid\"}\n");
            return (n > 0 && (size_t)n < resp_sz) ? (size_t)n : 0;
        }
        if (req.ttl_s == 0) {
            int n = snprintf(resp, resp_sz, "{\"ok\":false,\"error\":\"invalid_ttl\"}\n");
            return (n > 0 && (size_t)n < resp_sz) ? (size_t)n : 0;
        }
        uint32_t ttl = (req.ttl_s > MAX_BLOCK_TTL_S) ? MAX_BLOCK_TTL_S : req.ttl_s;
        uint64_t exp_ns = now_ns + (uint64_t)ttl * 1000000000ULL;

        pthread_mutex_lock(&g_blocked_mu);
        expire_blocked_pids_locked(now_ns);

        ssize_t existing = -1;
        for (size_t i = 0; i < g_blocked_count; i++) {
            if (g_blocked_table[i].pid == req.pid) {
                existing = (ssize_t)i;
                break;
            }
        }
        if (existing < 0 && g_blocked_count >= MAX_BLOCKED_PIDS) {
            pthread_mutex_unlock(&g_blocked_mu);
            int n = snprintf(resp, resp_sz, "{\"ok\":false,\"error\":\"table_full\"}\n");
            return (n > 0 && (size_t)n < resp_sz) ? (size_t)n : 0;
        }

        if (g_blocked_map_fd >= 0) {
            uint8_t one = 1;
            if (bpf_map_update_elem(g_blocked_map_fd, &req.pid, &one, BPF_ANY) != 0) {
                pthread_mutex_unlock(&g_blocked_mu);
                int n = snprintf(resp, resp_sz, "{\"ok\":false,\"error\":\"bpf_map_update_failed\"}\n");
                return (n > 0 && (size_t)n < resp_sz) ? (size_t)n : 0;
            }
        }

        if (existing >= 0) {
            g_blocked_table[existing].expire_mono_ns = exp_ns;
        } else {
            g_blocked_table[g_blocked_count].pid = req.pid;
            g_blocked_table[g_blocked_count].expire_mono_ns = exp_ns;
            g_blocked_count++;
        }
        pthread_mutex_unlock(&g_blocked_mu);

        int n = snprintf(resp, resp_sz, "{\"ok\":true,\"pid\":%u,\"ttl_s\":%u}\n", req.pid, ttl);
        return (n > 0 && (size_t)n < resp_sz) ? (size_t)n : 0;
    }

    if (req.cmd == CTRL_CMD_UNBLOCK_PID) {
        if (req.pid == 0) {
            int n = snprintf(resp, resp_sz, "{\"ok\":false,\"error\":\"invalid_pid\"}\n");
            return (n > 0 && (size_t)n < resp_sz) ? (size_t)n : 0;
        }
        pthread_mutex_lock(&g_blocked_mu);
        if (g_blocked_map_fd >= 0) {
            (void)bpf_map_delete_elem(g_blocked_map_fd, &req.pid);
        }
        for (size_t i = 0; i < g_blocked_count; i++) {
            if (g_blocked_table[i].pid == req.pid) {
                g_blocked_table[i] = g_blocked_table[g_blocked_count - 1];
                g_blocked_count--;
                break;
            }
        }
        pthread_mutex_unlock(&g_blocked_mu);

        int n = snprintf(resp, resp_sz, "{\"ok\":true,\"pid\":%u}\n", req.pid);
        return (n > 0 && (size_t)n < resp_sz) ? (size_t)n : 0;
    }

    if (req.cmd == CTRL_CMD_BLOCK_IP) {
        if (req.ttl_s == 0) {
            int n = snprintf(resp, resp_sz, "{\"ok\":false,\"error\":\"invalid_ttl\"}\n");
            return (n > 0 && (size_t)n < resp_sz) ? (size_t)n : 0;
        }
        char canon[INET6_ADDRSTRLEN];
        bool is_v6 = false;
        const char *reason = "invalid_ip";
        if (!validate_and_canon_ip(req.ip, canon, sizeof(canon), &is_v6, &reason)) {
            int n = snprintf(resp, resp_sz, "{\"ok\":false,\"error\":\"%s\"}\n", reason);
            return (n > 0 && (size_t)n < resp_sz) ? (size_t)n : 0;
        }
        uint32_t ttl = (req.ttl_s > MAX_BLOCK_TTL_S) ? MAX_BLOCK_TTL_S : req.ttl_s;
        uint64_t exp_ns = now_ns + (uint64_t)ttl * 1000000000ULL;

        pthread_mutex_lock(&g_blocked_ip_mu);
        expire_blocked_ips_locked(now_ns);
        ssize_t existing = -1;
        for (size_t i = 0; i < g_blocked_ip_count; i++) {
            if (strcmp(g_blocked_ip_table[i].ip, canon) == 0) {
                existing = (ssize_t)i;
                break;
            }
        }
        if (existing < 0 && g_blocked_ip_count >= MAX_BLOCKED_IPS) {
            pthread_mutex_unlock(&g_blocked_ip_mu);
            int n = snprintf(resp, resp_sz, "{\"ok\":false,\"error\":\"table_full\"}\n");
            return (n > 0 && (size_t)n < resp_sz) ? (size_t)n : 0;
        }
        if (!nft_add_blocked_ip(canon, is_v6, ttl)) {
            pthread_mutex_unlock(&g_blocked_ip_mu);
            int n = snprintf(resp, resp_sz, "{\"ok\":false,\"error\":\"nft_add_failed\"}\n");
            return (n > 0 && (size_t)n < resp_sz) ? (size_t)n : 0;
        }
        if (existing >= 0) {
            g_blocked_ip_table[existing].expire_mono_ns = exp_ns;
        } else {
            snprintf(g_blocked_ip_table[g_blocked_ip_count].ip, sizeof(g_blocked_ip_table[0].ip), "%s", canon);
            g_blocked_ip_table[g_blocked_ip_count].is_v6 = is_v6;
            g_blocked_ip_table[g_blocked_ip_count].expire_mono_ns = exp_ns;
            g_blocked_ip_count++;
        }
        pthread_mutex_unlock(&g_blocked_ip_mu);

        int n = snprintf(resp, resp_sz,
                         "{\"ok\":true,\"ip\":\"%s\",\"ttl_s\":%u,\"set\":\"%s\"}\n",
                         canon, ttl, is_v6 ? "blocked_v6" : "blocked_v4");
        return (n > 0 && (size_t)n < resp_sz) ? (size_t)n : 0;
    }

    if (req.cmd == CTRL_CMD_UNBLOCK_IP) {
        char canon[INET6_ADDRSTRLEN];
        bool is_v6 = false;
        const char *reason = "invalid_ip";
        if (!validate_and_canon_ip(req.ip, canon, sizeof(canon), &is_v6, &reason)) {
            int n = snprintf(resp, resp_sz, "{\"ok\":false,\"error\":\"%s\"}\n", reason);
            return (n > 0 && (size_t)n < resp_sz) ? (size_t)n : 0;
        }
        pthread_mutex_lock(&g_blocked_ip_mu);
        (void)nft_delete_blocked_ip(canon, is_v6);
        for (size_t i = 0; i < g_blocked_ip_count; i++) {
            if (strcmp(g_blocked_ip_table[i].ip, canon) == 0) {
                g_blocked_ip_table[i] = g_blocked_ip_table[g_blocked_ip_count - 1];
                g_blocked_ip_count--;
                break;
            }
        }
        pthread_mutex_unlock(&g_blocked_ip_mu);

        int n = snprintf(resp, resp_sz,
                         "{\"ok\":true,\"ip\":\"%s\",\"set\":\"%s\"}\n",
                         canon, is_v6 ? "blocked_v6" : "blocked_v4");
        return (n > 0 && (size_t)n < resp_sz) ? (size_t)n : 0;
    }

    if (req.cmd == CTRL_CMD_LIST_BLOCKED_IPS) {
        pthread_mutex_lock(&g_blocked_ip_mu);
        expire_blocked_ips_locked(now_ns);
        size_t pos = 0;
        int n = snprintf(resp, resp_sz, "{\"ok\":true,\"ips\":[");
        if (n > 0 && (size_t)n < resp_sz) pos = (size_t)n;
        for (size_t i = 0; i < g_blocked_ip_count; i++) {
            if (pos + INET6_ADDRSTRLEN + 8 >= resp_sz) break;
            n = snprintf(resp + pos, resp_sz - pos, "%s\"%s\"", (i == 0 ? "" : ","), g_blocked_ip_table[i].ip);
            if (n <= 0 || pos + (size_t)n >= resp_sz) break;
            pos += (size_t)n;
        }
        pthread_mutex_unlock(&g_blocked_ip_mu);
        if (pos + 4 <= resp_sz) {
            n = snprintf(resp + pos, resp_sz - pos, "]}\n");
            if (n > 0 && pos + (size_t)n < resp_sz) pos += (size_t)n;
        }
        return pos;
    }

    /* CTRL_CMD_LIST_BLOCKED */
    pthread_mutex_lock(&g_blocked_mu);
    expire_blocked_pids_locked(now_ns);
    size_t pos = 0;
    int n = snprintf(resp, resp_sz, "{\"ok\":true,\"pids\":[");
    if (n > 0 && (size_t)n < resp_sz) pos = (size_t)n;

    for (size_t i = 0; i < g_blocked_count; i++) {
        if (pos + 16 >= resp_sz) break;
        n = snprintf(resp + pos, resp_sz - pos, "%s%u", (i == 0 ? "" : ","), g_blocked_table[i].pid);
        if (n <= 0 || pos + (size_t)n >= resp_sz) break;
        pos += (size_t)n;
    }
    pthread_mutex_unlock(&g_blocked_mu);

    if (pos + 4 <= resp_sz) {
        n = snprintf(resp + pos, resp_sz - pos, "]}\n");
        if (n > 0 && pos + (size_t)n < resp_sz) pos += (size_t)n;
    }
    return pos;
}

static void *control_thread_fn(void *arg) {
    int ctrl_srv = *(int *)arg;
    char *resp = malloc(16384);
    if (!resp) return NULL;

    while (!g_stop) {
        struct pollfd pfd = { .fd = ctrl_srv, .events = POLLIN };
        int rc = poll(&pfd, 1, 250);
        if (rc <= 0 || !(pfd.revents & POLLIN)) continue;

        int cfd = accept4(ctrl_srv, NULL, NULL, SOCK_CLOEXEC);
        if (cfd < 0) continue;

        if (!peer_uid_allowed(cfd)) {
            close(cfd);
            continue;
        }

        struct timeval tv = { .tv_sec = 1, .tv_usec = 0 };
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        char req[512];
        size_t rlen = 0;
        req[0] = '\0';
        while (rlen + 1 < sizeof(req)) {
            ssize_t n = recv(cfd, req + rlen, sizeof(req) - 1 - rlen, 0);
            if (n <= 0) break;
            rlen += (size_t)n;
            req[rlen] = '\0';
            char *nl = strchr(req, '\n');
            if (nl) {
                *nl = '\0';
                break;
            }
        }

        if (rlen > 0) {
            size_t out_len = handle_ctrl_command_at(req, now_mono_ns(), resp, 16384);
            if (out_len > 0) {
                (void)send_all(cfd, resp, out_len);
            }
        }
        close(cfd);
    }

    free(resp);
    return NULL;
}

/* ============================================================================
 * Event-Driven Linux inotify File Drop-Zone Watcher
 * ============================================================================ */

static bool ends_with(const char *s, const char *suffix) {
    size_t slen = strlen(s);
    size_t suflen = strlen(suffix);
    if (slen < suflen) return false;
    return memcmp(s + slen - suflen, suffix, suflen) == 0;
}

static bool is_transient_file(const char *dir, const char *name) {
    if (!name || !name[0]) return true;
    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) return true;
    if (ends_with(name, ".tmp")) return true;
    if (dir && strcmp(dir, "/tmp") == 0 && strncmp(name, "cc", 2) == 0) {
        if (ends_with(name, ".s") ||
            ends_with(name, ".o") ||
            ends_with(name, ".res") ||
            ends_with(name, ".ld") ||
            ends_with(name, ".le")) {
            return true;
        }
    }
    return false;
}

static void *file_watch_thread_fn(void *arg) {
    const struct watch_config *cfg = (const struct watch_config *)arg;
    if (!cfg || cfg->count == 0) return NULL;

    int ifd = inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
    if (ifd < 0) {
        fprintf(stderr, "[hex-ebpf-sensor] WARN: inotify_init1 failed (%s)\n", strerror(errno));
        return NULL;
    }

    int wds[MAX_WATCH_DIRS];
    const char *wd_dirs[MAX_WATCH_DIRS];
    size_t n_wds = 0;

    for (size_t i = 0; i < cfg->count && i < MAX_WATCH_DIRS; i++) {
        const char *dir = cfg->dirs[i];
        if (!dir || !dir[0]) continue;
        int wd = inotify_add_watch(ifd, dir, IN_CLOSE_WRITE | IN_MOVED_TO);
        if (wd < 0) {
            fprintf(stderr, "[hex-ebpf-sensor] INFO: skipping watch dir %s (%s)\n",
                    dir, strerror(errno));
            continue;
        }
        wds[n_wds] = wd;
        wd_dirs[n_wds] = dir;
        n_wds++;
        fprintf(stderr, "[hex-ebpf-sensor] Watching directory (inotify): %s\n", dir);
    }

    if (n_wds == 0) {
        close(ifd);
        return NULL;
    }

    char buf[4096] __attribute__((aligned(__alignof__(struct inotify_event))));
    char fullpath[512];
    char path_e[1040];
    char out[1280];

    while (!g_stop) {
        struct pollfd pfd = { .fd = ifd, .events = POLLIN };
        int rc = poll(&pfd, 1, 250);
        if (rc <= 0 || !(pfd.revents & POLLIN)) continue;

        for (;;) {
            ssize_t len = read(ifd, buf, sizeof(buf));
            if (len <= 0) break;

            const char *ptr = buf;
            const char *end = buf + len;
            while (ptr + sizeof(struct inotify_event) <= end) {
                const struct inotify_event *ev = (const struct inotify_event *)ptr;
                size_t step = sizeof(struct inotify_event) + ev->len;
                if (ptr + step > end) break;
                ptr += step;

                if (!(ev->mask & (IN_CLOSE_WRITE | IN_MOVED_TO))) continue;
                if (ev->mask & IN_ISDIR) continue;
                if (ev->len == 0 || !ev->name[0]) continue;

                const char *dir = NULL;
                for (size_t i = 0; i < n_wds; i++) {
                    if (wds[i] == ev->wd) {
                        dir = wd_dirs[i];
                        break;
                    }
                }
                if (!dir) continue;
                if (is_transient_file(dir, ev->name)) continue;

                size_t dlen = strlen(dir);
                bool trailing_slash = (dlen > 0 && dir[dlen - 1] == '/');
                int pn = snprintf(fullpath, sizeof(fullpath), "%s%s%s",
                                  dir, trailing_slash ? "" : "/", ev->name);
                if (pn <= 0 || (size_t)pn >= sizeof(fullpath)) continue;

                const char *mask_str = (ev->mask & IN_CLOSE_WRITE) ? "close_write" : "moved_to";
                json_escape_n(fullpath, sizeof(fullpath), path_e, sizeof(path_e));
                int n = snprintf(
                    out, sizeof(out),
                    "{\"kind\":\"file_event\",\"ts\":%.3f,\"path\":\"%s\",\"mask\":\"%s\"}\n",
                    now_epoch(), path_e, mask_str);
                if (n > 0 && (size_t)n < sizeof(out)) {
                    broadcast_line(out, (size_t)n);
                }
            }
        }
    }

    close(ifd);
    return NULL;
}

/* ============================================================================
 * Events Stream Accept Thread + Live systemd-resolved DNS Thread
 * ============================================================================ */

static void *accept_thread_fn(void *arg) {
    int srv = *(int *)arg;
    while (!g_stop) {
        struct pollfd pfd = { .fd = srv, .events = POLLIN };
        int rc = poll(&pfd, 1, 250);
        if (rc <= 0 || !(pfd.revents & POLLIN)) continue;

        int cfd = accept4(srv, NULL, NULL, SOCK_NONBLOCK | SOCK_CLOEXEC);
        if (cfd < 0) continue;

        /* Enforce peer UID check: only root or configured desktop user may subscribe */
        if (!peer_uid_allowed(cfd)) {
            close(cfd);
            continue;
        }

        pthread_mutex_lock(&g_clients_mu);
        bool placed = false;
        for (int i = 0; i < MAX_CLIENTS; i++) {
            if (g_clients[i] < 0) {
                g_clients[i] = cfd;
                placed = true;
                break;
            }
        }
        pthread_mutex_unlock(&g_clients_mu);
        if (!placed) close(cfd);
    }
    return NULL;
}

static void *dns_monitor_thread_fn(void *arg) {
    (void)arg;
    while (!g_stop) {
        int pipefd[2];
        if (pipe2(pipefd, O_CLOEXEC) != 0) {
            sleep(2);
            continue;
        }
        pid_t pid = fork();
        if (pid == 0) {
            dup2(pipefd[1], STDOUT_FILENO);
            int devnull = open("/dev/null", O_WRONLY);
            if (devnull >= 0) {
                dup2(devnull, STDERR_FILENO);
                close(devnull);
            }
            close(pipefd[0]);
            close(pipefd[1]);
            char *argv[] = { "/usr/bin/resolvectl", "monitor", "--json=short", "--no-ask-password", NULL };
            execv(argv[0], argv);
            _exit(127);
        }
        close(pipefd[1]);
        if (pid < 0) {
            close(pipefd[0]);
            sleep(2);
            continue;
        }
        g_resolvectl_pid = (sig_atomic_t)pid;
        FILE *fp = fdopen(pipefd[0], "r");
        if (fp) {
            char line[8192];
            char wrap[8704];
            while (!g_stop && fgets(line, sizeof(line), fp)) {
                size_t l = strlen(line);
                while (l > 0 && (line[l - 1] == '\n' || line[l - 1] == '\r')) line[--l] = '\0';
                if (l < 2 || line[0] != '{') continue;
                int n = snprintf(
                    wrap, sizeof(wrap),
                    "{\"kind\":\"dns_resolved\",\"ts\":%.3f,\"payload\":%s}\n",
                    now_epoch(), line);
                if (n > 0 && (size_t)n < sizeof(wrap)) {
                    broadcast_line(wrap, (size_t)n);
                }
            }
            fclose(fp);
        } else {
            close(pipefd[0]);
        }
        int st = 0;
        waitpid(pid, &st, 0);
        g_resolvectl_pid = -1;
        if (!g_stop) sleep(2);
    }
    return NULL;
}

static int libbpf_silent_print(enum libbpf_print_level level, const char *fmt, va_list args) {
    if (level == LIBBPF_DEBUG) return 0;
    return vfprintf(stderr, fmt, args);
}

/* ============================================================================
 * Host C Self-Test (--self-test): Persistence Matching, Control JSON,
 * Transient Filter, Live SO_PEERCRED Control Socket & Live inotify Watch
 * ============================================================================ */

#define ST_WRITE_FLAGS (1u | 2u | 0100u | 01000u | 02000u)

static bool st_eq_or_dash(const char *s, const char *lit) {
    if (!s || !lit) return false;
    size_t len = strlen(lit);
    return strncmp(s, lit, len) == 0 && (s[len] == '\0' || s[len] == '-');
}

static bool st_is_browser_root_dir(const char *d) {
    if (!d || !d[0]) return false;
    return st_eq_or_dash(d, "google-chrome") ||
           st_eq_or_dash(d, "chromium") ||
           st_eq_or_dash(d, "Brave-Browser") ||
           st_eq_or_dash(d, "vivaldi") ||
           st_eq_or_dash(d, "microsoft-edge") ||
           st_eq_or_dash(d, "opera") ||
           st_eq_or_dash(d, "thorium") ||
           strcmp(d, "ungoogled-chromium") == 0 ||
           strcmp(d, "iridium") == 0 ||
           strcmp(d, "helium") == 0;
}

static int classify_file_open_rule_ctx(
    const char *ggpname,
    const char *gpname,
    const char *pname,
    const char *fname,
    unsigned int f_flags
) {
    if (!fname || !fname[0]) return 0;
    bool is_write = (f_flags & ST_WRITE_FLAGS) != 0;

    bool is_firefox_cand =
        strcmp(fname, "cookies.sqlite") == 0 ||
        strcmp(fname, "logins.json") == 0;
    bool is_standalone =
        is_firefox_cand ||
        strcmp(fname, ".netrc") == 0 ||
        strcmp(fname, ".npmrc") == 0;
    bool is_etc_cand = !is_standalone && strcmp(fname, "shadow") == 0;
    bool is_ssh_cand = !is_standalone && !is_etc_cand && (
        strcmp(fname, "id_rsa") == 0 ||
        strcmp(fname, "id_ed25519") == 0 ||
        strcmp(fname, "id_ecdsa") == 0 ||
        strcmp(fname, "id_dsa") == 0);
    bool is_aws_cand = !is_standalone && !is_etc_cand && !is_ssh_cand &&
        strcmp(fname, "credentials") == 0;
    bool is_browser_cand = !is_standalone && !is_etc_cand && !is_ssh_cand && !is_aws_cand && (
        strcmp(fname, "Login Data") == 0 ||
        strcmp(fname, "Cookies") == 0);

    bool is_cred_cand = is_standalone || is_etc_cand || is_ssh_cand || is_aws_cand || is_browser_cand;
    if (!is_cred_cand && !is_write) return 0;

    bool is_persist = is_write && (
        strcmp(fname, "ld.so.preload") == 0 ||
        strcmp(fname, "authorized_keys") == 0 ||
        strcmp(fname, ".bashrc") == 0 ||
        strcmp(fname, ".zshrc") == 0 ||
        strcmp(fname, "crontab") == 0 ||
        strcmp(fname, "sudoers") == 0);

    if (!is_persist && is_write && pname && pname[0]) {
        if (strcmp(pname, "user") == 0 ||
            strcmp(pname, "autostart") == 0 ||
            strcmp(pname, "cron.d") == 0 ||
            strcmp(pname, "cron") == 0) {
            is_persist = true;
        }
    }

    bool is_browser_profile_parent = is_browser_cand && pname && (
        strcmp(pname, "Default") == 0 ||
        strncmp(pname, "Profile", 7) == 0);
    bool is_browser_net_parent = is_browser_cand && pname && strcmp(pname, "Network") == 0;

    bool is_cred = is_standalone;
    if (!is_cred && is_cred_cand && pname) {
        if (is_etc_cand && strcmp(pname, "etc") == 0) is_cred = true;
        else if (is_ssh_cand && strcmp(pname, ".ssh") == 0) is_cred = true;
        else if (is_aws_cand && strcmp(pname, ".aws") == 0) is_cred = true;
        else if (is_browser_profile_parent) {
            if ((gpname && gpname[0] && st_is_browser_root_dir(gpname)) ||
                (ggpname && strcmp(ggpname, ".config") == 0))
                is_cred = true;
        } else if (is_browser_net_parent) {
            bool gp_is_profile = gpname && (
                strcmp(gpname, "Default") == 0 ||
                strncmp(gpname, "Profile", 7) == 0);
            if ((gp_is_profile && ggpname && st_is_browser_root_dir(ggpname)) ||
                (gpname && st_is_browser_root_dir(gpname)) ||
                (ggpname && strcmp(ggpname, ".config") == 0))
                is_cred = true;
        }
    }

    if (is_persist) return HEX_EVT_PERSIST_WRITE;
    if (is_cred) return HEX_EVT_CRED_OPEN;
    return 0;
}

static int classify_file_open_rule(const char *pname, const char *fname, unsigned int f_flags) {
    return classify_file_open_rule_ctx(NULL, NULL, pname, fname, f_flags);
}

static bool ctrl_roundtrip(const char *sock_path, const char *req, char *resp, size_t resp_sz) {
    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return false;
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_path);
    if (connect(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(fd);
        return false;
    }
    if (!send_all(fd, req, strlen(req))) {
        close(fd);
        return false;
    }
    size_t got = 0;
    resp[0] = '\0';
    while (got + 1 < resp_sz) {
        ssize_t n = recv(fd, resp + got, resp_sz - 1 - got, 0);
        if (n <= 0) break;
        got += (size_t)n;
        resp[got] = '\0';
        if (strchr(resp, '\n')) break;
    }
    close(fd);
    return got > 0;
}

static int run_self_test(void) {
    int failures = 0;
#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "[SELF-TEST FAIL] %s\n", (msg)); \
        failures++; \
    } \
} while (0)

    /* 1. Persistence-write & cred-open classification matrix */
    CHECK(classify_file_open_rule("etc", "ld.so.preload", O_WRONLY) == HEX_EVT_PERSIST_WRITE, "write ld.so.preload");
    CHECK(classify_file_open_rule("etc", "ld.so.preload", O_RDONLY) == 0, "read ld.so.preload ignored");
    CHECK(classify_file_open_rule(".ssh", "authorized_keys", O_WRONLY | O_APPEND) == HEX_EVT_PERSIST_WRITE, "append authorized_keys");
    CHECK(classify_file_open_rule(".ssh", "authorized_keys", O_RDONLY) == 0, "read .ssh/authorized_keys ignored (public keys)");
    CHECK(classify_file_open_rule("tmp", "authorized_keys", O_RDONLY) == 0, "read tmp/authorized_keys ignored");
    CHECK(classify_file_open_rule("alice", ".bashrc", O_RDWR) == HEX_EVT_PERSIST_WRITE, "rw .bashrc");
    CHECK(classify_file_open_rule("alice", ".bashrc", O_RDONLY) == 0, "read .bashrc ignored");
    CHECK(classify_file_open_rule("alice", ".zshrc", O_CREAT) == HEX_EVT_PERSIST_WRITE, "creat .zshrc");
    CHECK(classify_file_open_rule("etc", "crontab", O_TRUNC) == HEX_EVT_PERSIST_WRITE, "trunc crontab");
    CHECK(classify_file_open_rule("etc", "sudoers", O_APPEND) == HEX_EVT_PERSIST_WRITE, "append sudoers");
    CHECK(classify_file_open_rule("user", "backdoor.service", O_WRONLY | O_CREAT) == HEX_EVT_PERSIST_WRITE, "systemd/user write");
    CHECK(classify_file_open_rule("user", "backdoor.service", O_RDONLY) == 0, "systemd/user read ignored");
    CHECK(classify_file_open_rule("autostart", "evil.desktop", O_WRONLY) == HEX_EVT_PERSIST_WRITE, "autostart write");
    CHECK(classify_file_open_rule("cron.d", "job", O_WRONLY) == HEX_EVT_PERSIST_WRITE, "cron.d write");
    CHECK(classify_file_open_rule("cron", "alice", O_RDWR) == HEX_EVT_PERSIST_WRITE, "cron write");
    CHECK(classify_file_open_rule("etc", "shadow", O_RDONLY) == HEX_EVT_CRED_OPEN, "read etc/shadow");
    CHECK(classify_file_open_rule("tmp", "shadow", O_RDONLY) == 0, "read tmp/shadow ignored");
    CHECK(classify_file_open_rule(".ssh", "id_ed25519", O_RDONLY) == HEX_EVT_CRED_OPEN, "read .ssh/id_ed25519");
    CHECK(classify_file_open_rule(".aws", "credentials", O_RDONLY) == HEX_EVT_CRED_OPEN, "read .aws/credentials");
    /* Browser vault rules with grandparent/great-grandparent context */
    CHECK(classify_file_open_rule_ctx(".config", "google-chrome", "Default", "Login Data", O_RDONLY) == HEX_EVT_CRED_OPEN,
          "read .config/google-chrome/Default/Login Data");
    CHECK(classify_file_open_rule_ctx(".config", "google-chrome", "Profile 1", "Cookies", O_RDONLY) == HEX_EVT_CRED_OPEN,
          "read .config/google-chrome/Profile 1/Cookies");
    CHECK(classify_file_open_rule_ctx("google-chrome", "Default", "Network", "Cookies", O_RDONLY) == HEX_EVT_CRED_OPEN,
          "read google-chrome/Default/Network/Cookies");
    CHECK(classify_file_open_rule_ctx("BraveSoftware", "Brave-Browser", "Default", "Cookies", O_RDONLY) == HEX_EVT_CRED_OPEN,
          "read BraveSoftware/Brave-Browser/Default/Cookies");
    CHECK(classify_file_open_rule_ctx("Brave-Browser", "Profile 2", "Network", "Cookies", O_RDONLY) == HEX_EVT_CRED_OPEN,
          "read Brave-Browser/Profile 2/Network/Cookies");
    CHECK(classify_file_open_rule_ctx(".config", "chromium", "Default", "Cookies", O_RDONLY) == HEX_EVT_CRED_OPEN,
          "read .config/chromium/Default/Cookies");
    CHECK(classify_file_open_rule_ctx("config", "google-chrome", "Default", "Cookies", O_RDONLY) == HEX_EVT_CRED_OPEN,
          "read Flatpak config/google-chrome/Default/Cookies");
    CHECK(classify_file_open_rule_ctx(".config", "vivaldi-snapshot", "Default", "Login Data", O_RDONLY) == HEX_EVT_CRED_OPEN,
          "read .config/vivaldi-snapshot/Default/Login Data");
    CHECK(classify_file_open_rule_ctx(".config", "microsoft-edge-beta", "Default", "Cookies", O_RDONLY) == HEX_EVT_CRED_OPEN,
          "read .config/microsoft-edge-beta/Default/Cookies");
    CHECK(classify_file_open_rule_ctx(".config", "discord", "Network", "Cookies", O_RDONLY) == HEX_EVT_CRED_OPEN,
          "read .config/discord/Network/Cookies");
    CHECK(classify_file_open_rule_ctx(".config", "t3code", "Default", "Cookies", O_RDONLY) == HEX_EVT_CRED_OPEN,
          "read .config/t3code/Default/Cookies");
    /* Synthetic/scratch/non-browser Cookies/Login Data MUST be ignored */
    CHECK(classify_file_open_rule_ctx("scratch", "bin_probe", "Default", "Cookies", O_RDONLY) == 0,
          "ignore scratch/bin_probe/Default/Cookies read");
    CHECK(classify_file_open_rule_ctx("scratch", "bin_probe", "Default", "Cookies", O_WRONLY | O_CREAT) == 0,
          "ignore scratch/bin_probe/Default/Cookies write");
    CHECK(classify_file_open_rule_ctx("bin_probe", "Default", "Network", "Cookies", O_RDONLY) == 0,
          "ignore bin_probe/Default/Network/Cookies");
    CHECK(classify_file_open_rule_ctx("tmp", "testdir", "Default", "Login Data", O_RDONLY) == 0,
          "ignore tmp/testdir/Default/Login Data");
    CHECK(classify_file_open_rule_ctx("Work", "myrepo", "Profile 1", "Cookies", O_RDONLY) == 0,
          "ignore Work/myrepo/Profile 1/Cookies");
    CHECK(classify_file_open_rule_ctx(".cache", "magenta-studio-chromium", "Default", "Cookies", O_RDONLY) == 0,
          "ignore .cache/magenta-studio-chromium/Default/Cookies");
    CHECK(classify_file_open_rule("Default", "Cookies", O_RDONLY) == 0,
          "ignore bare Default/Cookies without browser/config root");
    CHECK(classify_file_open_rule("anydir", "cookies.sqlite", O_RDONLY) == HEX_EVT_CRED_OPEN, "read cookies.sqlite");
    CHECK(classify_file_open_rule("tmp", "normal.txt", O_WRONLY | O_CREAT) == 0, "write tmp/normal.txt ignored");

    /* 2. Transient file filtering */
    CHECK(is_transient_file("/tmp", "ccAb12Cd.s"), "skip /tmp/cc*.s");
    CHECK(is_transient_file("/tmp", "ccAb12Cd.o"), "skip /tmp/cc*.o");
    CHECK(is_transient_file("/tmp", "ccAb12Cd.res"), "skip /tmp/cc*.res");
    CHECK(is_transient_file("/tmp", "ccAb12Cd.ld"), "skip /tmp/cc*.ld");
    CHECK(is_transient_file("/tmp", "ccAb12Cd.le"), "skip /tmp/cc*.le");
    CHECK(is_transient_file("/home/alice/Downloads", "download.tmp"), "skip *.tmp");
    CHECK(!is_transient_file("/tmp", "cc_payload.sh"), "do not skip /tmp/cc_payload.sh");
    CHECK(!is_transient_file("/home/alice/Downloads", "cc123.o"), "do not skip Downloads/cc*.o");
    CHECK(!is_transient_file("/dev/shm", "dropper.elf"), "do not skip /dev/shm/dropper.elf");

    /* 3. Control JSON parser + TTL auto-expiration */
    struct ctrl_request req;
    CHECK(parse_ctrl_json("{\"cmd\":\"block_pid\",\"pid\":12345,\"ttl_s\":900}", &req) &&
          req.cmd == CTRL_CMD_BLOCK_PID && req.pid == 12345 && req.ttl_s == 900, "parse block_pid");
    CHECK(parse_ctrl_json(" { \"ttl_s\" : 60 , \"pid\" : 42 , \"cmd\" : \"block_pid\" } \n", &req) &&
          req.cmd == CTRL_CMD_BLOCK_PID && req.pid == 42 && req.ttl_s == 60, "parse reordered block_pid");
    CHECK(parse_ctrl_json("{\"cmd\":\"block_pid\",\"pid\":999}", &req) &&
          req.cmd == CTRL_CMD_BLOCK_PID && req.pid == 999 && req.ttl_s == DEFAULT_BLOCK_TTL_S, "default ttl_s");
    CHECK(parse_ctrl_json("{\"cmd\":\"unblock_pid\",\"pid\":12345}", &req) &&
          req.cmd == CTRL_CMD_UNBLOCK_PID && req.pid == 12345, "parse unblock_pid");
    CHECK(parse_ctrl_json("{\"cmd\":\"list_blocked\"}", &req) &&
          req.cmd == CTRL_CMD_LIST_BLOCKED, "parse list_blocked");
    CHECK(!parse_ctrl_json("{\"cmd\":\"block_pid\",\"pid\":-5}", &req), "reject negative pid");
    CHECK(!parse_ctrl_json("{\"cmd\":\"block_pid\"}", &req), "reject missing pid");
    CHECK(!parse_ctrl_json("{\"cmd\":\"nope\"}", &req), "reject unknown cmd");
    CHECK(!parse_ctrl_json("{\"cmd\":\"list_blocked\"} trailing", &req), "reject trailing garbage");
    CHECK(!parse_ctrl_json("not json", &req), "reject invalid json");

    /* In-memory block/unblock/TTL expiry verification */
    char resp[512];
    g_blocked_map_fd = -1;
    clear_all_blocked_pids();
    uint64_t t0 = 1000000000000ULL;
    handle_ctrl_command_at("{\"cmd\":\"block_pid\",\"pid\":12345,\"ttl_s\":10}", t0, resp, sizeof(resp));
    CHECK(strcmp(resp, "{\"ok\":true,\"pid\":12345,\"ttl_s\":10}\n") == 0, "block_pid reply");
    handle_ctrl_command_at("{\"cmd\":\"block_pid\",\"pid\":1,\"ttl_s\":10}", t0, resp, sizeof(resp));
    CHECK(strstr(resp, "\"ok\":false") != NULL, "refuse PID 1");
    handle_ctrl_command_at("{\"cmd\":\"list_blocked\"}", t0 + 5000000000ULL, resp, sizeof(resp));
    CHECK(strcmp(resp, "{\"ok\":true,\"pids\":[12345]}\n") == 0, "list_blocked before expiry");
    handle_ctrl_command_at("{\"cmd\":\"list_blocked\"}", t0 + 11000000000ULL, resp, sizeof(resp));
    CHECK(strcmp(resp, "{\"ok\":true,\"pids\":[]}\n") == 0, "auto-expire after TTL");
    handle_ctrl_command_at("{\"cmd\":\"block_pid\",\"pid\":22222,\"ttl_s\":900}", t0, resp, sizeof(resp));
    handle_ctrl_command_at("{\"cmd\":\"unblock_pid\",\"pid\":22222}", t0, resp, sizeof(resp));
    CHECK(strcmp(resp, "{\"ok\":true,\"pid\":22222}\n") == 0, "unblock_pid reply");
    handle_ctrl_command_at("{\"cmd\":\"list_blocked\"}", t0, resp, sizeof(resp));
    CHECK(strcmp(resp, "{\"ok\":true,\"pids\":[]}\n") == 0, "list_blocked empty after unblock");

    /* 4. Live SO_PEERCRED control socket + live inotify watcher round-trip */
    for (int i = 0; i < MAX_CLIENTS; i++) g_clients[i] = -1;
    g_allowed_uid = geteuid();
    g_stop = 0;

    char ctrl_path[128], watch_dir[128];
    snprintf(ctrl_path, sizeof(ctrl_path), "/tmp/hex_ebpf_ctrl_test_%d.sock", (int)getpid());
    snprintf(watch_dir, sizeof(watch_dir), "/tmp/hex_ebpf_watch_test_%d", (int)getpid());
    mkdir(watch_dir, 0700);

    int sp[2] = { -1, -1 };
    CHECK(socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, sp) == 0, "socketpair");
    g_clients[0] = sp[0];

    int ctrl_srv = create_unix_server(ctrl_path);
    CHECK(ctrl_srv >= 0, "create temp control socket");

    struct watch_config wcfg = { .dirs = { watch_dir, "/tmp/hex_nonexistent_dir_xyz_999" }, .count = 2 };
    pthread_t th_ctrl, th_watch;
    bool c_ok = (ctrl_srv >= 0 && pthread_create(&th_ctrl, NULL, control_thread_fn, &ctrl_srv) == 0);
    bool w_ok = (pthread_create(&th_watch, NULL, file_watch_thread_fn, &wcfg) == 0);
    CHECK(c_ok && w_ok, "start self-test threads");

    if (c_ok) {
        CHECK(ctrl_roundtrip(ctrl_path, "{\"cmd\":\"block_pid\",\"pid\":54321,\"ttl_s\":300}\n", resp, sizeof(resp)) &&
              strcmp(resp, "{\"ok\":true,\"pid\":54321,\"ttl_s\":300}\n") == 0, "live control.sock block_pid");
        CHECK(ctrl_roundtrip(ctrl_path, "{\"cmd\":\"list_blocked\"}\n", resp, sizeof(resp)) &&
              strcmp(resp, "{\"ok\":true,\"pids\":[54321]}\n") == 0, "live control.sock list_blocked");
        CHECK(ctrl_roundtrip(ctrl_path, "{\"cmd\":\"unblock_pid\",\"pid\":54321}\n", resp, sizeof(resp)) &&
              strcmp(resp, "{\"ok\":true,\"pid\":54321}\n") == 0, "live control.sock unblock_pid");
    }

    if (w_ok && sp[1] >= 0) {
        usleep(100000); /* allow inotify_add_watch to register */
        char tmp_f[256], real_f[256], ext_f[256], moved_f[256];
        snprintf(tmp_f, sizeof(tmp_f), "%s/ignore.tmp", watch_dir);
        snprintf(real_f, sizeof(real_f), "%s/payload.bin", watch_dir);
        snprintf(ext_f, sizeof(ext_f), "/tmp/hex_ebpf_move_src_%d.bin", (int)getpid());
        snprintf(moved_f, sizeof(moved_f), "%s/moved_drop.bin", watch_dir);

        int f1 = open(tmp_f, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (f1 >= 0) { (void)write(f1, "x", 1); close(f1); }
        int f2 = open(real_f, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (f2 >= 0) { (void)write(f2, "ELF", 3); close(f2); }
        int f3 = open(ext_f, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (f3 >= 0) { (void)write(f3, "MOV", 3); close(f3); }
        (void)rename(ext_f, moved_f);

        char evt_buf[2048];
        size_t evt_len = 0;
        evt_buf[0] = '\0';
        for (int tries = 0; tries < 10; tries++) {
            struct pollfd pfd = { .fd = sp[1], .events = POLLIN };
            if (poll(&pfd, 1, 200) <= 0) break;
            ssize_t r = recv(sp[1], evt_buf + evt_len, sizeof(evt_buf) - 1 - evt_len, 0);
            if (r <= 0) break;
            evt_len += (size_t)r;
            evt_buf[evt_len] = '\0';
            if (strstr(evt_buf, "payload.bin") && strstr(evt_buf, "moved_drop.bin")) break;
        }
        CHECK(strstr(evt_buf, "\"kind\":\"file_event\"") != NULL &&
              strstr(evt_buf, "payload.bin") != NULL &&
              strstr(evt_buf, "\"mask\":\"close_write\"") != NULL &&
              strstr(evt_buf, "moved_drop.bin") != NULL &&
              strstr(evt_buf, "\"mask\":\"moved_to\"") != NULL &&
              strstr(evt_buf, "ignore.tmp") == NULL,
              "live inotify close_write + moved_to & *.tmp filter");

        unlink(tmp_f);
        unlink(real_f);
        unlink(ext_f);
        unlink(moved_f);

        /* 5. Direct handle_ebpf_event() NDJSON schema check for all 4 new event kinds */
        struct hex_sec_event ev;
        char ndjson[2048];
        memset(&ev, 0, sizeof(ev));
        ev.kind = HEX_EVT_PTRACE; ev.pid = 4001; ev.ppid = 4000; ev.uid = 1000; ev.target_pid = 90001;
        snprintf(ev.comm, sizeof(ev.comm), "injector");
        snprintf(ev.path, sizeof(ev.path), "ssh-agent");
        handle_ebpf_event(NULL, &ev, sizeof(ev));

        memset(&ev, 0, sizeof(ev));
        ev.kind = HEX_EVT_KMOD; ev.pid = 4002; ev.ppid = 1; ev.uid = 0;
        snprintf(ev.comm, sizeof(ev.comm), "insmod");
        snprintf(ev.path, sizeof(ev.path), "rootkit_mod");
        handle_ebpf_event(NULL, &ev, sizeof(ev));

        memset(&ev, 0, sizeof(ev));
        ev.kind = HEX_EVT_MEMFD; ev.pid = 4003; ev.ppid = 4000; ev.uid = 1000;
        snprintf(ev.comm, sizeof(ev.comm), "python3");
        snprintf(ev.path, sizeof(ev.path), "stage2");
        handle_ebpf_event(NULL, &ev, sizeof(ev));

        memset(&ev, 0, sizeof(ev));
        ev.kind = HEX_EVT_PERSIST_WRITE; ev.pid = 4004; ev.ppid = 4000; ev.uid = 1000;
        snprintf(ev.comm, sizeof(ev.comm), "bash");
        snprintf(ev.path, sizeof(ev.path), ".ssh/authorized_keys");
        handle_ebpf_event(NULL, &ev, sizeof(ev));

        memset(&ev, 0, sizeof(ev));
        ev.kind = HEX_EVT_CRED_OPEN; ev.pid = 4005; ev.ppid = 4000; ev.uid = 1000;
        snprintf(ev.comm, sizeof(ev.comm), "python3");
        snprintf(ev.path, sizeof(ev.path), ".config/google-chrome/Default/Cookies");
        handle_ebpf_event(NULL, &ev, sizeof(ev));

        ssize_t nread = recv(sp[1], ndjson, sizeof(ndjson) - 1, 0);
        if (nread < 0) nread = 0;
        ndjson[nread] = '\0';
        CHECK(strstr(ndjson, "\"kind\":\"ptrace\"") != NULL &&
              strstr(ndjson, "\"pcomm\":") != NULL &&
              strstr(ndjson, "\"exe\":") != NULL &&
              strstr(ndjson, "\"target_pid\":90001") != NULL &&
              strstr(ndjson, "\"target_ppid\":0") != NULL &&
              strstr(ndjson, "\"target_comm\":\"ssh-agent\"") != NULL,
              "emit ptrace NDJSON with exe/pcomm/target_ppid");
        CHECK(strstr(ndjson, "\"kind\":\"kmod\"") != NULL &&
              strstr(ndjson, "\"module\":\"rootkit_mod\"") != NULL,
              "emit kmod NDJSON");
        CHECK(strstr(ndjson, "\"kind\":\"memfd\"") != NULL &&
              strstr(ndjson, "\"name\":\"stage2\"") != NULL,
              "emit memfd NDJSON");
        CHECK(strstr(ndjson, "\"kind\":\"persist_write\"") != NULL &&
              strstr(ndjson, "\"path\":\".ssh/authorized_keys\"") != NULL,
              "emit persist_write NDJSON");
        CHECK(strstr(ndjson, "\"kind\":\"cred_open\"") != NULL &&
              strstr(ndjson, "\"path\":\".config/google-chrome/Default/Cookies\"") != NULL,
              "emit cred_open NDJSON with 4-component browser path");

        /* 5b. Live /proc/<self>/exe resolution for /proc/self/exe exec & ptrace events */
        char self_ndjson[2048];
        uint32_t self_pid = (uint32_t)getpid();
        uint32_t self_ppid = (uint32_t)getppid();
        memset(&ev, 0, sizeof(ev));
        ev.kind = HEX_EVT_EXEC; ev.pid = self_pid; ev.ppid = self_ppid; ev.uid = (uint32_t)getuid();
        snprintf(ev.comm, sizeof(ev.comm), "exe");
        snprintf(ev.path, sizeof(ev.path), "/proc/self/exe");
        handle_ebpf_event(NULL, &ev, sizeof(ev));

        memset(&ev, 0, sizeof(ev));
        ev.kind = HEX_EVT_PTRACE; ev.pid = self_pid; ev.ppid = self_ppid; ev.uid = (uint32_t)getuid();
        ev.target_pid = self_pid;
        snprintf(ev.comm, sizeof(ev.comm), "exe");
        snprintf(ev.path, sizeof(ev.path), "chromium");
        handle_ebpf_event(NULL, &ev, sizeof(ev));

        ssize_t sread = recv(sp[1], self_ndjson, sizeof(self_ndjson) - 1, 0);
        if (sread < 0) sread = 0;
        self_ndjson[sread] = '\0';
        char expected_ppid_tok[64];
        snprintf(expected_ppid_tok, sizeof(expected_ppid_tok), "\"target_ppid\":%u", self_ppid);
        CHECK(strstr(self_ndjson, "\"kind\":\"exec\"") != NULL &&
              strstr(self_ndjson, "\"exe\":\"/proc/self/exe\"") == NULL &&
              strstr(self_ndjson, "hex-ebpf-sensor") != NULL &&
              strstr(self_ndjson, "\"kind\":\"ptrace\"") != NULL &&
              strstr(self_ndjson, expected_ppid_tok) != NULL,
              "resolve /proc/self/exe on exec & live exe/target_ppid on ptrace");

        /* 6. nftables IP block/unblock/list validation + protected IP rejections */
        g_nft_exec_enabled = false;
        char ip_resp[1024];
        uint64_t t0_ip = 1000000000000ULL;
        handle_ctrl_command_at("{\"cmd\":\"block_ip\",\"ip\":\"127.0.0.1\",\"ttl_s\":60}", t0_ip, ip_resp, sizeof(ip_resp));
        CHECK(strstr(ip_resp, "protected_loopback_ip") != NULL, "reject loopback 127.0.0.1");
        handle_ctrl_command_at("{\"cmd\":\"block_ip\",\"ip\":\"192.168.1.1\",\"ttl_s\":60}", t0_ip, ip_resp, sizeof(ip_resp));
        CHECK(strstr(ip_resp, "protected_private_or_special_ip") != NULL, "reject RFC1918 192.168.1.1");
        handle_ctrl_command_at("{\"cmd\":\"block_ip\",\"ip\":\"100.64.0.5\",\"ttl_s\":60}", t0_ip, ip_resp, sizeof(ip_resp));
        CHECK(strstr(ip_resp, "protected_private_or_special_ip") != NULL, "reject Tailscale CGNAT 100.64.0.5");
        handle_ctrl_command_at("{\"cmd\":\"block_ip\",\"ip\":\"1.1.1.1\",\"ttl_s\":60}", t0_ip, ip_resp, sizeof(ip_resp));
        CHECK(strstr(ip_resp, "protected_dns_resolver_ip") != NULL, "reject resolver 1.1.1.1");
        handle_ctrl_command_at("{\"cmd\":\"block_ip\",\"ip\":\"198.51.100.88; rm -rf /\",\"ttl_s\":60}", t0_ip, ip_resp, sizeof(ip_resp));
        CHECK(strstr(ip_resp, "invalid_ip") != NULL, "reject shell injection in IP");
        handle_ctrl_command_at("{\"cmd\":\"block_ip\",\"ip\":\"198.51.100.88\",\"ttl_s\":30}", t0_ip, ip_resp, sizeof(ip_resp));
        CHECK(strstr(ip_resp, "\"ok\":true") != NULL && strstr(ip_resp, "\"blocked_v4\"") != NULL, "block public IPv4");
        handle_ctrl_command_at("{\"cmd\":\"list_blocked_ips\"}", t0_ip + 5000000000ULL, ip_resp, sizeof(ip_resp));
        CHECK(strstr(ip_resp, "198.51.100.88") != NULL, "list_blocked_ips includes active IP");
        handle_ctrl_command_at("{\"cmd\":\"list_blocked_ips\"}", t0_ip + 35000000000ULL, ip_resp, sizeof(ip_resp));
        CHECK(strstr(ip_resp, "198.51.100.88") == NULL, "list_blocked_ips expires IP after TTL");
        handle_ctrl_command_at("{\"cmd\":\"block_ip\",\"ip\":\"198.51.100.89\",\"ttl_s\":60}", t0_ip, ip_resp, sizeof(ip_resp));
        handle_ctrl_command_at("{\"cmd\":\"unblock_ip\",\"ip\":\"198.51.100.89\"}", t0_ip, ip_resp, sizeof(ip_resp));
        CHECK(strstr(ip_resp, "\"ok\":true") != NULL, "unblock public IPv4");
    }

    g_stop = 1;
    if (c_ok) pthread_join(th_ctrl, NULL);
    if (w_ok) pthread_join(th_watch, NULL);
    if (ctrl_srv >= 0) { close(ctrl_srv); unlink(ctrl_path); }
    if (sp[0] >= 0) close(sp[0]);
    if (sp[1] >= 0) close(sp[1]);
    g_clients[0] = -1;
    rmdir(watch_dir);

    if (failures == 0) {
        printf("[hex-ebpf-sensor] SELF-TEST PASS (all persistence, transient, JSON, TTL, SO_PEERCRED & inotify checks OK)\n");
        return 0;
    }
    fprintf(stderr, "[hex-ebpf-sensor] SELF-TEST FAILED (%d failures)\n", failures);
    return 1;
#undef CHECK
}

int main(int argc, char **argv) {
    const char *bpf_obj_path = "build/hex_sentinel_lsm.bpf.o";
    const char *sock_path = DEFAULT_SOCK_PATH;
    const char *ctrl_sock_path = DEFAULT_CTRL_SOCK_PATH;
    struct watch_config watch_cfg;
    memset(&watch_cfg, 0, sizeof(watch_cfg));

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--self-test") == 0) {
            return run_self_test();
        } else if (strcmp(argv[i], "--bpf") == 0 && i + 1 < argc) {
            bpf_obj_path = argv[++i];
        } else if (strcmp(argv[i], "--sock") == 0 && i + 1 < argc) {
            sock_path = argv[++i];
        } else if (strcmp(argv[i], "--ctrl-sock") == 0 && i + 1 < argc) {
            ctrl_sock_path = argv[++i];
        } else if (strcmp(argv[i], "--uid") == 0 && i + 1 < argc) {
            g_allowed_uid = (uid_t)strtoul(argv[++i], NULL, 10);
        } else if (strcmp(argv[i], "--watch-dir") == 0 && i + 1 < argc) {
            if (watch_cfg.count < MAX_WATCH_DIRS) {
                watch_cfg.dirs[watch_cfg.count++] = argv[++i];
            } else {
                i++;
            }
        }
    }

    if (watch_cfg.count == 0) {
        const char *env_home = getenv("HOME");
        static char dl_dir[512];
        if (env_home && env_home[0]) { snprintf(dl_dir, sizeof(dl_dir), "%s/Downloads", env_home); watch_cfg.dirs[watch_cfg.count++] = dl_dir; }
        watch_cfg.dirs[watch_cfg.count++] = "/tmp";
        watch_cfg.dirs[watch_cfg.count++] = "/dev/shm";
    }

    for (int i = 0; i < MAX_CLIENTS; i++) g_clients[i] = -1;

    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_sig;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT, &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);
    signal(SIGPIPE, SIG_IGN);
    libbpf_set_print(libbpf_silent_print);

    /* Create telemetry and control Unix socket servers */
    int srv = -1, ctrl_srv = -1;
    bool srv_bound = false, ctrl_bound = false;
    int exit_rc = 1;
    struct bpf_object *obj = NULL;
    struct bpf_link *links[MAX_BPF_LINKS] = {};
    int n_links = 0;
    struct ring_buffer *rb = NULL;
    pthread_t th_acc, th_dns, th_watch, th_ctrl;
    bool acc_started = false, dns_started = false, watch_started = false, ctrl_started = false;

    srv = create_unix_server(sock_path);
    if (srv < 0) {
        perror("create_unix_server(events)");
        goto cleanup;
    }
    srv_bound = true;

    ctrl_srv = create_unix_server(ctrl_sock_path);
    if (ctrl_srv < 0) {
        perror("create_unix_server(control)");
        goto cleanup;
    }
    ctrl_bound = true;

    /* Open, load & attach CO-RE eBPF programs */
    obj = bpf_object__open_file(bpf_obj_path, NULL);
    if (!obj) {
        fprintf(stderr, "[hex-ebpf-sensor] Failed to open BPF object: %s (%s)\n",
                bpf_obj_path, strerror(errno));
        goto cleanup;
    }
    if (bpf_object__load(obj) != 0) {
        fprintf(stderr, "[hex-ebpf-sensor] Failed to load BPF object (need CAP_BPF + CAP_SYS_ADMIN/root)\n");
        goto cleanup;
    }

    struct bpf_program *prog;
    bpf_object__for_each_program(prog, obj) {
        struct bpf_link *lnk = bpf_program__attach(prog);
        if (!lnk) {
            fprintf(stderr, "[hex-ebpf-sensor] WARN: attach failed for %s (%s)\n",
                    bpf_program__name(prog), strerror(errno));
            continue;
        }
        fprintf(stderr, "[hex-ebpf-sensor] Attached kernel hook: %s (%s)\n",
                bpf_program__name(prog), bpf_program__section_name(prog));
        if (n_links < MAX_BPF_LINKS)
            links[n_links++] = lnk;
        else
            bpf_link__destroy(lnk);
    }

    int rb_fd = bpf_object__find_map_fd_by_name(obj, "events");
    if (rb_fd < 0) {
        fprintf(stderr, "[hex-ebpf-sensor] Missing 'events' ringbuf map\n");
        goto cleanup;
    }
    g_blocked_map_fd = bpf_object__find_map_fd_by_name(obj, "blocked_pids");
    if (g_blocked_map_fd < 0) {
        fprintf(stderr, "[hex-ebpf-sensor] Missing 'blocked_pids' map\n");
        goto cleanup;
    }

    rb = ring_buffer__new(rb_fd, handle_ebpf_event, NULL, NULL);
    if (!rb) {
        fprintf(stderr, "[hex-ebpf-sensor] ring_buffer__new failed\n");
        goto cleanup;
    }

    if (pthread_create(&th_acc, NULL, accept_thread_fn, &srv) == 0)
        acc_started = true;
    if (pthread_create(&th_dns, NULL, dns_monitor_thread_fn, NULL) == 0)
        dns_started = true;
    if (pthread_create(&th_watch, NULL, file_watch_thread_fn, &watch_cfg) == 0)
        watch_started = true;
    if (pthread_create(&th_ctrl, NULL, control_thread_fn, &ctrl_srv) == 0)
        ctrl_started = true;

    fprintf(stderr,
            "[hex-ebpf-sensor] LIVE: %d eBPF hooks + DNS + inotify -> %s | ctrl=%s (uid=%u)\n",
            n_links, sock_path, ctrl_sock_path, (unsigned)g_allowed_uid);

    g_nft_exec_enabled = true;
    exit_rc = 0;
    while (!g_stop) {
        int err = ring_buffer__poll(rb, 100);
        if (err < 0 && err != -EINTR) break;
        expire_blocked_pids();
        expire_blocked_ips();
    }

cleanup:
    g_stop = 1;
    {
        pid_t rpid = (pid_t)g_resolvectl_pid;
        if (rpid > 0) kill(rpid, SIGTERM);
    }
    if (acc_started) pthread_join(th_acc, NULL);
    if (dns_started) pthread_join(th_dns, NULL);
    if (watch_started) pthread_join(th_watch, NULL);
    if (ctrl_started) pthread_join(th_ctrl, NULL);

    /* Fail-open safety: clear all blocked_pids entries before tearing down BPF maps */
    clear_all_blocked_pids();
    g_blocked_map_fd = -1;

    pthread_mutex_lock(&g_clients_mu);
    for (int i = 0; i < MAX_CLIENTS; i++) {
        if (g_clients[i] >= 0) {
            close(g_clients[i]);
            g_clients[i] = -1;
        }
    }
    pthread_mutex_unlock(&g_clients_mu);

    if (rb) ring_buffer__free(rb);
    for (int i = 0; i < n_links; i++) bpf_link__destroy(links[i]);
    if (obj) bpf_object__close(obj);

    if (srv >= 0) close(srv);
    if (srv_bound) unlink(sock_path);
    if (ctrl_srv >= 0) close(ctrl_srv);
    if (ctrl_bound) unlink(ctrl_sock_path);
    return exit_rc;
}
