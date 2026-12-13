// SPDX-License-Identifier: GPL-2.0
/*
 * hex_sentinel_lsm.bpf.c — CO-RE eBPF BPF_LSM + Tracepoint + Raw DNS Kernel Sensor for hex-sentinel
 *
 * Target kernel: Omarchy Linux 7.3.6-51-omarchy (CONFIG_BPF_LSM=y, active LSM includes 'bpf',
 * /sys/kernel/btf/vmlinux).
 *
 * Kernel hooks emitting lock-free ringbuf telemetry to hex-ebpf-sensor:
 *   1a. lsm/bprm_check_security            — pre-exec blocked_pids enforcement (-EACCES before load)
 *   1b. tp_btf/sched_process_exec          — post-exec telemetry (guaranteed new comm + populated /proc/<pid>/cmdline)
 *   2. lsm/file_open                       — sensitive credential reads + persistence-target writes
 *   3. lsm/socket_connect                  — every outbound IPv4/IPv6 connect (exact sub-ms C2 beacon timing)
 *   4. kprobe/udp_sendmsg                  — direct UDP/53 DNS queries bypassing systemd-resolved (127.0.0.53)
 *   5. lsm/ptrace_access_check             — cross-process PTRACE_MODE_ATTACH / memory injection attempts
 *   6. lsm/kernel_module_request           — dynamic kernel module load requests
 *   7. tracepoint/syscalls/sys_enter_memfd_create — fileless in-memory ELF/payload creation
 *
 * Observe-First (returns 0 = allow unless PID explicitly added to blocked_pids).
 */

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wmissing-declarations"
#include "vmlinux.h"
#pragma clang diagnostic pop
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include <bpf/bpf_core_read.h>

char LICENSE[] SEC("license") = "GPL";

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
    __u64 ts_ns;
    __u32 kind;
    __u32 pid;
    __u32 ppid;
    __u32 uid;
    __u32 target_pid;
    __u16 dport;
    __u16 family;
    __u32 dst_ipv4;
    __u32 _pad;
    __u8  dst_ipv6[16];
    char  comm[16];
    char  path[128];
};

_Static_assert(sizeof(struct hex_sec_event) == 200, "hex_sec_event ABI size mismatch");
_Static_assert(__builtin_offsetof(struct hex_sec_event, target_pid) == 24, "target_pid offset");
_Static_assert(__builtin_offsetof(struct hex_sec_event, comm) == 56, "comm offset");
_Static_assert(__builtin_offsetof(struct hex_sec_event, path) == 72, "path offset");

/* Linux file open write flags (identical across ARM64 & x86_64) */
#define HEX_O_WRONLY       1u
#define HEX_O_RDWR         2u
#define HEX_O_CREAT        0100u
#define HEX_O_TRUNC        01000u
#define HEX_O_APPEND       02000u
#define HEX_WRITE_FLAGS    (HEX_O_WRONLY | HEX_O_RDWR | HEX_O_CREAT | HEX_O_TRUNC | HEX_O_APPEND)

/* Linux include/linux/ptrace.h: real attach/mem access vs routine /proc read */
#define HEX_PTRACE_MODE_ATTACH 0x02u

struct {
    __uint(type, BPF_MAP_TYPE_RINGBUF);
    __uint(max_entries, 1 << 20); /* 1 MiB lock-free ring buffer */
} events SEC(".maps");

struct {
    __uint(type, BPF_MAP_TYPE_HASH);
    __uint(max_entries, 1024);
    __type(key, __u32);
    __type(value, __u8);
} blocked_pids SEC(".maps");

static __always_inline int is_pid_blocked(__u32 pid) {
    __u8 *val = bpf_map_lookup_elem(&blocked_pids, &pid);
    return (val && *val == 1) ? 1 : 0;
}

static __always_inline void fill_task_meta(struct hex_sec_event *e, __u32 kind) {
    struct task_struct *task = (struct task_struct *)bpf_get_current_task();
    e->ts_ns = bpf_ktime_get_ns();
    e->kind  = kind;
    e->pid   = bpf_get_current_pid_tgid() >> 32;
    e->uid   = bpf_get_current_uid_gid() & 0xffffffffu;
    e->ppid  = BPF_CORE_READ(task, real_parent, tgid);
    bpf_get_current_comm(e->comm, sizeof(e->comm));
}

SEC("lsm/bprm_check_security")
int BPF_PROG(hex_bprm_check, struct linux_binprm *bprm, int ret) {
    (void)ctx;
    (void)bprm;
    if (ret != 0) return ret;
    __u32 pid = bpf_get_current_pid_tgid() >> 32;
    if (is_pid_blocked(pid)) return -13; /* -EACCES */
    return 0;
}

SEC("tp_btf/sched_process_exec")
int BPF_PROG(hex_sched_exec, struct task_struct *p, pid_t old_pid, struct linux_binprm *bprm) {
    (void)ctx;
    (void)p;
    (void)old_pid;
    struct hex_sec_event *e = bpf_ringbuf_reserve(&events, sizeof(*e), 0);
    if (!e) return 0;
    __builtin_memset(e, 0, sizeof(*e));
    fill_task_meta(e, HEX_EVT_EXEC);
    const char *fname = BPF_CORE_READ(bprm, filename);
    if (fname) bpf_probe_read_kernel_str(e->path, sizeof(e->path), fname);
    bpf_ringbuf_submit(e, 0);
    return 0;
}

static __always_inline int str_eq(const char *s, const char *lit, __u32 len) {
#pragma unroll
    for (__u32 i = 0; i < len; i++) {
        if (s[i] != lit[i])
            return 0;
    }
    return s[len] == '\0';
}

static __always_inline int str_starts_with(const char *s, const char *prefix, __u32 len) {
#pragma unroll
    for (__u32 i = 0; i < len; i++) {
        if (s[i] != prefix[i])
            return 0;
    }
    return 1;
}

static __always_inline int str_eq_or_dash(const char *s, const char *lit, __u32 len) {
#pragma unroll
    for (__u32 i = 0; i < len; i++) {
        if (s[i] != lit[i])
            return 0;
    }
    return s[len] == '\0' || s[len] == '-';
}

#define STR_EQ_N(buf, buf_sz, lit) \
    (sizeof(lit) <= (buf_sz) && str_eq((buf), (lit), sizeof(lit) - 1))
#define STR_STARTS_WITH_N(buf, buf_sz, pfx) \
    (sizeof(pfx) <= (buf_sz) && str_starts_with((buf), (pfx), sizeof(pfx) - 1))
#define STR_EQ_OR_DASH_N(buf, buf_sz, lit) \
    (sizeof(lit) <= (buf_sz) && str_eq_or_dash((buf), (lit), sizeof(lit) - 1))
#define STR_EQ(buf, lit)          STR_EQ_N((buf), sizeof(buf), (lit))
#define STR_STARTS_WITH(buf, pfx) STR_STARTS_WITH_N((buf), sizeof(buf), (pfx))

static __always_inline int is_browser_root_dir(const char *d) {
    return STR_EQ_OR_DASH_N(d, 32, "google-chrome") ||
           STR_EQ_OR_DASH_N(d, 32, "chromium") ||
           STR_EQ_OR_DASH_N(d, 32, "Brave-Browser") ||
           STR_EQ_OR_DASH_N(d, 32, "vivaldi") ||
           STR_EQ_OR_DASH_N(d, 32, "microsoft-edge") ||
           STR_EQ_OR_DASH_N(d, 32, "opera") ||
           STR_EQ_OR_DASH_N(d, 32, "thorium") ||
           STR_EQ_N(d, 32, "ungoogled-chromium") ||
           STR_EQ_N(d, 32, "iridium") ||
           STR_EQ_N(d, 32, "helium");
}

SEC("lsm/file_open")
int BPF_PROG(hex_file_open, struct file *file, int ret) {
    (void)ctx;
    if (ret != 0 || !file) return ret;

    struct dentry *dentry = BPF_CORE_READ(file, f_path.dentry);
    if (!dentry) return 0;

    const unsigned char *name = BPF_CORE_READ(dentry, d_name.name);
    if (!name) return 0;

    char fname[64] = {};
    long flen = bpf_probe_read_kernel_str(fname, sizeof(fname), name);
    if (flen <= 1) return 0;

    unsigned int f_flags = BPF_CORE_READ(file, f_flags);
    int is_write = (f_flags & HEX_WRITE_FLAGS) != 0;

    /* Fast-reject filenames that cannot match any sensitive credential rule */
    int is_firefox_cand =
        STR_EQ(fname, "cookies.sqlite") ||
        STR_EQ(fname, "logins.json");
    int is_standalone =
        is_firefox_cand ||
        STR_EQ(fname, ".netrc") ||
        STR_EQ(fname, ".npmrc");
    int is_etc_cand = !is_standalone && STR_EQ(fname, "shadow");
    int is_ssh_cand = !is_standalone && !is_etc_cand && (
        STR_EQ(fname, "id_rsa") ||
        STR_EQ(fname, "id_ed25519") ||
        STR_EQ(fname, "id_ecdsa") ||
        STR_EQ(fname, "id_dsa"));
    int is_aws_cand = !is_standalone && !is_etc_cand && !is_ssh_cand &&
        STR_EQ(fname, "credentials");
    int is_browser_cand = !is_standalone && !is_etc_cand && !is_ssh_cand && !is_aws_cand && (
        STR_EQ(fname, "Login Data") ||
        STR_EQ(fname, "Cookies"));

    int is_cred_cand = is_standalone || is_etc_cand || is_ssh_cand || is_aws_cand || is_browser_cand;

    /* Read-only opens outside the credential candidate set exit before reading d_parent */
    if (!is_cred_cand && !is_write)
        return 0;

    int is_persist_fname = is_write && (
        STR_EQ(fname, "ld.so.preload") ||
        STR_EQ(fname, "authorized_keys") ||
        STR_EQ(fname, ".bashrc") ||
        STR_EQ(fname, ".zshrc") ||
        STR_EQ(fname, "crontab") ||
        STR_EQ(fname, "sudoers"));

    struct dentry *parent = BPF_CORE_READ(dentry, d_parent);
    char pname[64] = {};
    long plen = 0;
    if (parent) {
        const unsigned char *parent_name = BPF_CORE_READ(parent, d_name.name);
        if (parent_name)
            plen = bpf_probe_read_kernel_str(pname, sizeof(pname), parent_name);
    }

    int is_persist = is_persist_fname;
    if (!is_persist && is_write && plen > 1) {
        if (STR_EQ(pname, "user") ||
            STR_EQ(pname, "autostart") ||
            STR_EQ(pname, "cron.d") ||
            STR_EQ(pname, "cron"))
            is_persist = 1;
    }

    int is_browser_profile_parent = is_browser_cand && (
        STR_EQ(pname, "Default") ||
        STR_STARTS_WITH(pname, "Profile"));
    int is_browser_net_parent = is_browser_cand && STR_EQ(pname, "Network");

    /* Walk grandparent + great-grandparent only on browser/Firefox vault candidates */
    char gpname[32] = {};
    long gplen = 0;
    char ggpname[32] = {};
    long ggplen = 0;
    if ((is_browser_profile_parent || is_browser_net_parent || is_firefox_cand) && parent) {
        struct dentry *gp = BPF_CORE_READ(parent, d_parent);
        if (gp && gp != parent) {
            const unsigned char *gp_name = BPF_CORE_READ(gp, d_name.name);
            if (gp_name)
                gplen = bpf_probe_read_kernel_str(gpname, sizeof(gpname), gp_name);
            struct dentry *ggp = BPF_CORE_READ(gp, d_parent);
            if (ggp && ggp != gp) {
                const unsigned char *ggp_name = BPF_CORE_READ(ggp, d_name.name);
                if (ggp_name)
                    ggplen = bpf_probe_read_kernel_str(ggpname, sizeof(ggpname), ggp_name);
            }
        }
    }

    int is_cred = is_standalone;
    if (!is_cred && is_cred_cand) {
        if (is_etc_cand && STR_EQ(pname, "etc"))
            is_cred = 1;
        else if (is_ssh_cand && STR_EQ(pname, ".ssh"))
            is_cred = 1;
        else if (is_aws_cand && STR_EQ(pname, ".aws"))
            is_cred = 1;
        else if (is_browser_profile_parent) {
            /* Real Chromium-family browser profile (<browser>/Default/Cookies) or
             * Electron app profile under .config (.config/<app>/Default/Cookies). */
            if ((gplen > 1 && is_browser_root_dir(gpname)) ||
                (ggplen > 1 && STR_EQ_N(ggpname, 32, ".config")))
                is_cred = 1;
        } else if (is_browser_net_parent) {
            /* Modern Chromium (<browser>/Default/Network/Cookies), Opera (<browser>/Network/Cookies),
             * or Electron app profile under .config (.config/<app>/Network/Cookies). */
            int gp_is_profile = gplen > 1 && (
                STR_EQ_N(gpname, 32, "Default") ||
                STR_STARTS_WITH_N(gpname, 32, "Profile"));
            if ((gp_is_profile && ggplen > 1 && is_browser_root_dir(ggpname)) ||
                (gplen > 1 && is_browser_root_dir(gpname)) ||
                (ggplen > 1 && STR_EQ_N(ggpname, 32, ".config")))
                is_cred = 1;
        }
    }

    if (!is_persist && !is_cred) return 0;

    __u32 pid = bpf_get_current_pid_tgid() >> 32;
    if (is_pid_blocked(pid)) return -13;

    struct hex_sec_event *e = bpf_ringbuf_reserve(&events, sizeof(*e), 0);
    if (!e) return 0;
    __builtin_memset(e, 0, sizeof(*e));
    fill_task_meta(e, is_persist ? HEX_EVT_PERSIST_WRITE : HEX_EVT_CRED_OPEN);

    /* Populate e->path:
     *  - Browser/Firefox vault opens carry up to 4 components (ggpname/gpname/pname/fname)
     *    so correlator sees the owning browser profile root (e.g. .config/google-chrome/Default/Cookies).
     *  - Non-browser cred & persistence opens preserve the exact 2-component pname/fname format. */
    if (!is_persist && (is_browser_cand || is_firefox_cand)) {
        __u64 pos = 0;
        if (ggplen > 1 && !(ggplen == 2 && ggpname[0] == '/')) {
            __u64 cl = (__u64)(ggplen - 1);
            if (cl > 30) cl = 30;
            __builtin_memcpy(e->path, ggpname, 32);
            pos = cl;
            barrier_var(pos);
            pos &= 0x1f;
            e->path[pos] = '/';
            pos++;
        }
        if (gplen > 1 && !(gplen == 2 && gpname[0] == '/')) {
            __u64 cl = (__u64)(gplen - 1);
            if (cl > 30) cl = 30;
            barrier_var(pos);
            pos &= 0x1f;
            __builtin_memcpy(e->path + pos, gpname, 32);
            pos += cl;
            barrier_var(pos);
            pos &= 0x3f;
            e->path[pos] = '/';
            pos++;
        }
        if (plen > 1 && !(plen == 2 && pname[0] == '/')) {
            __u64 cl = (__u64)(plen - 1);
            if (cl > 30) cl = 30;
            barrier_var(pos);
            pos &= 0x3f;
            __builtin_memcpy(e->path + pos, pname, 32);
            pos += cl;
            barrier_var(pos);
            pos &= 0x7f;
            if (pos > 94) pos = 94;
            e->path[pos] = '/';
            pos++;
        }
        barrier_var(pos);
        pos &= 0x7f;
        if (pos > 95) pos = 95;
        __builtin_memcpy(e->path + pos, fname, 32);
        e->path[sizeof(e->path) - 1] = '\0';
    } else {
        __u64 pos = 0;
        if (plen > 1) {
            __u64 copy_len = (__u64)(plen - 1);
            if (copy_len > 62)
                copy_len = 62;
            __builtin_memcpy(e->path, pname, 64);
            pos = copy_len;
            if (!(pos == 1 && pname[0] == '/')) {
                barrier_var(pos);
                pos &= 0x3f;
                e->path[pos] = '/';
                pos++;
            }
        }
        barrier_var(pos);
        pos &= 0x3f;
        __builtin_memcpy(e->path + pos, fname, 64);
        e->path[sizeof(e->path) - 1] = '\0';
    }

    bpf_ringbuf_submit(e, 0);
    return 0;
}

SEC("lsm/socket_connect")
int BPF_PROG(hex_socket_connect, struct socket *sock, struct sockaddr *address, int addrlen, int ret) {
    (void)ctx;
    (void)sock;
    (void)addrlen;
    if (ret != 0 || !address) return ret;
    __u16 family = BPF_CORE_READ(address, sa_family);
    if (family != 2 /* AF_INET */ && family != 10 /* AF_INET6 */) return 0;

    __u32 pid = bpf_get_current_pid_tgid() >> 32;
    if (is_pid_blocked(pid)) return -13;

    __u32 dst4 = 0;
    __u8 dst6[16] = {};
    __u16 dport = 0;

    if (family == 2) {
        struct sockaddr_in *sin = (struct sockaddr_in *)address;
        dst4 = BPF_CORE_READ(sin, sin_addr.s_addr);
        dport = __builtin_bswap16(BPF_CORE_READ(sin, sin_port));
        if (dst4 == 0 || (dst4 & 0xff) == 127) return 0; /* ignore 0.0.0.0 & 127.x.x.x */
    } else {
        struct sockaddr_in6 *sin6 = (struct sockaddr_in6 *)address;
        BPF_CORE_READ_INTO(&dst6, sin6, sin6_addr.in6_u.u6_addr8);
        dport = __builtin_bswap16(BPF_CORE_READ(sin6, sin6_port));
        /* Ignore link-local fe80:: and loopback ::1 */
        if (dst6[0] == 0xfe && (dst6[1] & 0xc0) == 0x80) return 0;
        if (dst6[0] == 0 && dst6[1] == 0 && dst6[14] == 0 && (dst6[15] == 0 || dst6[15] == 1)) return 0;
    }

    struct hex_sec_event *e = bpf_ringbuf_reserve(&events, sizeof(*e), 0);
    if (!e) return 0;
    __builtin_memset(e, 0, sizeof(*e));
    fill_task_meta(e, HEX_EVT_CONNECT);
    e->family = family;
    e->dst_ipv4 = dst4;
    __builtin_memcpy(e->dst_ipv6, dst6, 16);
    e->dport = dport;
    bpf_ringbuf_submit(e, 0);
    return 0;
}

SEC("kprobe/udp_sendmsg")
int BPF_KPROBE(hex_udp_sendmsg, struct sock *sk, struct msghdr *msg, size_t len) {
    (void)ctx;
    (void)len;
    if (!sk) return 0;
    __u16 dport = 0;
    __u32 dst4 = 0;

    void *msg_name = msg ? BPF_CORE_READ(msg, msg_name) : NULL;
    int namelen = msg ? BPF_CORE_READ(msg, msg_namelen) : 0;
    if (msg_name && namelen >= (int)sizeof(struct sockaddr_in)) {
        __u16 fam = 0;
        bpf_probe_read_kernel(&fam, sizeof(fam), msg_name);
        if (fam == 2 /* AF_INET */) {
            struct sockaddr_in sin = {};
            bpf_probe_read_kernel(&sin, sizeof(sin), msg_name);
            dport = __builtin_bswap16(sin.sin_port);
            dst4 = sin.sin_addr.s_addr;
        }
    }
    if (dport == 0) {
        dport = __builtin_bswap16(BPF_CORE_READ(sk, __sk_common.skc_dport));
        dst4 = BPF_CORE_READ(sk, __sk_common.skc_daddr);
    }

    /* Only emit external raw UDP/53 queries bypassing local 127.x.x.x stub resolver */
    if (dport != 53 || dst4 == 0 || (dst4 & 0xff) == 127) return 0;

    struct hex_sec_event *e = bpf_ringbuf_reserve(&events, sizeof(*e), 0);
    if (!e) return 0;
    __builtin_memset(e, 0, sizeof(*e));
    fill_task_meta(e, HEX_EVT_RAW_DNS);
    e->family = 2;
    e->dst_ipv4 = dst4;
    e->dport = 53;
    bpf_ringbuf_submit(e, 0);
    return 0;
}

SEC("lsm/ptrace_access_check")
int BPF_PROG(hex_ptrace_access_check, struct task_struct *child, unsigned int mode, int ret) {
    (void)ctx;
    if (ret != 0 || !child) return ret;

    __u32 pid = bpf_get_current_pid_tgid() >> 32;
    __u32 target_pid = BPF_CORE_READ(child, tgid);
    if (target_pid == pid) return 0;

    if (is_pid_blocked(pid)) return -13; /* -EACCES */

    /* Only emit on PTRACE_MODE_ATTACH (ptrace/process_vm/mem), skipping routine /proc reads */
    if (!(mode & HEX_PTRACE_MODE_ATTACH)) return 0;

    struct hex_sec_event *e = bpf_ringbuf_reserve(&events, sizeof(*e), 0);
    if (!e) return 0;
    __builtin_memset(e, 0, sizeof(*e));
    fill_task_meta(e, HEX_EVT_PTRACE);
    e->target_pid = target_pid;

    char tcomm[16] = {};
    BPF_CORE_READ_STR_INTO(&tcomm, child, comm);
    __builtin_memcpy(e->path, tcomm, sizeof(tcomm));
    e->path[sizeof(tcomm) - 1] = '\0';

    bpf_ringbuf_submit(e, 0);
    return 0;
}

SEC("lsm/kernel_module_request")
int BPF_PROG(hex_kernel_module_request, char *kmod_name, int ret) {
    (void)ctx;
    if (ret != 0) return ret;

    __u32 pid = bpf_get_current_pid_tgid() >> 32;
    if (is_pid_blocked(pid)) return -13; /* -EACCES */

    struct hex_sec_event *e = bpf_ringbuf_reserve(&events, sizeof(*e), 0);
    if (!e) return 0;
    __builtin_memset(e, 0, sizeof(*e));
    fill_task_meta(e, HEX_EVT_KMOD);
    if (kmod_name)
        bpf_probe_read_kernel_str(e->path, sizeof(e->path), kmod_name);
    bpf_ringbuf_submit(e, 0);
    return 0;
}

SEC("tracepoint/syscalls/sys_enter_memfd_create")
int hex_sys_enter_memfd_create(struct trace_event_raw_sys_enter *ctx) {
    if (!ctx) return 0;

    struct hex_sec_event *e = bpf_ringbuf_reserve(&events, sizeof(*e), 0);
    if (!e) return 0;
    __builtin_memset(e, 0, sizeof(*e));
    fill_task_meta(e, HEX_EVT_MEMFD);

    const char *uname = (const char *)(unsigned long)ctx->args[0];
    if (uname)
        bpf_probe_read_user_str(e->path, sizeof(e->path), uname);

    bpf_ringbuf_submit(e, 0);
    return 0;
}
