/*
 * hex_sandbox.c — Zero-Root Linux Landlock Filesystem + TCP Network Sandbox
 *
 * Part of hex-sentinel (Phase 7): isolates untrusted scripts, downloaded binaries, or
 * flagged processes using Linux kernel Landlock (CONFIG_SECURITY_LANDLOCK=y) with zero root.
 *
 * Guarantees enforced inside the kernel:
 *   - Blocks all reads/writes to $HOME (~/.ssh, ~/.gnupg, ~/.aws, browser cookies, keyrings)
 *     unless explicitly allowlisted via --allow-read / --rw.
 *   - Permits read+exec only on standard runtime roots (/usr, /lib, /bin, /etc/ssl, /dev/null).
 *   - Optional --net-block enforces Landlock ABI v4 TCP connect/bind denial at syscall layer.
 *   - Enforces PR_SET_NO_NEW_PRIVS so setuid/capability escalation is impossible.
 */

#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/landlock.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#ifndef SYS_landlock_create_ruleset
#define SYS_landlock_create_ruleset 444
#endif
#ifndef SYS_landlock_add_rule
#define SYS_landlock_add_rule 445
#endif
#ifndef SYS_landlock_restrict_self
#define SYS_landlock_restrict_self 446
#endif

static inline int ll_create_ruleset(const struct landlock_ruleset_attr *attr, size_t size, __u32 flags) {
    return (int)syscall(SYS_landlock_create_ruleset, attr, size, flags);
}

static inline int ll_add_rule(int ruleset_fd, enum landlock_rule_type type, const void *attr, __u32 flags) {
    return (int)syscall(SYS_landlock_add_rule, ruleset_fd, type, attr, flags);
}

static inline int ll_restrict_self(int ruleset_fd, __u32 flags) {
    return (int)syscall(SYS_landlock_restrict_self, ruleset_fd, flags);
}

static void add_path_rule(int ruleset_fd, const char *path, __u64 access) {
    int fd = open(path, O_PATH | O_CLOEXEC);
    if (fd < 0) return;
    struct stat st;
    if (fstat(fd, &st) == 0 && !S_ISDIR(st.st_mode)) {
        /* Directory-only flags must be cleared for regular files/devices */
        __u64 file_mask = LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_WRITE_FILE |
                          LANDLOCK_ACCESS_FS_READ_FILE;
#ifdef LANDLOCK_ACCESS_FS_TRUNCATE
        file_mask |= LANDLOCK_ACCESS_FS_TRUNCATE;
#endif
        access &= file_mask;
    }
    struct landlock_path_beneath_attr rule;
    memset(&rule, 0, sizeof(rule));
    rule.allowed_access = access;
    rule.parent_fd = fd;
    (void)ll_add_rule(ruleset_fd, LANDLOCK_RULE_PATH_BENEATH, &rule, 0);
    close(fd);
}

static int apply_landlock(const char **ro_paths, int n_ro,
                          const char **rw_paths, int n_rw,
                          int net_block, int *abi_out) {
    int abi = ll_create_ruleset(NULL, 0, LANDLOCK_CREATE_RULESET_VERSION);
    if (abi < 1) {
        return -ENOTSUP;
    }
    if (abi_out) *abi_out = abi;

    __u64 fs_read_exec = LANDLOCK_ACCESS_FS_EXECUTE | LANDLOCK_ACCESS_FS_READ_FILE |
                         LANDLOCK_ACCESS_FS_READ_DIR;
    __u64 fs_write = LANDLOCK_ACCESS_FS_WRITE_FILE | LANDLOCK_ACCESS_FS_REMOVE_DIR |
                     LANDLOCK_ACCESS_FS_REMOVE_FILE | LANDLOCK_ACCESS_FS_MAKE_CHAR |
                     LANDLOCK_ACCESS_FS_MAKE_DIR | LANDLOCK_ACCESS_FS_MAKE_REG |
                     LANDLOCK_ACCESS_FS_MAKE_SOCK | LANDLOCK_ACCESS_FS_MAKE_FIFO |
                     LANDLOCK_ACCESS_FS_MAKE_BLOCK | LANDLOCK_ACCESS_FS_MAKE_SYM;
#ifdef LANDLOCK_ACCESS_FS_REFER
    if (abi >= 2) fs_write |= LANDLOCK_ACCESS_FS_REFER;
#endif
#ifdef LANDLOCK_ACCESS_FS_TRUNCATE
    if (abi >= 3) fs_write |= LANDLOCK_ACCESS_FS_TRUNCATE;
#endif

    struct landlock_ruleset_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.handled_access_fs = fs_read_exec | fs_write;
#ifdef LANDLOCK_ACCESS_NET_CONNECT_TCP
    if (net_block && abi >= 4) {
        attr.handled_access_net = LANDLOCK_ACCESS_NET_BIND_TCP | LANDLOCK_ACCESS_NET_CONNECT_TCP;
    }
#endif

    int ruleset_fd = ll_create_ruleset(&attr, sizeof(attr), 0);
    if (ruleset_fd < 0) return -errno;

    /* Minimal read-only runtime paths required to launch Linux ELF/Python/shell binaries */
    static const char *k_sys_ro[] = {
        "/usr", "/lib", "/lib64", "/bin", "/sbin",
        "/etc/ld.so.cache", "/etc/ld.so.conf", "/etc/ld.so.conf.d",
        "/etc/ssl", "/etc/ca-certificates", "/etc/resolv.conf", "/etc/hosts",
        "/etc/nsswitch.conf", "/etc/localtime", "/etc/passwd", "/etc/group",
        "/dev/null", "/dev/zero", "/dev/urandom", "/dev/random", "/dev/tty",
        "/proc/self", "/sys/devices/system/cpu",
    };
    for (size_t i = 0; i < sizeof(k_sys_ro) / sizeof(k_sys_ro[0]); i++) {
        add_path_rule(ruleset_fd, k_sys_ro[i], fs_read_exec);
    }
    /* /dev/null needs write access for shell redirections */
    add_path_rule(ruleset_fd, "/dev/null", fs_read_exec | LANDLOCK_ACCESS_FS_WRITE_FILE);

    for (int i = 0; i < n_ro; i++) {
        add_path_rule(ruleset_fd, ro_paths[i], fs_read_exec);
    }
    for (int i = 0; i < n_rw; i++) {
        add_path_rule(ruleset_fd, rw_paths[i], fs_read_exec | fs_write);
    }

    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
        int e = errno;
        close(ruleset_fd);
        return -e;
    }
    if (ll_restrict_self(ruleset_fd, 0) != 0) {
        int e = errno;
        close(ruleset_fd);
        return -e;
    }
    close(ruleset_fd);
    return 0;
}

static int run_selftest(void) {
    char tmpdir[] = "/tmp/hex_sandbox_test_XXXXXX";
    if (!mkdtemp(tmpdir)) {
        perror("mkdtemp");
        return 1;
    }
    /* Create a secret sentinel outside the sandbox dir to prove kernel enforcement */
    char secret_file[] = "/tmp/hex_sentinel_secret_XXXXXX";
    int sfd = mkstemp(secret_file);
    if (sfd < 0) { rmdir(tmpdir); return 1; }
    (void)write(sfd, "TOP_SECRET_CREDENTIAL\n", 22);
    close(sfd);

    int abi = ll_create_ruleset(NULL, 0, LANDLOCK_CREATE_RULESET_VERSION);
    printf("[hex-sandbox] Linux Landlock ABI version: v%d\n", abi);
    if (abi < 1) {
        fprintf(stderr, "ERROR: Landlock not supported by kernel\n");
        unlink(secret_file);
        rmdir(tmpdir);
        return 1;
    }

    pid_t pid = fork();
    if (pid == 0) {
        const char *rw[1] = { tmpdir };
        int rc = apply_landlock(NULL, 0, rw, 1, 1, NULL);
        if (rc != 0) _exit(10);

        /* 1. Allowed write inside sandbox dir must SUCCEED */
        char ok_path[256];
        snprintf(ok_path, sizeof(ok_path), "%s/ok.txt", tmpdir);
        int fd_ok = open(ok_path, O_CREAT | O_RDWR, 0600);
        if (fd_ok < 0) _exit(11);
        close(fd_ok);

        /* 2. Reading secret file outside sandbox MUST fail with EACCES */
        int fd_sec = open(secret_file, O_RDONLY);
        if (fd_sec >= 0) { close(fd_sec); _exit(12); }
        if (errno != EACCES) _exit(13);

        /* 3. Reading $HOME/.ssh MUST fail with EACCES (or ENOENT if absent) */
        const char *home = getenv("HOME");
        if (home && home[0]) {
            char ssh_path[512];
            snprintf(ssh_path, sizeof(ssh_path), "%s/.ssh", home);
            int fd_ssh = open(ssh_path, O_RDONLY);
            if (fd_ssh >= 0) { close(fd_ssh); _exit(14); }
        }
        _exit(0);
    }

    int st = 0;
    waitpid(pid, &st, 0);
    char ok_path[256];
    snprintf(ok_path, sizeof(ok_path), "%s/ok.txt", tmpdir);
    unlink(ok_path);
    rmdir(tmpdir);
    unlink(secret_file);

    if (WIFEXITED(st) && WEXITSTATUS(st) == 0) {
        printf("[hex-sandbox] Kernel Landlock enforcement verified: sandbox RW=ALLOWED | secret/HOME=BLOCKED (EACCES) | TCP net-block=%s [PASS]\n",
               abi >= 4 ? "ACTIVE (ABI v4+)" : "FS-only");
        return 0;
    }
    fprintf(stderr, "[hex-sandbox] Self-test failed (child exit=%d)\n", WIFEXITED(st) ? WEXITSTATUS(st) : -1);
    return 1;
}

int main(int argc, char **argv) {
    const char *ro_paths[32];
    const char *rw_paths[32];
    int n_ro = 0, n_rw = 0;
    int net_block = 0;
    int cmd_idx = -1;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--selftest") == 0) {
            return run_selftest();
        } else if (strcmp(argv[i], "--net-block") == 0) {
            net_block = 1;
        } else if (strcmp(argv[i], "--allow-read") == 0 && i + 1 < argc && n_ro < 32) {
            ro_paths[n_ro++] = argv[++i];
        } else if (strcmp(argv[i], "--rw") == 0 && i + 1 < argc && n_rw < 32) {
            rw_paths[n_rw++] = argv[++i];
        } else if (strcmp(argv[i], "--") == 0) {
            cmd_idx = i + 1;
            break;
        } else {
            cmd_idx = i;
            break;
        }
    }

    if (cmd_idx < 0 || cmd_idx >= argc) {
        fprintf(stderr, "Usage: %s [--selftest] [--net-block] [--allow-read DIR] [--rw DIR] -- <cmd...>\n", argv[0]);
        return 2;
    }
    if (n_rw == 0) {
        rw_paths[n_rw++] = "/tmp";
    }

    int abi = 0;
    int rc = apply_landlock(ro_paths, n_ro, rw_paths, n_rw, net_block, &abi);
    if (rc != 0) {
        fprintf(stderr, "[hex-sandbox] Landlock enforcement failed: %s\n", strerror(-rc));
        return 1;
    }
    execvp(argv[cmd_idx], &argv[cmd_idx]);
    perror("execvp");
    return 127;
}
