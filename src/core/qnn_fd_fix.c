#define _GNU_SOURCE
#include <dlfcn.h>
#include <link.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uintptr_t g_qnn_htp_base = 0;

static int find_qnn_cb(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size; (void)data;
    if (info->dlpi_name && strstr(info->dlpi_name, "libQnnHtp.so")) {
        g_qnn_htp_base = (uintptr_t)info->dlpi_addr;
        return 1;
    }
    return 0;
}

static void maybe_disable_broken_faster_ipc(void) {
    g_qnn_htp_base = 0;
    dl_iterate_phdr(find_qnn_cb, NULL);
    if (!g_qnn_htp_base) return;
    const char *sig = (const char *)(g_qnn_htp_base + 0x453a70);
    if (memcmp(sig, " <E> QNN HTP rpc cannot properly set up polling context", 55) == 0) {
        volatile uint8_t *flag0 = (volatile uint8_t *)(g_qnn_htp_base + 0x5774f0);
        volatile uint8_t *flag1 = (volatile uint8_t *)(g_qnn_htp_base + 0x5774f1);
        *flag0 = 0;
        *flag1 = 0;
    }
}

int remote_handle64_open(const char *name, uint64_t *ph) {
    static int (*real_open)(const char *, uint64_t *) = NULL;
    if (!real_open) {
        void *sym = dlsym(RTLD_NEXT, "remote_handle64_open");
        if (!sym) {
            void *dl = dlopen("libcdsprpc.so.1", RTLD_LAZY | RTLD_LOCAL);
            if (!dl) dl = dlopen("libcdsprpc.so", RTLD_LAZY | RTLD_LOCAL);
            if (dl) sym = dlsym(dl, "remote_handle64_open");
        }
        memcpy(&real_open, &sym, sizeof(real_open));
    }
    if (name && strstr(name, "QnnHtp")) {
        maybe_disable_broken_faster_ipc();
    }
    return real_open ? real_open(name, ph) : -1;
}
