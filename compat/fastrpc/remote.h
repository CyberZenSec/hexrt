/*
 * Minimal FastRPC declarations used when the Qualcomm SDK headers are absent.
 *
 * On a Snapdragon host the real <fastrpc/remote.h> is found first. This
 * compatibility header exists so the generic Linux CI image can compile the
 * runtime and its tests without the proprietary SDK; the matching stub library
 * returns errors at runtime, which the tests translate into SKIP (exit 77).
 */
#ifndef HEXRT_COMPAT_FASTRPC_REMOTE_H
#define HEXRT_COMPAT_FASTRPC_REMOTE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef uint64_t remote_handle64;

typedef struct {
    void *pv;
    size_t nLen;
} remote_buf;

typedef union {
    remote_buf buf;
    uint32_t h;
    uint64_t h64;
} remote_arg;

#define REMOTE_SCALARS_MAKEX(nAttr, nMethod, nIn, nOut, noIn, noOut) \
    ((((uint32_t)(nAttr) & 0x7u) << 29) |                           \
     (((uint32_t)(nMethod) & 0x1fu) << 24) |                        \
     (((uint32_t)(nIn) & 0xffu) << 16) |                            \
     (((uint32_t)(nOut) & 0xffu) << 8) |                            \
     (((uint32_t)(noIn) & 0x0fu) << 4) |                            \
     ((uint32_t)(noOut) & 0x0fu))

#define REMOTE_SCALARS_MAKE(nMethod, nIn, nOut) \
    REMOTE_SCALARS_MAKEX(0, nMethod, nIn, nOut, 0, 0)

#define ADSP_DOMAIN_ID 0
#define MDSP_DOMAIN_ID 1
#define SDSP_DOMAIN_ID 2
#define CDSP_DOMAIN_ID 3

#define DSPRPC_CONTROL_UNSIGNED_MODULE 2

struct remote_rpc_control_unsigned_module {
    int domain;
    int enable;
};

enum fastrpc_map_flags {
    FASTRPC_MAP_STATIC,
    FASTRPC_MAP_RESERVED,
    FASTRPC_MAP_FD,
};

int remote_handle64_open(const char *name, remote_handle64 *ph);
int remote_handle64_close(remote_handle64 h);
int remote_handle64_invoke(remote_handle64 h, uint32_t scalars, remote_arg *pra);
int remote_session_control(uint32_t req, void *data, uint32_t datalen);
int fastrpc_mmap(int domain, int fd, void *addr, int offset, size_t length,
                 enum fastrpc_map_flags flags);
int fastrpc_munmap(int domain, int fd, void *addr, size_t length);

#ifdef __cplusplus
}
#endif

#endif /* HEXRT_COMPAT_FASTRPC_REMOTE_H */
