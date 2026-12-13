/*
 * No-op FastRPC stub for generic CI builds without the Qualcomm SDK.
 *
 * The real library is used whenever <fastrpc/remote.h> is available at
 * configure time (Snapdragon hosts). This stub keeps the generic build
 * compiling and makes every hardware path fail cleanly; callers turn those
 * failures into SKIP (exit 77) unless HEXRT_HIL_STRICT is set.
 */
#include <stddef.h>
#include <stdint.h>

#include "fastrpc/rpcmem.h"
#include "fastrpc/remote.h"

int remote_handle64_open(const char *name, remote_handle64 *ph)
{
    (void)name;
    if (ph)
        *ph = 0;
    return -1;
}

int remote_handle64_close(remote_handle64 h)
{
    (void)h;
    return -1;
}

int remote_handle64_invoke(remote_handle64 h, uint32_t scalars, remote_arg *pra)
{
    (void)h;
    (void)scalars;
    (void)pra;
    return -1;
}

int remote_session_control(uint32_t req, void *data, uint32_t datalen)
{
    (void)req;
    (void)data;
    (void)datalen;
    return -1;
}

int fastrpc_mmap(int domain, int fd, void *addr, int offset, size_t length,
                 enum fastrpc_map_flags flags)
{
    (void)domain;
    (void)fd;
    (void)addr;
    (void)offset;
    (void)length;
    (void)flags;
    return -1;
}

int fastrpc_munmap(int domain, int fd, void *addr, size_t length)
{
    (void)domain;
    (void)fd;
    (void)addr;
    (void)length;
    return -1;
}

void rpcmem_init(void) {}

void rpcmem_deinit(void) {}

void *rpcmem_alloc(int heapid, uint32_t flags, int size)
{
    (void)heapid;
    (void)flags;
    (void)size;
    return NULL;
}

void *rpcmem_alloc2(int heapid, uint32_t flags, size_t size)
{
    (void)heapid;
    (void)flags;
    (void)size;
    return NULL;
}

void rpcmem_free(void *po) { (void)po; }

int rpcmem_to_fd(void *po)
{
    (void)po;
    return -1;
}
