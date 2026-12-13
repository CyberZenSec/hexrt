/* Minimal FastRPC rpcmem declarations for the no-SDK CI fallback. */
#ifndef HEXRT_COMPAT_FASTRPC_RPCMEM_H
#define HEXRT_COMPAT_FASTRPC_RPCMEM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RPCMEM_DEFAULT_FLAGS 1
#define RPCMEM_HEAP_ID_SYSTEM 25

void rpcmem_init(void);
void rpcmem_deinit(void);
void *rpcmem_alloc(int heapid, uint32_t flags, int size);
void *rpcmem_alloc2(int heapid, uint32_t flags, size_t size);
void rpcmem_free(void *po);
int rpcmem_to_fd(void *po);

#ifdef __cplusplus
}
#endif

#endif /* HEXRT_COMPAT_FASTRPC_RPCMEM_H */
