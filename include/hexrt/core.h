#ifndef HEXRT_CORE_H
#define HEXRT_CORE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum hexrt_sync_dir {
    HEXRT_SYNC_READ  = 1,
    HEXRT_SYNC_WRITE = 2,
    HEXRT_SYNC_RW    = 3
} hexrt_sync_dir_t;

typedef struct hexrt_buf {
    int      dmabuf_fd;     /* Linux DMA-BUF file descriptor (/dev/dma_heap/system or imported) */
    void    *cpu_ptr;       /* mmap'd virtual address on ARM64 host */
    size_t   size;          /* Byte size (page-aligned) */
    bool     owns_fd;       /* true if allocated by hexrt_buf_alloc, false if imported */
    bool     mapped_cdsp;   /* true if currently fastrpc_mmap'd into a CDSP domain */
    int      mapped_domain; /* CDSP domain ID where mapped */
} hexrt_buf_t;

typedef struct hexrt_cdsp_session {
    int      domain_id;     /* Usually CDSP_DOMAIN_ID (3) */
    bool     unsigned_pd;   /* true for unsigned skels via fastrpc_shell_unsigned_3 */
    uint64_t handle;        /* remote_handle64 */
    bool     active;
} hexrt_cdsp_session_t;

/* Allocate a zero-copy cacheable DMA-BUF from /dev/dma_heap/system (falls back to rpcmem). */
int  hexrt_buf_alloc(hexrt_buf_t *buf, size_t size);

/* Import an externally created DMA-BUF fd (e.g., from Vulkan, V4L2 qcom_iris, PipeWire, Wayland). */
int  hexrt_buf_import_dmabuf(hexrt_buf_t *buf, int dmabuf_fd, size_t size, bool map_cpu);

/* Cache coherency sync before/after CPU access to a shared DMA-BUF. */
int  hexrt_buf_sync_begin(const hexrt_buf_t *buf, hexrt_sync_dir_t dir);
int  hexrt_buf_sync_end(const hexrt_buf_t *buf, hexrt_sync_dir_t dir);

/* Map/unmap a DMA-BUF into the current process's CDSP FastRPC SMMU IOVA space. */
int  hexrt_buf_map_cdsp(hexrt_buf_t *buf, int domain_id);
int  hexrt_buf_unmap_cdsp(hexrt_buf_t *buf);

/* Free / unmap a buffer. */
void hexrt_buf_free(hexrt_buf_t *buf);

/* Open a FastRPC CDSP session (unsigned or signed). Automatically configures
 * ADSP_LIBRARY_PATH and DSPQUEUE_QUEUE_MONITOR=2. */
int  hexrt_cdsp_open(hexrt_cdsp_session_t *sess, const char *uri, bool unsigned_pd);
void hexrt_cdsp_close(hexrt_cdsp_session_t *sess);

/* High-resolution monotonic clock in nanoseconds. */
uint64_t hexrt_now_ns(void);

#ifdef __cplusplus
}
#endif

#endif /* HEXRT_CORE_H */
