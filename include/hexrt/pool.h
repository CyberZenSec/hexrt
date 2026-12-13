#ifndef HEXRT_POOL_H
#define HEXRT_POOL_H

#include "hexrt/core.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hexrt_htp_hwinfo {
    bool     valid;
    uint32_t n_threads;   /* CDSP HVX/worker threads */
    uint32_t n_hvx;       /* Number of 128-byte HVX contexts */
    uint32_t n_hmx;       /* Number of HMX matrix engines */
    uint64_t vtcm_bytes;  /* Tightly-coupled SRAM (VTCM) size in bytes */
} hexrt_htp_hwinfo_t;

typedef struct hexrt_bank_info {
    int      slot_index;
    int      domain_id;
    size_t   max_single_mmap_bytes;
    bool     available;
} hexrt_bank_info_t;

/* Query exact Hexagon HTP hardware resources directly from libggml-htp-v73.so via FastRPC. */
int hexrt_query_htp_hwinfo(hexrt_htp_hwinfo_t *out);

/* Multi-bank IOVA pool: transparently chunks large tensors (default <= 256 MiB chunks)
 * so allocations succeed reliably across Snapdragon X CDSP context banks regardless of
 * slot 0 (512 MiB) / slot 1 (256 MiB) / slot 2+ (>=1 GiB) contiguous IOVA limits. */
typedef struct hexrt_chunked_tensor {
    hexrt_buf_t *chunks;
    size_t       num_chunks;
    size_t       chunk_size;
    size_t       total_size;
} hexrt_chunked_tensor_t;

int  hexrt_chunked_alloc(hexrt_chunked_tensor_t *t, size_t total_size, size_t max_chunk_bytes);
int  hexrt_chunked_map_cdsp(hexrt_chunked_tensor_t *t, int domain_id);
void hexrt_chunked_free(hexrt_chunked_tensor_t *t);

#ifdef __cplusplus
}
#endif

#endif /* HEXRT_POOL_H */
