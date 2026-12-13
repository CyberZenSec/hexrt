#include "hexrt/pool.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <fastrpc/remote.h>

int hexrt_query_htp_hwinfo(hexrt_htp_hwinfo_t *out) {
    if (!out) return -EINVAL;
    memset(out, 0, sizeof(*out));

    /* Ensure libggml-htp-v73.so directory is on ADSP_LIBRARY_PATH (semicolon separated!) */
    const char *htp_dir = getenv("GGML_HEXAGON_LIBHTP_DIR");
    if (!htp_dir || !htp_dir[0]) {
        htp_dir = "/usr/lib/dsp/cdsp";
    }
    const char *cur = getenv("ADSP_LIBRARY_PATH");
    char merged[1024];
    if (!cur || !cur[0]) {
        snprintf(merged, sizeof(merged), "%s;/usr/lib/dsp/cdsp;/usr/lib/rfsa/adsp", htp_dir);
    } else if (!strstr(cur, htp_dir)) {
        snprintf(merged, sizeof(merged), "%s;%s;/usr/lib/dsp/cdsp", htp_dir, cur);
    } else {
        snprintf(merged, sizeof(merged), "%s", cur);
    }
    setenv("ADSP_LIBRARY_PATH", merged, 1);

    hexrt_cdsp_session_t sess{};
    const char *uri = "file:///libggml-htp-v73.so?htp_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp";
    int rc = hexrt_cdsp_open(&sess, uri, true);
    if (rc != 0) return rc;

    /* htp_iface.idl method order after open(0)/close(1):
     * 2=start, 3=stop, 4=mmap, 5=munmap, 6=profiler, 7=etm, 8=hwinfo
     * hwinfo(rout uint32 n_threads, rout uint32 n_hvx, rout uint32 n_hmx, rout uint64 vtcm_size)
     * QAIC packs rout scalars into 1 out buffer: 3*u32 + 4pad + u64 = 24 bytes (aligned). */
    struct {
        uint64_t vtcm_size;
        uint32_t n_threads;
        uint32_t n_hvx;
        uint32_t n_hmx;
        uint32_t pad;
    } rout_a{};
    /* QAIC orders primitive fields by descending alignment (8-byte first, then 4-byte)! */
    remote_arg pra[1];
    pra[0].buf.pv = &rout_a;
    pra[0].buf.nLen = sizeof(rout_a);
    rc = remote_handle64_invoke((remote_handle64)sess.handle,
                                REMOTE_SCALARS_MAKEX(0, 8, 0, 1, 0, 0), pra);
    if (rc == 0) {
        /* Validate plausible alignment ordering: if vtcm_size is huge or 0, try natural order */
        if (rout_a.vtcm_size >= 1024ULL * 1024ULL && rout_a.vtcm_size <= 64ULL * 1024ULL * 1024ULL) {
            out->vtcm_bytes = rout_a.vtcm_size;
            out->n_threads  = rout_a.n_threads;
            out->n_hvx      = rout_a.n_hvx;
            out->n_hmx      = rout_a.n_hmx;
            out->valid      = true;
        } else {
            /* Fallback: natural order [u32 n_threads, u32 n_hvx, u32 n_hmx, u32 pad, u64 vtcm] */
            const uint32_t *w = (const uint32_t *)&rout_a;
            uint64_t vt = 0;
            memcpy(&vt, (const uint8_t *)&rout_a + 16, sizeof(vt));
            out->n_threads  = w[0];
            out->n_hvx      = w[1];
            out->n_hmx      = w[2];
            out->vtcm_bytes = vt;
            out->valid      = (out->n_threads > 0 && out->vtcm_bytes > 0);
        }
    }

    hexrt_cdsp_close(&sess);
    return rc;
}

int hexrt_chunked_alloc(hexrt_chunked_tensor_t *t, size_t total_size, size_t max_chunk_bytes) {
    if (!t || total_size == 0) return -EINVAL;
    memset(t, 0, sizeof(*t));
    if (max_chunk_bytes == 0) max_chunk_bytes = 256ULL * 1024 * 1024; /* Safe for every CDSP slot! */

    size_t n = (total_size + max_chunk_bytes - 1u) / max_chunk_bytes;
    t->chunks = (hexrt_buf_t *)calloc(n, sizeof(hexrt_buf_t));
    if (!t->chunks) return -ENOMEM;

    size_t rem = total_size;
    for (size_t i = 0; i < n; i++) {
        size_t sz = rem > max_chunk_bytes ? max_chunk_bytes : rem;
        int rc = hexrt_buf_alloc(&t->chunks[i], sz);
        if (rc != 0) {
            t->num_chunks = i;
            hexrt_chunked_free(t);
            return rc;
        }
        rem -= sz;
    }
    t->num_chunks = n;
    t->chunk_size = max_chunk_bytes;
    t->total_size = total_size;
    return 0;
}

int hexrt_chunked_map_cdsp(hexrt_chunked_tensor_t *t, int domain_id) {
    if (!t || !t->chunks) return -EINVAL;
    for (size_t i = 0; i < t->num_chunks; i++) {
        int rc = hexrt_buf_map_cdsp(&t->chunks[i], domain_id);
        if (rc != 0) return rc;
    }
    return 0;
}

void hexrt_chunked_free(hexrt_chunked_tensor_t *t) {
    if (!t) return;
    if (t->chunks) {
        for (size_t i = 0; i < t->num_chunks; i++) {
            hexrt_buf_free(&t->chunks[i]);
        }
        free(t->chunks);
    }
    memset(t, 0, sizeof(*t));
}
