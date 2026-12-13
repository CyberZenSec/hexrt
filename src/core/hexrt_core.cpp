#include "hexrt/core.h"

#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <linux/dma-buf.h>
#include <linux/dma-heap.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <fastrpc/remote.h>
#include <fastrpc/rpcmem.h>

static int g_heap_fd = -1;

static int open_dma_heap(void) {
    if (g_heap_fd >= 0) return g_heap_fd;
    g_heap_fd = open("/dev/dma_heap/system", O_RDWR | O_CLOEXEC);
    return g_heap_fd;
}

static size_t align_page(size_t n) {
    const size_t ps = (size_t)sysconf(_SC_PAGESIZE);
    if (n == 0) return ps;
    return (n + ps - 1u) & ~(ps - 1u);
}

static std::string executable_dir(void) {
    char path[PATH_MAX];
    ssize_t len = readlink("/proc/self/exe", path, sizeof(path) - 1);
    if (len <= 0) return {};
    path[len] = '\0';
    char *slash = strrchr(path, '/');
    if (!slash) return {};
    *slash = '\0';
    return std::string(path);
}

static void ensure_cdsp_env(void) {
    const char *qm = getenv("DSPQUEUE_QUEUE_MONITOR");
    if (!qm || !qm[0]) {
        setenv("DSPQUEUE_QUEUE_MONITOR", "2", 0);
    }

    /* Skels are built next to the test/binary in a dev tree, or installed in a
     * system FastRPC search directory. Include the executable's directory so a
     * clean out-of-tree build resolves libhexrt_skel.so without hardcoding a
     * developer checkout path. */
    std::string path = executable_dir();
    const char *cur = getenv("ADSP_LIBRARY_PATH");
    if (cur && cur[0]) {
        if (!path.empty()) path += ";";
        path += cur;
    }
    for (const char *required : {
             "/usr/lib/dsp/cdsp",
             "/usr/share/fastrpc_test/v68",
             "/usr/lib/rfsa/adsp",
         }) {
        if (path.find(required) == std::string::npos) {
            if (!path.empty()) path += ";";
            path += required;
        }
    }
    setenv("ADSP_LIBRARY_PATH", path.c_str(), 1);
}

uint64_t hexrt_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

int hexrt_buf_alloc(hexrt_buf_t *buf, size_t size) {
    if (!buf || size == 0) return -EINVAL;
    memset(buf, 0, sizeof(*buf));
    buf->dmabuf_fd = -1;
    buf->mapped_domain = -1;

    const size_t aligned = align_page(size);
    int heap = open_dma_heap();
    if (heap >= 0) {
        struct dma_heap_allocation_data req;
        memset(&req, 0, sizeof(req));
        req.len = aligned;
        req.fd_flags = O_RDWR | O_CLOEXEC;
        req.heap_flags = 0;
        if (ioctl(heap, DMA_HEAP_IOCTL_ALLOC, &req) == 0) {
            void *ptr = mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_SHARED, (int)req.fd, 0);
            if (ptr != MAP_FAILED) {
                buf->dmabuf_fd = (int)req.fd;
                buf->cpu_ptr   = ptr;
                buf->size      = aligned;
                buf->owns_fd   = true;
                return 0;
            }
            close((int)req.fd);
        }
    }

    /* Fallback to FastRPC rpcmem if /dev/dma_heap/system is unavailable */
    rpcmem_init();
    void *ptr = rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int)aligned);
    if (!ptr) return -ENOMEM;
    int fd = rpcmem_to_fd(ptr);
    if (fd < 0) {
        rpcmem_free(ptr);
        return -EIO;
    }
    buf->dmabuf_fd = fd;
    buf->cpu_ptr   = ptr;
    buf->size      = aligned;
    buf->owns_fd   = false; /* owned by rpcmem */
    return 0;
}

int hexrt_buf_import_dmabuf(hexrt_buf_t *buf, int dmabuf_fd, size_t size, bool map_cpu) {
    if (!buf || dmabuf_fd < 0 || size == 0) return -EINVAL;
    memset(buf, 0, sizeof(*buf));
    buf->dmabuf_fd = dmabuf_fd;
    buf->size = align_page(size);
    buf->owns_fd = false;
    buf->mapped_domain = -1;
    if (map_cpu) {
        void *ptr = mmap(nullptr, buf->size, PROT_READ | PROT_WRITE, MAP_SHARED, dmabuf_fd, 0);
        if (ptr == MAP_FAILED) return -errno;
        buf->cpu_ptr = ptr;
    }
    return 0;
}

static int sync_dmabuf(const hexrt_buf_t *buf, uint64_t flags) {
    if (!buf || buf->dmabuf_fd < 0) return -EINVAL;
    struct dma_buf_sync s;
    s.flags = flags;
    int rc = ioctl(buf->dmabuf_fd, DMA_BUF_IOCTL_SYNC, &s);
    return rc == 0 ? 0 : -errno;
}

int hexrt_buf_sync_begin(const hexrt_buf_t *buf, hexrt_sync_dir_t dir) {
    uint64_t flags = DMA_BUF_SYNC_START;
    if (dir == HEXRT_SYNC_READ)       flags |= DMA_BUF_SYNC_READ;
    else if (dir == HEXRT_SYNC_WRITE) flags |= DMA_BUF_SYNC_WRITE;
    else                              flags |= DMA_BUF_SYNC_RW;
    return sync_dmabuf(buf, flags);
}

int hexrt_buf_sync_end(const hexrt_buf_t *buf, hexrt_sync_dir_t dir) {
    uint64_t flags = DMA_BUF_SYNC_END;
    if (dir == HEXRT_SYNC_READ)       flags |= DMA_BUF_SYNC_READ;
    else if (dir == HEXRT_SYNC_WRITE) flags |= DMA_BUF_SYNC_WRITE;
    else                              flags |= DMA_BUF_SYNC_RW;
    return sync_dmabuf(buf, flags);
}

int hexrt_buf_map_cdsp(hexrt_buf_t *buf, int domain_id) {
    if (!buf || buf->dmabuf_fd < 0) return -EINVAL;
    if (buf->mapped_cdsp && buf->mapped_domain == domain_id) return 0;
    int rc = fastrpc_mmap(domain_id, buf->dmabuf_fd, buf->cpu_ptr, 0, buf->size, FASTRPC_MAP_FD);
    if (rc != 0) return rc;
    buf->mapped_cdsp = true;
    buf->mapped_domain = domain_id;
    return 0;
}

int hexrt_buf_unmap_cdsp(hexrt_buf_t *buf) {
    if (!buf || !buf->mapped_cdsp) return 0;
    int rc = fastrpc_munmap(buf->mapped_domain, buf->dmabuf_fd, buf->cpu_ptr, buf->size);
    buf->mapped_cdsp = false;
    buf->mapped_domain = -1;
    return rc;
}

void hexrt_buf_free(hexrt_buf_t *buf) {
    if (!buf) return;
    if (buf->mapped_cdsp) {
        hexrt_buf_unmap_cdsp(buf);
    }
    if (buf->owns_fd) {
        if (buf->cpu_ptr) munmap(buf->cpu_ptr, buf->size);
        if (buf->dmabuf_fd >= 0) close(buf->dmabuf_fd);
    } else if (buf->cpu_ptr && buf->dmabuf_fd >= 0) {
        /* Imported buffers only unmap CPU mapping if mapped; rpcmem fallback freed below if needed */
        munmap(buf->cpu_ptr, buf->size);
    }
    buf->cpu_ptr = nullptr;
    buf->dmabuf_fd = -1;
    buf->size = 0;
}

int hexrt_cdsp_open(hexrt_cdsp_session_t *sess, const char *uri, bool unsigned_pd) {
    if (!sess || !uri) return -EINVAL;
    memset(sess, 0, sizeof(*sess));
    ensure_cdsp_env();

    if (unsigned_pd) {
        struct remote_rpc_control_unsigned_module data;
        memset(&data, 0, sizeof(data));
        data.domain = CDSP_DOMAIN_ID;
        data.enable = 1;
        int rc = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, &data, sizeof(data));
        if (rc != 0) return rc;
    }

    remote_handle64 h = 0;
    int rc = remote_handle64_open(uri, &h);
    if (rc != 0) return rc;

    sess->domain_id = CDSP_DOMAIN_ID;
    sess->unsigned_pd = unsigned_pd;
    sess->handle = (uint64_t)h;
    sess->active = true;
    return 0;
}

void hexrt_cdsp_close(hexrt_cdsp_session_t *sess) {
    if (!sess || !sess->active) return;
    if (sess->handle) {
        remote_handle64_close((remote_handle64)sess->handle);
    }
    sess->handle = 0;
    sess->active = false;
}
