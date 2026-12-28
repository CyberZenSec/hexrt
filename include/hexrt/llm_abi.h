#ifndef HEXRT_LLM_ABI_H
#define HEXRT_LLM_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * hex-llm v2: Bare-Metal Hexagon v73 HVX 128B LLM Skel ABI ("libhexrt_llm_skel.so")
 *
 * Pure bare-metal Hexagon v73 runtime (ZERO QAIRT dependency):
 *   - Persistent multi-bank zero-copy DMA-BUF weight & KV cache mapping (HAP_mmap)
 *   - Persistent 4-thread QuRT HVX 128B worker pool with atomic spin/futex barriers
 *   - Full on-DSP Transformer forward pass in 1 FastRPC kick per token (or prompt batch):
 *       HVX RMSNorm (+ SubLN), HVX AbsMax INT8 + 4-thread VTCM vlut16 LUT build,
 *       HVX 2-bit/1.58-bit vlut16 GEMV (with fused dequant & residual add),
 *       HVX RoPE (NeoX & Normal), HVX GQA Attention over FP16 KV Cache,
 *       HVX ReLU^2-GLU (BitNet b1.58-2B-4T) & SwiGLU (Llama/Qwen),
 *       HVX Q8_0 vrmpy GEMV for lm_head.
 */

#define HEXRT_LLM_SKEL_URI "file:///libhexrt_llm_skel.so?hexrt_llm_skel_handle_invoke&_modver=1.0&_dom=cdsp"

#define HEXRT_LLM_MAX_BANKS       48
#define HEXRT_LLM_MAX_LAYERS      64
#define HEXRT_LLM_MAX_EMBD_SHARDS 8

enum hexrt_llm_method {
    HEXRT_LLM_METHOD_OPEN           = 0, /* FastRPC remote_handle64_open */
    HEXRT_LLM_METHOD_CLOSE          = 1, /* FastRPC remote_handle64_close */
    HEXRT_LLM_METHOD_HWINFO         = 2, /* Query live HVX/VTCM/threads */
    HEXRT_LLM_METHOD_MAP_BANK       = 3, /* Persistent HAP_mmap of DMA-BUF fd -> bank_id */
    HEXRT_LLM_METHOD_UNMAP_BANK     = 4, /* HAP_munmap bank_id */
    HEXRT_LLM_METHOD_INIT_MODEL     = 5, /* Bind model cfg + layer tensor descriptors + KV banks */
    HEXRT_LLM_METHOD_FORWARD_TOKENS = 6, /* 1-kick full-model forward pass for 1..N tokens */
    HEXRT_LLM_METHOD_RESET_KV       = 7, /* Clear/reset KV cache state */
    HEXRT_LLM_METHOD_TEST_OP        = 8, /* Standalone HVX op verification hook */
    HEXRT_LLM_METHOD_SET_POWER      = 9, /* Toggle active turbo DCVS vs idle sleep-allowed power */
};

/* Model architectural flags (bitmask) */
enum hexrt_llm_flags {
    HEXRT_LLM_FLAG_HAS_SUB_NORM = (1u << 0), /* BitNet b1.58 SubLN: attn_sub_norm + ffn_sub_norm */
    HEXRT_LLM_FLAG_ACT_RELU2    = (1u << 1), /* ReLU^2(gate) * up (BitNet); else SiLU(gate) * up */
    HEXRT_LLM_FLAG_ROPE_NEOX    = (1u << 2), /* NeoX half-split RoPE; else Normal interleaved pairs */
    HEXRT_LLM_FLAG_HAS_QKV_BIAS = (1u << 3), /* Optional Q/K/V FP32 biases (e.g. Qwen2) */
    HEXRT_LLM_FLAG_HAS_QK_NORM  = (1u << 4), /* Optional Q/K head RMSNorm (e.g. Qwen3) */
    HEXRT_LLM_FLAG_TIED_EMBD    = (1u << 5), /* lm_head shares packed Q8_0 weights with tok_embd */
    HEXRT_LLM_FLAG_EMBD_F16     = (1u << 6), /* tok_embd stored as row-major FP16 instead of Q8_0 */
    HEXRT_LLM_FLAG_WEIGHTS_Q4_0 = (1u << 7), /* linear projections stored as block-32 Q4_0_HVX128 (inline scales) */
    HEXRT_LLM_FLAG_KV_Q8_0      = (1u << 8), /* per-head per-token symmetric INT8 (Q8_0) KV cache */
};

/* Reference to a tensor living inside a registered persistent DMA-BUF bank */
typedef struct hexrt_llm_buf_ref {
    uint32_t bank_id;   /* 0..HEXRT_LLM_MAX_BANKS-1, or 0xFFFFFFFFu if absent */
    uint32_t offset;    /* Byte offset inside bank (128-byte aligned for HVX tensors) */
} hexrt_llm_buf_ref_t;

#define HEXRT_LLM_BUF_NONE 0xFFFFFFFFu

/* Hardware info returned by HEXRT_LLM_METHOD_HWINFO */
typedef struct hexrt_llm_hwinfo {
    uint32_t hw_threads;
    uint32_t hvx_units_128b;
    uint32_t vtcm_total_bytes;
    uint32_t vtcm_acquired_bytes;
    uint64_t qtimer_us;
    uint32_t arch_version;
    uint32_t max_banks;
} hexrt_llm_hwinfo_t;

/* Request/response for HEXRT_LLM_METHOD_MAP_BANK */
typedef struct hexrt_llm_map_bank_req {
    int32_t  fd;        /* DMA-BUF fd already fastrpc_mmap'd into CDSP domain */
    uint32_t size;      /* Byte size (<= 256 MiB recommended per chunk) */
} hexrt_llm_map_bank_req_t;

typedef struct hexrt_llm_map_bank_resp {
    uint32_t bank_id;   /* Assigned persistent bank slot */
    uint32_t dsp_va;    /* Mapped 32-bit DSP virtual address (diagnostic) */
} hexrt_llm_map_bank_resp_t;

typedef struct hexrt_llm_unmap_bank_req {
    uint32_t bank_id;
    uint32_t reserved;
} hexrt_llm_unmap_bank_req_t;

typedef struct hexrt_llm_power_req {
    uint32_t active;   /* 1 = turbo DCVS + HVX/HMX up; 0 = release DCVS/sleep_disable + HVX/HMX down */
    uint32_t reserved;
} hexrt_llm_power_req_t;

/*
 * Per-layer tensor descriptors (24 * 8 = 192 bytes, 8-byte aligned).
 * Every 2-bit projection has:
 *   - w:      uint8_t[N * (K/4)] packed in HVX 128B-coalesced vlut16 layout:
 *             for nb in [0..N/128), kg in [0..K/4), lane in [0..127]:
 *               byte = (nb * (K/4) + kg) * 128 + lane
 *               bits [1:0]=w(4kg+0), [3:2]=w(4kg+1), [5:4]=w(4kg+2), [7:6]=w(4kg+3)
 *               code 0 -> 0, code 1 -> +1, code 2 -> -1, code 3 -> +2
 *   - s:      float[N] per-row weight scale (128B aligned)
 */
typedef struct hexrt_llm_layer_desc {
    hexrt_llm_buf_ref_t attn_norm;      /* float[d_model] */
    hexrt_llm_buf_ref_t attn_sub_norm;  /* float[d_model] or NONE */
    hexrt_llm_buf_ref_t ffn_norm;       /* float[d_model] */
    hexrt_llm_buf_ref_t ffn_sub_norm;   /* float[d_ff] or NONE */

    hexrt_llm_buf_ref_t wq;             /* 2-bit [n_heads*head_dim, d_model] */
    hexrt_llm_buf_ref_t sq;             /* float[n_heads*head_dim] */
    hexrt_llm_buf_ref_t wk;             /* 2-bit [n_kv_heads*head_dim, d_model] */
    hexrt_llm_buf_ref_t sk;             /* float[n_kv_heads*head_dim] */
    hexrt_llm_buf_ref_t wv;             /* 2-bit [n_kv_heads*head_dim, d_model] */
    hexrt_llm_buf_ref_t sv;             /* float[n_kv_heads*head_dim] */
    hexrt_llm_buf_ref_t wo;             /* 2-bit [d_model, n_heads*head_dim] */
    hexrt_llm_buf_ref_t so;             /* float[d_model] */

    hexrt_llm_buf_ref_t wgate;          /* 2-bit [d_ff, d_model] */
    hexrt_llm_buf_ref_t sgate;          /* float[d_ff] */
    hexrt_llm_buf_ref_t wup;            /* 2-bit [d_ff, d_model] */
    hexrt_llm_buf_ref_t sup;            /* float[d_ff] */
    hexrt_llm_buf_ref_t wdown;          /* 2-bit [d_model, d_ff] */
    hexrt_llm_buf_ref_t sdown;          /* float[d_model] */

    hexrt_llm_buf_ref_t bq;             /* optional float[n_heads*head_dim] or NONE */
    hexrt_llm_buf_ref_t bk;             /* optional float[n_kv_heads*head_dim] or NONE */
    hexrt_llm_buf_ref_t bv;             /* optional float[n_kv_heads*head_dim] or NONE */
    hexrt_llm_buf_ref_t q_norm;         /* optional float[head_dim] or NONE */
    hexrt_llm_buf_ref_t k_norm;         /* optional float[head_dim] or NONE */

    /* Per-layer FP16 KV cache slices (each [max_seq, n_kv_heads, head_dim] uint16_t, shuffled HVX F16) */
    hexrt_llm_buf_ref_t k_cache;
    hexrt_llm_buf_ref_t v_cache;
    hexrt_llm_buf_ref_t _pad;
} hexrt_llm_layer_desc_t;

/* Model config passed to HEXRT_LLM_METHOD_INIT_MODEL */
typedef struct hexrt_llm_model_cfg {
    uint32_t vocab_size;        /* Must be multiple of 128 (padded if needed) */
    uint32_t d_model;           /* Must be multiple of 128 */
    uint32_t n_layers;          /* 1..HEXRT_LLM_MAX_LAYERS */
    uint32_t n_heads;           /* Query heads */
    uint32_t n_kv_heads;        /* KV heads (n_heads % n_kv_heads == 0) */
    uint32_t head_dim;          /* Must be multiple of 64 (e.g. 64, 128) */
    uint32_t d_ff;              /* Must be multiple of 128 */
    uint32_t max_seq;           /* Max sequence length allocated in KV cache */
    uint32_t flags;             /* Bitmask of hexrt_llm_flags */
    uint32_t n_threads;         /* Default 4 */
    float    rope_theta;        /* e.g. 500000.0f for BitNet b1.58-2B-4T */
    float    rms_norm_eps;      /* e.g. 1e-5f */

    /* Global tensors (persistent DMA-BUF refs) */
    /* tok_embd / lm_head sharded across up to HEXRT_LLM_MAX_EMBD_SHARDS chunks
     * so every DMA-BUF stays <= 128 MiB (immune to Snapdragon X Slot-1 256 MiB cap!).
     * Each shard covers `row_count` vocab rows (multiple of 128) starting at `row_start`:
     *   Q8_0 coalesced layout: [row_count/32, d_model/4, 128] int8_t + float[row_count] scales.
     */
    uint32_t            n_embd_shards;
    uint32_t            n_lmhead_shards;
    uint32_t            embd_shard_rows[HEXRT_LLM_MAX_EMBD_SHARDS];
    uint32_t            lmhead_shard_rows[HEXRT_LLM_MAX_EMBD_SHARDS];
    hexrt_llm_buf_ref_t tok_embd[HEXRT_LLM_MAX_EMBD_SHARDS];
    hexrt_llm_buf_ref_t tok_embd_scales[HEXRT_LLM_MAX_EMBD_SHARDS];
    hexrt_llm_buf_ref_t lm_head[HEXRT_LLM_MAX_EMBD_SHARDS];
    hexrt_llm_buf_ref_t lm_head_scales[HEXRT_LLM_MAX_EMBD_SHARDS];

    hexrt_llm_buf_ref_t output_norm;     /* float[d_model] */

    /* Output buffers in persistent DMA-BUF */
    hexrt_llm_buf_ref_t logits_out;      /* float[vocab_size] */
    hexrt_llm_buf_ref_t hidden_out;      /* optional float[d_model] (for debugging/parity) or NONE */
    hexrt_llm_buf_ref_t rope_cos_sin;    /* Precomputed float[max_seq * head_dim] ([cos(h/2), sin(h/2)] per pos) */
} hexrt_llm_model_cfg_t;

/* Request for HEXRT_LLM_METHOD_FORWARD_TOKENS */
typedef struct hexrt_llm_fwd_req {
    uint32_t start_pos;           /* Starting KV cache position */
    uint32_t n_tokens;            /* Number of tokens in token_ids[] */
    uint32_t compute_logits_last; /* 1 = run final norm + lm_head on last token; 0 = KV-fill only */
    uint32_t n_threads;           /* 1..4 (0 = use model default) */
    uint32_t stop_after_layer;    /* 0 = run all layers; 1..n_layers = stop after K layers (for debug) */
    uint32_t reserved;
} hexrt_llm_fwd_req_t;

/* Detailed on-DSP timing & telemetry for HEXRT_LLM_METHOD_FORWARD_TOKENS */
typedef struct hexrt_llm_fwd_stats {
    uint64_t t_total_us;
    uint64_t t_embd_us;
    uint64_t t_norm_us;
    uint64_t t_lut_us;
    uint64_t t_gemv_us;
    uint64_t t_rope_us;
    uint64_t t_attn_us;
    uint64_t t_ffn_us;
    uint64_t t_lmhead_us;
    int32_t  argmax_token;
    float    argmax_logit;
} hexrt_llm_fwd_stats_t;

/* Standalone HVX kernel verification opcodes for HEXRT_LLM_METHOD_TEST_OP */
enum hexrt_llm_test_opcode {
    HEXRT_LLM_TEST_RMSNORM      = 1,
    HEXRT_LLM_TEST_ROPE         = 2,
    HEXRT_LLM_TEST_RELU2_MUL    = 3,
    HEXRT_LLM_TEST_SILU_MUL     = 4,
    HEXRT_LLM_TEST_LUT_GEMV_F32 = 5,
    HEXRT_LLM_TEST_Q8_GEMV_F32  = 6,
    HEXRT_LLM_TEST_GQA_ATTN     = 7,
    HEXRT_LLM_TEST_Q4_GEMV_F32  = 8,
    HEXRT_LLM_TEST_GQA_ATTN_Q8  = 9,
};

typedef struct hexrt_llm_test_params {
    uint32_t opcode;
    uint32_t arg0;      /* N / dim / n_heads */
    uint32_t arg1;      /* K / n_kv_heads */
    uint32_t arg2;      /* head_dim / seq_len / rope_neox */
    uint32_t arg3;      /* pos / flags / add_residual */
    uint32_t n_threads; /* 1..4 */
    float    farg0;     /* eps / rope_theta / scale */
    float    farg1;     /* reserved */
} hexrt_llm_test_params_t;

typedef struct hexrt_llm_test_stats {
    uint64_t dsp_us;
    uint64_t aux_us;
} hexrt_llm_test_stats_t;

#ifdef __cplusplus
}
#endif

#endif /* HEXRT_LLM_ABI_H */
