#ifndef HEXRT_HLLM_FORMAT_H
#define HEXRT_HLLM_FORMAT_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * .hllm v2 — Packed Bare-Metal Hexagon v73 HVX 1.58-Bit / 2-Bit LLM Binary Format
 */

#define HLLM_MAGIC   "HLLM0002"
#define HLLM_VERSION 2u

enum hllm_arch {
    HLLM_ARCH_BITNET = 0,
    HLLM_ARCH_LLAMA  = 1,
    HLLM_ARCH_QWEN2  = 2,
    HLLM_ARCH_QWEN3  = 3,
};

enum hllm_dtype {
    HLLM_DTYPE_F32         = 0, /* float32 */
    HLLM_DTYPE_F16         = 1, /* IEEE fp16 */
    HLLM_DTYPE_Q8_HVX32    = 2, /* int8 [N/32, K/4, 128] vrmpy coalesced */
    HLLM_DTYPE_W2_HVX128   = 3, /* uint8 [N/128, K/4, 128] vlut16 2-bit coalesced */
    HLLM_DTYPE_Q4_0_HVX128 = 4, /* block-32 Q4_0 [N/128, K/32, 2560B] (16B/row nibbles + f32 scales inline) */
};

enum hllm_tok_type {
    HLLM_TOK_NONE     = 0,
    HLLM_TOK_BYTE_BPE = 1, /* GPT-2 / Llama-3 / BitNet / Qwen2 byte-level BPE */
    HLLM_TOK_SPM_BPE  = 2, /* SentencePiece-style BPE ('\xE2\x96\x81' space prefix) */
};

typedef struct hllm_header {
    char     magic[8];            /* "HLLM0002" */
    uint32_t version;             /* 2 */
    uint32_t arch;                /* hllm_arch */

    uint32_t vocab_size;          /* Real vocabulary size */
    uint32_t vocab_padded;        /* Padded to multiple of 128 */
    uint32_t d_model;             /* Hidden dim (multiple of 128) */
    uint32_t n_layers;            /* Number of transformer layers */
    uint32_t n_heads;             /* Query attention heads */
    uint32_t n_kv_heads;          /* Key/Value attention heads */
    uint32_t head_dim;            /* Per-head dimension (64, 128) */
    uint32_t d_ff;                /* FFN intermediate dim (multiple of 128) */

    uint32_t max_seq;             /* Native model context length */
    uint32_t flags;               /* hexrt_llm_flags bitmask */
    float    rope_theta;          /* RoPE base frequency */
    float    rms_norm_eps;        /* RMSNorm epsilon */

    int32_t  bos_token_id;        /* -1 if none */
    int32_t  eos_token_id;        /* -1 if none */
    int32_t  eot_token_id;        /* -1 if none (e.g. <|eot_id|> = 128009 for Llama-3/BitNet) */
    int32_t  pad_token_id;        /* -1 if none */

    uint32_t tok_type;            /* hllm_tok_type */
    uint32_t num_tensors;         /* Number of hllm_tensor_entry_t records */

    uint64_t tok_offset;          /* File offset of tokenizer binary blob */
    uint64_t tok_bytes;           /* Byte length of tokenizer blob */
    uint64_t tensor_table_offset; /* File offset of hllm_tensor_entry_t[] */
    uint64_t data_offset;         /* File offset of aligned tensor data region */
    uint64_t data_bytes;          /* Byte length of tensor data region */

    char     model_name[64];      /* Human-readable model name */
    char     chat_template[32];   /* "llama3", "chatml", "raw" */
    uint8_t  reserved[32];        /* Pad to 256 bytes */
} hllm_header_t;

typedef struct hllm_tensor_entry {
    char     name[32];  /* Null-terminated tensor key */
    uint32_t dtype;     /* hllm_dtype */
    uint32_t reserved;
    uint32_t dim0;      /* Rows (N) */
    uint32_t dim1;      /* Cols (K), or 1 for 1D */
    uint64_t offset;    /* Byte offset from data_offset (128B aligned) */
    uint64_t nbytes;    /* Exact byte size */
} hllm_tensor_entry_t;

/* Tokenizer binary blob header at tok_offset */
typedef struct hllm_tok_header {
    uint32_t num_vocab;
    uint32_t num_merges;
    uint32_t flags;
    uint32_t reserved;
} hllm_tok_header_t;

/* Followed by num_vocab entries of:
 *   struct hllm_tok_entry { uint16_t len; uint8_t flags; uint8_t pad; float score; }
 *   uint8_t bytes[len];
 * Followed by num_merges entries of:
 *   struct hllm_tok_merge { int32_t left; int32_t right; int32_t merged; }
 */
typedef struct hllm_tok_entry {
    uint16_t len;
    uint8_t  flags; /* bit 0 = special token, bit 1 = byte fallback */
    uint8_t  pad;
    float    score;
} hllm_tok_entry_t;

typedef struct hllm_tok_merge {
    int32_t left;
    int32_t right;
    int32_t merged;
} hllm_tok_merge_t;

#ifdef __cplusplus
}
#endif

#endif /* HEXRT_HLLM_FORMAT_H */
