#pragma once

#include "hexrt/core.h"
#include "hexrt/hllm_format.h"
#include "hexrt/llm_abi.h"
#include "hex_llm_tokenizer.hpp"

#include <atomic>
#include <cstdint>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace hexllm {

struct SamplerConfig {
    float    temperature    = 0.6f;
    float    top_p          = 0.9f;
    float    min_p          = 0.05f;
    int      top_k          = 40;
    float    repeat_penalty = 1.1f;
    int      repeat_last_n  = 64;
    uint64_t seed           = 42;
};

struct GenerateConfig {
    int                      max_tokens = 256;
    SamplerConfig            sampler;
    std::vector<std::string> stop_strings;
    bool                     ignore_eos = false;
    const std::atomic<bool> *cancel_flag = nullptr;
};

struct GenerateStats {
    int      prompt_tokens     = 0;
    int      cached_tokens     = 0;
    int      generated_tokens  = 0;
    double   prefill_ms        = 0.0;
    double   decode_ms         = 0.0;
    double   prefill_tps       = 0.0;
    double   decode_tps        = 0.0;
    uint64_t dsp_gemv_us       = 0;
    uint64_t dsp_lut_us        = 0;
    uint64_t dsp_norm_us       = 0;
    uint64_t dsp_rope_us       = 0;
    uint64_t dsp_attn_us       = 0;
    uint64_t dsp_ffn_us        = 0;
    uint64_t dsp_lmhead_us     = 0;
    uint64_t dsp_total_us      = 0;
    std::string finish_reason  = "stop";
};

struct LlmRuntimeConfig {
    uint32_t max_seq_override = 0;
    uint32_t n_threads        = 4;
    bool     kv_q8            = false;
};

/* Pure helper: longest common prefix clamped to prompt.size() - 1 (always leaves >=1 token to forward) */
size_t compute_prefix_match(const std::vector<int32_t> &cached, const std::vector<int32_t> &prompt);

class Runtime {
public:
    Runtime();
    ~Runtime();

    Runtime(const Runtime &) = delete;
    Runtime &operator=(const Runtime &) = delete;

    bool load(const std::string &hllm_path, const LlmRuntimeConfig &rt_cfg);
    bool load(const std::string &hllm_path, uint32_t max_seq_override = 0, uint32_t n_threads = 4, bool kv_q8 = false);
    void unload();

    bool reset_kv();
    bool set_power_active(bool active);
    bool is_power_active() const { return power_active_; }

    /* Execute 1..N tokens on bare-metal Hexagon v73 DSP. Returns zero-copy logits pointer if compute_logits_last=true. */
    const float *forward_tokens(const int32_t *tokens, uint32_t n_tokens, uint32_t start_pos,
                                bool compute_logits_last, hexrt_llm_fwd_stats_t *stats_out = nullptr,
                                uint32_t stop_after_layer = 0);

    int32_t sample(const float *logits, const SamplerConfig &sc,
                   const std::vector<int32_t> &history, std::mt19937_64 &rng) const;

    /* High-level streaming generation (reuses matching KV prefix when use_prefix_cache=true and start_pos==0) */
    std::string generate(const std::vector<int32_t> &prompt_tokens,
                         const GenerateConfig &cfg,
                         const std::function<bool(const std::string &piece, int32_t tok_id)> &on_piece,
                         GenerateStats *stats_out = nullptr,
                         uint32_t start_pos = 0,
                         bool use_prefix_cache = false);

    size_t prefix_match_len(const std::vector<int32_t> &prompt_tokens) const {
        return compute_prefix_match(kv_tokens_, prompt_tokens);
    }
    const std::vector<int32_t> &kv_tokens() const { return kv_tokens_; }

    bool is_loaded() const { return loaded_; }
    const hllm_header_t &header() const { return hdr_; }
    const hexrt_llm_hwinfo_t &hwinfo() const { return hw_; }
    const Tokenizer &tokenizer() const { return tok_; }
    uint32_t max_seq() const { return cfg_.max_seq; }
    bool kv_q8() const { return (cfg_.flags & HEXRT_LLM_FLAG_KV_Q8_0) != 0; }
    size_t total_dmabuf_bytes() const { return total_dmabuf_bytes_; }
    size_t total_weight_bytes() const { return total_weight_bytes_; }
    size_t num_banks() const { return banks_.size(); }
    const float *hidden_out_ptr();

private:
    struct MappedBank {
        hexrt_buf_t buf{};
        uint32_t    bank_id = HEXRT_LLM_BUF_NONE;
        uint32_t    dsp_va  = 0;
        size_t      used    = 0;
    };

    bool allocate_bank(size_t size_bytes);
    void *alloc_in_banks(size_t nbytes, hexrt_llm_buf_ref_t &ref_out, size_t max_bank_bytes = 120ull * 1024 * 1024);
    int dsp_invoke(uint32_t method, uint32_t n_in, uint32_t n_out, void *pra);

    void *dl_ = nullptr;
    void *fn_invoke_ = nullptr;
    hexrt_cdsp_session_t sess_{};
    hexrt_llm_hwinfo_t   hw_{};

    bool loaded_ = false;
    bool power_active_ = false;
    bool power_ctrl_supported_ = true;
    hllm_header_t hdr_{};
    hexrt_llm_model_cfg_t cfg_{};
    Tokenizer tok_;

    std::vector<MappedBank> banks_;
    size_t logits_bank_idx_ = 0;
    size_t hidden_bank_idx_ = 0;
    float *logits_cpu_ptr_  = nullptr;
    float *hidden_cpu_ptr_  = nullptr;
    size_t total_dmabuf_bytes_ = 0;
    size_t total_weight_bytes_ = 0;
    std::vector<int32_t> kv_tokens_;
};

} // namespace hexllm
