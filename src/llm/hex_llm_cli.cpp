/*
 * hex_llm_cli.cpp — hex-llm v2 Bare-Metal Hexagon v73 1.58-Bit / 2-Bit HVX LLM CLI & OpenAI Server
 *
 * Subcommands:
 *   hex-llm run   -m model.hllm -p "prompt" [-n 256] [--temp 0.6] [--chat] [--system "..."]
 *   hex-llm chat  -m model.hllm [--system "..."]
 *   hex-llm bench -m model.hllm [--pp 64] [--tg 64] [--max-seq 2048]
 *   hex-llm serve -m model.hllm [--host 127.0.0.1] [--port 8090] [--max-seq 2048]
 */

#include "hex_llm_runtime.hpp"
#include "hex_llm_server.hpp"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void print_usage() {
    std::fprintf(stderr,
        "hex-llm v2 — Bare-Metal Qualcomm Hexagon (v73/v79/v81) 1.58-Bit / 2-Bit / Q4_0 HMX+HVX LLM Runtime (Zero QAIRT)\n\n"
        "Usage:\n"
        "  hex-llm run   -m <model.hllm> -p <prompt> [options]\n"
        "  hex-llm chat  -m <model.hllm> [options]\n"
        "  hex-llm bench -m <model.hllm> [--pp 64] [--tg 64] [options]\n"
        "  hex-llm serve -m <model.hllm> [--host 127.0.0.1] [--port 8090] [options]\n\n"
        "Options:\n"
        "  -m, --model <path>       Path to packed .hllm model\n"
        "  -p, --prompt <text>      Prompt text (for 'run')\n"
        "  -n, --max-tokens <N>     Max tokens to generate (default: 256)\n"
        "  --chat                   Apply chat template to prompt (for 'run')\n"
        "  --system <text>          System prompt (for 'chat' / '--chat')\n"
        "  --temp <float>           Temperature (0 = greedy, default: 0.6)\n"
        "  --top-p <float>          Top-p nucleus sampling (default: 0.9)\n"
        "  --top-k <int>            Top-k sampling (default: 40)\n"
        "  --repeat-penalty <float> Repetition penalty (default: 1.1)\n"
        "  --seed <uint64>          RNG seed (default: 42)\n"
        "  --max-seq <int>          KV cache max sequence length (alias: --ctx-size, default: up to 4096 FP16 / 16384 Q8)\n"
        "  --ctx-size <int>         Alias for --max-seq\n"
        "  --kv-q8                  Use symmetric INT8 (Q8_0) KV cache (~2x memory reduction, enables up to 16K ctx)\n"
        "  --threads <1..4>         Hexagon HVX hardware threads (default: 4)\n"
        "  --host <ip>              Bind host for 'serve' (default: 127.0.0.1)\n"
        "  --port <port>            Bind port for 'serve' (default: 8090)\n"
        "  --alias <name>           Model ID advertised by /v1/models (alias: --model-alias)\n"
        "  --prepared-dir <dir>     Directory holding prepared model.hllm (used when -m is raw HF/GGUF)\n"
        "  --api-key-file <path>    Require Bearer token read from file (recommended for serve)\n"
        "  --api-key <key>          Require literal Bearer token (or HEX_LLM_API_KEY env)\n"
        "  --no-prefix-cache        Disable KV prefix reuse across requests in 'serve'/'chat'\n"
        "  --no-thinking            Disable <think> reasoning on Qwen3/ChatML models (low-latency voice/chat)\n"
        "  --idle-power-ms <ms>     Release CDSP turbo/sleep vote after idle ms in 'serve' (default: 2000, 0=off)\n"
        "  --pp <N>                 Prefill tokens for 'bench' (default: 64)\n"
        "  --tg <N>                 Decode tokens for 'bench' (default: 64)\n"
    );
}

void print_dsp_breakdown(const hexllm::GenerateStats &gs, size_t weight_bytes) {
    int steps = std::max(1, gs.generated_tokens - 1);
    double per_tok_ms = (gs.dsp_total_us / 1000.0) / steps;
    double eff_gbps = per_tok_ms > 0.0 ? ((double)weight_bytes / (per_tok_ms * 1e6)) : 0.0;
    std::fprintf(stderr,
        "\n--- hex-llm v2 Hexagon v73 Telemetry ---\n"
        "  Prompt:  %d tok in %.1f ms (%.1f tok/s)\n"
        "  Decode:  %d tok in %.1f ms (%.2f tok/s | %.2f ms/tok DSP | Eff BW=%.1f GB/s)\n"
        "  DSP/tok: gemv=%.2fms | lm_head=%.2fms | attn=%.2fms | lut=%.2fms | norm=%.2fms | rope=%.2fms | ffn=%.2fms\n",
        gs.prompt_tokens, gs.prefill_ms, gs.prefill_tps,
        gs.generated_tokens, gs.decode_ms, gs.decode_tps, per_tok_ms, eff_gbps,
        (gs.dsp_gemv_us   / 1000.0) / steps,
        (gs.dsp_lmhead_us / 1000.0) / steps,
        (gs.dsp_attn_us   / 1000.0) / steps,
        (gs.dsp_lut_us    / 1000.0) / steps,
        (gs.dsp_norm_us   / 1000.0) / steps,
        (gs.dsp_rope_us   / 1000.0) / steps,
        (gs.dsp_ffn_us    / 1000.0) / steps);
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    std::string cmd = argv[1];
    if (cmd == "-h" || cmd == "--help") {
        print_usage();
        return 0;
    }

    std::string model_path;
    std::string prepared_dir;
    std::string prompt;
    std::string system_prompt = "You are a helpful, concise assistant running bare-metal on a Qualcomm Hexagon v73 NPU.";
    bool use_chat = false;
    bool kv_q8 = false;
    uint32_t max_seq = 0;
    uint32_t n_threads = 4;
    int pp_tokens = 64;
    int tg_tokens = 64;

    hexllm::GenerateConfig gc{};
    hexllm::ServerConfig sc{};

    for (int i = 2; i < argc; i++) {
        std::string a = argv[i];
        auto need = [&](const char *flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", flag);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "-m" || a == "--model")                 model_path = need(a.c_str());
        else if (a == "-p" || a == "--prompt")           prompt = need(a.c_str());
        else if (a == "-n" || a == "--max-tokens")       gc.max_tokens = std::stoi(need(a.c_str()));
        else if (a == "--chat")                          use_chat = true;
        else if (a == "--system")                        system_prompt = need(a.c_str());
        else if (a == "--temp")                          gc.sampler.temperature = std::stof(need(a.c_str()));
        else if (a == "--top-p")                         gc.sampler.top_p = std::stof(need(a.c_str()));
        else if (a == "--top-k")                         gc.sampler.top_k = std::stoi(need(a.c_str()));
        else if (a == "--repeat-penalty")                gc.sampler.repeat_penalty = std::stof(need(a.c_str()));
        else if (a == "--seed")                          gc.sampler.seed = std::stoull(need(a.c_str()));
        else if (a == "--max-seq" || a == "--ctx-size")  max_seq = (uint32_t)std::stoul(need(a.c_str()));
        else if (a == "--kv-q8")                         kv_q8 = true;
        else if (a == "--threads")                       n_threads = (uint32_t)std::stoul(need(a.c_str()));
        else if (a == "--host")                          sc.host = need(a.c_str());
        else if (a == "--port")                          sc.port = std::stoi(need(a.c_str()));
        else if (a == "--model-alias" || a == "--alias") sc.model_alias = need(a.c_str());
        else if (a == "--prepared-dir")                  prepared_dir = need(a.c_str());
        else if (a == "--api-key-file")                  sc.api_key_file = need(a.c_str());
        else if (a == "--api-key")                       sc.api_key = need(a.c_str());
        else if (a == "--no-prefix-cache")               sc.prefix_cache = false;
        else if (a == "--no-thinking")                   sc.enable_thinking = false;
        else if (a == "--idle-power-ms")                 sc.idle_power_ms = std::stoi(need(a.c_str()));
        else if (a == "--pp")                            pp_tokens = std::stoi(need(a.c_str()));
        else if (a == "--tg")                            tg_tokens = std::stoi(need(a.c_str()));
        else {
            std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
            return 1;
        }
    }

    if (!prepared_dir.empty()) {
        /* If -m was omitted or points to raw weights (not a .hllm file), prefer prepared_dir. */
        bool is_hllm = model_path.size() >= 5 &&
                       model_path.compare(model_path.size() - 5, 5, ".hllm") == 0;
        if (model_path.empty() || !is_hllm) {
            model_path = prepared_dir;
        }
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "Error: -m <model.hllm> (or --prepared-dir <dir>) is required.\n");
        return 1;
    }

    hexllm::Runtime rt;
    hexllm::LlmRuntimeConfig rt_cfg{};
    rt_cfg.max_seq_override = max_seq;
    rt_cfg.n_threads        = n_threads;
    rt_cfg.kv_q8            = kv_q8;
    if (!rt.load(model_path, rt_cfg)) {
        return 1;
    }

    if (cmd == "serve") {
        sc.default_sampler = gc.sampler;
        return hexllm::run_openai_server(rt, sc);
    }

    if (cmd == "bench") {
        std::vector<int32_t> ptoks(pp_tokens);
        int32_t bos = rt.tokenizer().bos_id() >= 0 ? rt.tokenizer().bos_id() : 1;
        for (int i = 0; i < pp_tokens; i++) ptoks[i] = (i == 0) ? bos : ((i * 131 + 17) % (int32_t)rt.header().vocab_size);

        rt.reset_kv();
        /* Warmup 1 token */
        rt.forward_tokens(ptoks.data(), 1, 0, true, nullptr);
        rt.reset_kv();

        /* Prefill benchmark */
        auto t_pp0 = Clock::now();
        hexrt_llm_fwd_stats_t pp_st{};
        uint32_t pos = 0;
        const float *logits = nullptr;
        for (int off = 0; off < pp_tokens; off += 64) {
            uint32_t n = (uint32_t)std::min(64, pp_tokens - off);
            bool last = (off + (int)n == pp_tokens);
            hexrt_llm_fwd_stats_t s{};
            logits = rt.forward_tokens(ptoks.data() + off, n, pos, last, &s);
            if (!logits && last) return 1;
            pp_st.t_total_us  += s.t_total_us;
            pp_st.t_embd_us   += s.t_embd_us;
            pp_st.t_gemv_us   += s.t_gemv_us;
            pp_st.t_lut_us    += s.t_lut_us;
            pp_st.t_norm_us   += s.t_norm_us;
            pp_st.t_rope_us   += s.t_rope_us;
            pp_st.t_attn_us   += s.t_attn_us;
            pp_st.t_ffn_us    += s.t_ffn_us;
            pp_st.t_lmhead_us += s.t_lmhead_us;
            pos += n;
        }
        double pp_ms  = ms_since(t_pp0);
        double pp_tps = 1000.0 * pp_tokens / pp_ms;

        /* Decode benchmark */
        hexllm::GenerateStats gs{};
        gs.prompt_tokens = pp_tokens;
        gs.prefill_ms    = pp_ms;
        gs.prefill_tps   = pp_tps;

        auto t_tg0 = Clock::now();
        int32_t tok = 0;
        for (int i = 0; i < tg_tokens; i++) {
            float best = logits[0]; tok = 0;
            for (uint32_t v = 1; v < rt.header().vocab_size; v++) {
                if (logits[v] > best) { best = logits[v]; tok = (int32_t)v; }
            }
            if (i + 1 >= tg_tokens) break;
            hexrt_llm_fwd_stats_t st{};
            logits = rt.forward_tokens(&tok, 1, pos++, true, &st);
            gs.dsp_gemv_us   += st.t_gemv_us;
            gs.dsp_lut_us    += st.t_lut_us;
            gs.dsp_norm_us   += st.t_norm_us;
            gs.dsp_rope_us   += st.t_rope_us;
            gs.dsp_attn_us   += st.t_attn_us;
            gs.dsp_ffn_us    += st.t_ffn_us;
            gs.dsp_lmhead_us += st.t_lmhead_us;
            gs.dsp_total_us  += st.t_total_us;
        }
        gs.generated_tokens = tg_tokens;
        gs.decode_ms        = ms_since(t_tg0);
        gs.decode_tps       = 1000.0 * (tg_tokens - 1) / gs.decode_ms;

        std::printf("===============================================================================\n");
        std::printf("  hex-llm v2 Benchmark: %s (Bare-Metal Hexagon v%u HVX, Zero QAIRT)\n",
                    rt.header().model_name, rt.hwinfo().arch_version);
        std::printf("===============================================================================\n");
        print_dsp_breakdown(gs, rt.total_weight_bytes());
        std::fprintf(stderr,
            "  PP/tok:  gemm=%.2fms | attn=%.2fms | norm=%.2fms | rope=%.2fms | ffn=%.2fms | lm=%.2fms | embd=%.2fms | tot=%.2fms\n",
            (pp_st.t_gemv_us   / 1000.0) / pp_tokens,
            (pp_st.t_attn_us   / 1000.0) / pp_tokens,
            (pp_st.t_norm_us   / 1000.0) / pp_tokens,
            (pp_st.t_rope_us   / 1000.0) / pp_tokens,
            (pp_st.t_ffn_us    / 1000.0) / pp_tokens,
            (pp_st.t_lmhead_us / 1000.0) / pp_tokens,
            (pp_st.t_embd_us   / 1000.0) / pp_tokens,
            (pp_st.t_total_us  / 1000.0) / pp_tokens);
        return 0;
    }

    if (cmd == "run") {
        if (prompt.empty()) {
            std::fprintf(stderr, "Error: -p <prompt> is required for 'run'.\n");
            return 1;
        }
        std::string full_prompt = prompt;
        bool add_bos = (rt.tokenizer().bos_id() >= 0);
        if (use_chat) {
            std::vector<hexllm::ChatMessage> msgs;
            if (!system_prompt.empty()) msgs.push_back({ "system", system_prompt });
            msgs.push_back({ "user", prompt });
            full_prompt = rt.tokenizer().format_chat(msgs, true, sc.enable_thinking);
            add_bos = false;
        }
        auto ptoks = rt.tokenizer().encode(full_prompt, add_bos, true);
        rt.reset_kv();

        hexllm::GenerateStats gs{};
        rt.generate(ptoks, gc, [](const std::string &piece, int32_t) -> bool {
            std::fwrite(piece.data(), 1, piece.size(), stdout);
            std::fflush(stdout);
            return true;
        }, &gs, 0);
        std::printf("\n");
        print_dsp_breakdown(gs, rt.total_weight_bytes());
        return 0;
    }

    if (cmd == "chat") {
        std::vector<hexllm::ChatMessage> msgs;
        if (!system_prompt.empty()) msgs.push_back({ "system", system_prompt });
        std::printf("hex-llm v2 interactive chat (%s on bare-metal Hexagon v%u HVX). Type /quit to exit.\n\n",
                    rt.header().model_name, rt.hwinfo().arch_version);

        std::string line;
        while (true) {
            std::printf("you> ");
            std::fflush(stdout);
            if (!std::getline(std::cin, line)) break;
            if (line == "/quit" || line == "/exit") break;
            if (line.empty()) continue;

            msgs.push_back({ "user", line });
            std::string formatted = rt.tokenizer().format_chat(msgs, true, sc.enable_thinking);
            auto ptoks = rt.tokenizer().encode(formatted, false, true);
            if (!sc.prefix_cache) rt.reset_kv();

            std::printf("hex> ");
            std::fflush(stdout);
            hexllm::GenerateStats gs{};
            std::string reply = rt.generate(ptoks, gc, [](const std::string &piece, int32_t) -> bool {
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
                return true;
            }, &gs, 0, sc.prefix_cache);
            std::printf("\n[%.1f tok/s | %d tok | cached %d/%d]\n\n",
                        gs.decode_tps, gs.generated_tokens, gs.cached_tokens, gs.prompt_tokens);
            msgs.push_back({ "assistant", reply });
        }
        return 0;
    }

    std::fprintf(stderr, "Unknown subcommand: %s\n", cmd.c_str());
    print_usage();
    return 1;
}
