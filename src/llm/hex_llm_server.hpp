#pragma once

#include "hex_llm_runtime.hpp"

#include <string>
#include <vector>

namespace hexllm {

struct ServerConfig {
    std::string   host = "127.0.0.1";
    int           port = 8090;
    std::string   model_alias;
    std::string   api_key;          /* Literal Bearer key (--api-key or HEX_LLM_API_KEY) */
    std::string   api_key_file;     /* Path to secret key file (--api-key-file) */
    SamplerConfig default_sampler;  /* Server-level defaults (--temp, --top-p, --top-k, ...) */
    bool          prefix_cache = true;
    int           idle_power_ms = 2000; /* Release CDSP DCVS/sleep_disable after idle ms (0 = off) */
};

/* Pure helpers (unit-tested in CI without CDSP hardware) */
bool load_api_key_from_file(const std::string &path, std::string &key_out, std::string &err_out);
bool verify_bearer_auth(const std::string &expected_key, const std::string &auth_header);
bool extract_chat_messages_json(const std::string &body, std::vector<ChatMessage> &out);

/* Blocking OpenAI-compatible HTTP/1.1 + SSE server (exits cleanly on SIGINT/SIGTERM) */
int run_openai_server(Runtime &rt, const ServerConfig &cfg);

} // namespace hexllm
