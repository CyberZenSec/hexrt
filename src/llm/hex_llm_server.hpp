#pragma once

#include "hex_llm_runtime.hpp"

#include <string>

namespace hexllm {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int         port = 8090;
    std::string model_alias;
};

/* Blocking OpenAI-compatible HTTP/1.1 + SSE server (exits cleanly on SIGINT/SIGTERM) */
int run_openai_server(Runtime &rt, const ServerConfig &cfg);

} // namespace hexllm
