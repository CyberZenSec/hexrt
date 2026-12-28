#pragma once

#include "hex_llm_runtime.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace hexllm {

struct ServerConfig {
    std::string   host = "127.0.0.1";
    int           port = 8090;
    std::string   model_alias;
    std::string   api_key;              /* Literal Bearer key (--api-key or HEX_LLM_API_KEY) */
    std::string   api_key_file;         /* Path to secret key file (--api-key-file) */
    SamplerConfig default_sampler;      /* Server-level defaults (--temp, --top-p, --top-k, ...) */
    bool          prefix_cache = true;
    int           idle_power_ms = 2000; /* Release CDSP DCVS/sleep_disable after idle ms (0 = off) */
    bool          enable_thinking = true; /* Default reasoning mode for Qwen3 / ChatML models */
};

struct ToolDef {
    std::string name{};
    std::string description{};
    std::string parameters_json = "{}"; /* Canonical JSON schema object */
};

struct ToolChoice {
    enum class Mode { Auto, None, Required, Function };
    Mode        mode = Mode::Auto;
    std::string function_name{}; /* Used when mode == Mode::Function */
};

struct ChatCompletionRequest {
    std::vector<ChatMessage> messages{};
    std::vector<ToolDef>     tools{};
    ToolChoice               tool_choice{};
    bool                     has_enable_thinking = false;
    bool                     enable_thinking = true;
    bool                     stream = false;
};

struct ParsedToolCalls {
    std::string           content{};
    std::vector<ToolCall> tool_calls{};
};

struct SplitThinkingResult {
    std::string reasoning_content{};
    std::string content{};
};

struct ChatStreamDelta {
    std::string           reasoning_content{};
    std::string           content{};
    std::vector<ToolCall> tool_calls{};
};

/* Incremental streaming parser for <think>...</think> and <tool_call>...</tool_call>.
 * Buffers partial tag prefixes across arbitrary token boundaries so raw XML tags
 * never leak into delta.content or delta.reasoning_content. */
class ChatStreamParser {
public:
    explicit ChatStreamParser(bool parse_tools = false) : parse_tools_(parse_tools) {}

    ChatStreamDelta push(const std::string &chunk);
    ChatStreamDelta finish();
    size_t          tool_call_count() const { return next_tool_id_; }

private:
    enum class State { Normal, InThink, InToolCall };

    void drain(ChatStreamDelta &out);
    void emit_content(const std::string &s, ChatStreamDelta &out);
    void emit_reasoning(const std::string &s, ChatStreamDelta &out);

    bool        parse_tools_ = false;
    State       state_ = State::Normal;
    std::string pending_;
    std::string tool_buf_;
    size_t      next_tool_id_ = 0;
    bool        skip_leading_think_nl_ = false;
    bool        skip_leading_content_nl_ = false;
};

/* Pure helpers (unit-tested in CI without CDSP hardware) */
bool load_api_key_from_file(const std::string &path, std::string &key_out, std::string &err_out);
bool verify_bearer_auth(const std::string &expected_key, const std::string &auth_header);
bool extract_chat_messages_json(const std::string &body, std::vector<ChatMessage> &out);

bool parse_chat_completion_request(const std::string &body,
                                   ChatCompletionRequest &out,
                                   bool default_enable_thinking = true);

std::vector<ChatMessage> prepare_chat_messages(const std::vector<ChatMessage> &messages,
                                               const std::vector<ToolDef> &tools,
                                               const ToolChoice &tool_choice);

std::string build_chat_prompt(const Tokenizer &tok,
                              const ChatCompletionRequest &req,
                              bool default_enable_thinking = true);

ParsedToolCalls     parse_tool_calls(const std::string &text, size_t id_offset = 0);
SplitThinkingResult split_thinking(const std::string &text);

std::string format_chat_completion_json(const std::string &id,
                                        long created,
                                        const std::string &model_id,
                                        const std::string &raw_text,
                                        bool allow_tool_calls,
                                        const GenerateStats &gs);

/* Blocking OpenAI-compatible HTTP/1.1 + SSE server (exits cleanly on SIGINT/SIGTERM) */
int run_openai_server(Runtime &rt, const ServerConfig &cfg);

} // namespace hexllm
