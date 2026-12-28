/*
 * test_hex_llm_server.cpp — Unit tests for hex-llm server auth, JSON content parts,
 * KV prefix cache, OpenAI tool calling, <think> reasoning splitter, enable_thinking:false,
 * and Qwen3 / Llama-3.2 tokenizer chat templates & stop tokens.
 * Runs in CI (ctest -L unit) without Qualcomm SDK or CDSP hardware.
 */

#include "hex_llm_runtime.hpp"
#include "hex_llm_server.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char *msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
        g_failures++;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

/* Build a minimal in-memory .hllm tokenizer blob for unit testing without hardware or model files. */
struct SyntheticTokSpec {
    std::string text;
    uint8_t     flags; /* 1 = special */
};

std::vector<uint8_t> build_tok_blob(const std::vector<SyntheticTokSpec> &entries) {
    std::vector<uint8_t> buf;
    auto append_raw = [&](const void *p, size_t n) {
        const auto *b = static_cast<const uint8_t *>(p);
        buf.insert(buf.end(), b, b + n);
    };

    hllm_tok_header_t hdr{};
    hdr.num_vocab  = static_cast<uint32_t>(entries.size());
    hdr.num_merges = 0;
    append_raw(&hdr, sizeof(hdr));

    for (const auto &e : entries) {
        hllm_tok_entry_t te{};
        te.len   = static_cast<uint16_t>(e.text.size());
        te.flags = e.flags;
        te.pad   = 0;
        te.score = 0.0f;
        append_raw(&te, sizeof(te));
        if (!e.text.empty()) {
            append_raw(e.text.data(), e.text.size());
        }
    }
    return buf;
}

hexllm::Tokenizer make_qwen3_tokenizer() {
    std::vector<SyntheticTokSpec> vocab = {
        { "<|endoftext|>",   1 }, /* 0 */
        { "<|im_start|>",    1 }, /* 1 */
        { "<|im_end|>",      1 }, /* 2 */
        { "<think>",         1 }, /* 3 */
        { "</think>",        1 }, /* 4 */
        { "<tool_call>",     1 }, /* 5 */
        { "</tool_call>",    1 }, /* 6 */
        { "<tool_response>", 1 }, /* 7 */
        { "</tool_response>",1 }, /* 8 */
        { "\xC4\x8A",        0 }, /* 9: GPT-2 unicode for '\n' (U+010A) */
    };
    auto blob = build_tok_blob(vocab);
    hexllm::Tokenizer tok;
    /* Intentionally set only eos=2 (<|im_end|>) and eot=-1 to verify <|endoftext|> is also detected as stop token */
    bool ok = tok.load_from_blob(blob.data(), blob.size(), HLLM_TOK_BYTE_BPE,
                                 -1, 2, -1, 0, "chatml");
    CHECK(ok);
    return tok;
}

hexllm::Tokenizer make_llama3_tokenizer() {
    std::vector<SyntheticTokSpec> vocab = {
        { "<|begin_of_text|>",   1 }, /* 0 */
        { "<|end_of_text|>",     1 }, /* 1 */
        { "<|start_header_id|>", 1 }, /* 2 */
        { "<|end_header_id|>",   1 }, /* 3 */
        { "<|eom_id|>",          1 }, /* 4 */
        { "<|eot_id|>",          1 }, /* 5 */
    };
    auto blob = build_tok_blob(vocab);
    hexllm::Tokenizer tok;
    bool ok = tok.load_from_blob(blob.data(), blob.size(), HLLM_TOK_BYTE_BPE,
                                 0, 1, 5, -1, "llama3");
    CHECK(ok);
    return tok;
}

void test_api_key_file() {
    char tmpl[] = "/tmp/hexrt_key_test_XXXXXX";
    int fd = mkstemp(tmpl);
    CHECK(fd >= 0);
    if (fd < 0) return;
    close(fd);
    std::string path(tmpl);

    /* Valid single-line key with trailing CRLF */
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << "sk-omarchy-test-secret-0123456789abcdef\r\n";
    }
    std::string key, err;
    CHECK(hexllm::load_api_key_from_file(path, key, err));
    CHECK(key == "sk-omarchy-test-secret-0123456789abcdef");

    /* Empty file rejected */
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << "\n";
    }
    key.clear();
    err.clear();
    CHECK(!hexllm::load_api_key_from_file(path, key, err));
    CHECK(!err.empty());

    /* Multi-line file rejected */
    {
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out << "line1\nline2\n";
    }
    key.clear();
    err.clear();
    CHECK(!hexllm::load_api_key_from_file(path, key, err));

    unlink(path.c_str());

    /* Missing file rejected */
    err.clear();
    CHECK(!hexllm::load_api_key_from_file("/tmp/nonexistent-hexrt-key-file-999999", key, err));
    CHECK(!err.empty());
}

void test_bearer_auth() {
    const std::string secret = "omarchy-key-abcdef123456";

    /* Disabled auth accepts anything */
    CHECK(hexllm::verify_bearer_auth("", ""));
    CHECK(hexllm::verify_bearer_auth("", "Bearer whatever"));

    /* Valid Bearer (case-insensitive scheme) */
    CHECK(hexllm::verify_bearer_auth(secret, "Bearer omarchy-key-abcdef123456"));
    CHECK(hexllm::verify_bearer_auth(secret, "bearer omarchy-key-abcdef123456"));
    CHECK(hexllm::verify_bearer_auth(secret, "  BEARER   omarchy-key-abcdef123456  "));

    /* Rejected cases */
    CHECK(!hexllm::verify_bearer_auth(secret, ""));
    CHECK(!hexllm::verify_bearer_auth(secret, "Bearer "));
    CHECK(!hexllm::verify_bearer_auth(secret, "Basic omarchy-key-abcdef123456"));
    CHECK(!hexllm::verify_bearer_auth(secret, "omarchy-key-abcdef123456"));
    CHECK(!hexllm::verify_bearer_auth(secret, "Bearer omarchy-key-abcdef12345"));
    CHECK(!hexllm::verify_bearer_auth(secret, "Bearer omarchy-key-abcdef1234567"));
    CHECK(!hexllm::verify_bearer_auth(secret, "Bearer OMARCHY-KEY-ABCDEF123456"));
}

void test_prefix_match() {
    using V = std::vector<int32_t>;

    /* Empty cache or single-token prompt */
    CHECK(hexllm::compute_prefix_match(V{}, V{1, 2, 3}) == 0);
    CHECK(hexllm::compute_prefix_match(V{1, 2, 3}, V{1}) == 0);
    CHECK(hexllm::compute_prefix_match(V{1, 2, 3}, V{}) == 0);

    /* Partial overlap */
    CHECK(hexllm::compute_prefix_match(V{10, 20, 30, 40}, V{10, 20, 99, 100}) == 2);

    /* Exact match must leave at least 1 token uncached to compute fresh logits */
    CHECK(hexllm::compute_prefix_match(V{10, 20, 30}, V{10, 20, 30}) == 2);

    /* Prompt extends cached conversation */
    CHECK(hexllm::compute_prefix_match(V{10, 20, 30}, V{10, 20, 30, 40, 50}) == 3);

    /* Cache longer than prompt */
    CHECK(hexllm::compute_prefix_match(V{10, 20, 30, 40, 50}, V{10, 20, 30}) == 2);

    /* Diverges at position 0 */
    CHECK(hexllm::compute_prefix_match(V{1, 2, 3}, V{9, 2, 3}) == 0);
}

void test_chat_message_extraction() {
    std::vector<hexllm::ChatMessage> msgs;

    /* Standard string content */
    const std::string s1 =
        "{\"messages\":["
        "{\"role\":\"system\",\"content\":\"Be brief.\"},"
        "{\"role\":\"user\",\"content\":\"Hello\"}"
        "]}";
    CHECK(hexllm::extract_chat_messages_json(s1, msgs));
    CHECK(msgs.size() == 2);
    CHECK(msgs[0].role == "system" && msgs[0].content == "Be brief.");
    CHECK(msgs[1].role == "user" && msgs[1].content == "Hello");

    /* OpenAI content-parts array (used by Pi / OpenCode / modern OpenAI SDKs) */
    const std::string s2 =
        "{\"messages\":["
        "{\"role\":\"user\",\"content\":["
        "{\"type\":\"text\",\"text\":\"Line one\"},"
        "{\"type\":\"text\",\"text\":\"Line two\"}"
        "]}"
        "]}";
    CHECK(hexllm::extract_chat_messages_json(s2, msgs));
    CHECK(msgs.size() == 1);
    CHECK(msgs[0].role == "user");
    CHECK(msgs[0].content == "Line one\nLine two");

    /* Invalid JSON or missing messages */
    CHECK(!hexllm::extract_chat_messages_json("not json", msgs));
    CHECK(!hexllm::extract_chat_messages_json("{\"prompt\":\"hi\"}", msgs));
}

void test_qwen3_and_llama3_templates_and_stops() {
    auto qwen = make_qwen3_tokenizer();
    auto llama = make_llama3_tokenizer();

    /* Stop token verification */
    CHECK(qwen.is_chatml());
    CHECK(qwen.is_stop_token(0)); /* <|endoftext|> */
    CHECK(qwen.is_stop_token(2)); /* <|im_end|> */
    CHECK(!qwen.is_stop_token(1)); /* <|im_start|> */
    CHECK(!qwen.is_stop_token(3)); /* <think> */

    /* Special semantic markup tokens decode cleanly, control tokens remain suppressed */
    CHECK(qwen.decode_token(0).empty());
    CHECK(qwen.decode_token(1).empty());
    CHECK(qwen.decode_token(2).empty());
    CHECK(qwen.decode_token(3) == "<think>");
    CHECK(qwen.decode_token(4) == "</think>");
    CHECK(qwen.decode_token(5) == "<tool_call>");
    CHECK(qwen.decode_token(6) == "</tool_call>");

    CHECK(!llama.is_chatml());
    CHECK(llama.is_stop_token(1)); /* <|end_of_text|> */
    CHECK(llama.is_stop_token(4)); /* <|eom_id|> */
    CHECK(llama.is_stop_token(5)); /* <|eot_id|> */
    CHECK(!llama.is_stop_token(0)); /* <|begin_of_text|> */
    CHECK(llama.decode_token(0).empty());
    CHECK(llama.decode_token(5).empty());

    /* BitNet / Llama-3 exact regression check for system + user + assistant */
    std::vector<hexllm::ChatMessage> basic = {
        { "system", "You are helpful." },
        { "user", "Hi" },
        { "assistant", "Hello!" },
        { "user", "How are you?" }
    };
    const std::string llama_basic = llama.format_chat(basic, true);
    CHECK(llama_basic ==
          "<|begin_of_text|>"
          "<|start_header_id|>system<|end_header_id|>\n\nYou are helpful.<|eot_id|>"
          "<|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|>"
          "<|start_header_id|>assistant<|end_header_id|>\n\nHello!<|eot_id|>"
          "<|start_header_id|>user<|end_header_id|>\n\nHow are you?<|eot_id|>"
          "<|start_header_id|>assistant<|end_header_id|>\n\n");

    /* Multi-turn with assistant tool_calls + consecutive tool responses on Qwen3 & Llama-3.2 */
    hexllm::ChatMessage asst{};
    asst.role = "assistant";
    asst.tool_calls = {
        { "call_hex_0", "get_weather", "{\"city\":\"Rome\"}" },
        { "call_hex_1", "get_weather", "{\"city\":\"Paris\"}" }
    };
    hexllm::ChatMessage t1{};
    t1.role = "tool";
    t1.tool_call_id = "call_hex_0";
    t1.name = "get_weather";
    t1.content = "{\"temp\":22}";
    hexllm::ChatMessage t2{};
    t2.role = "tool";
    t2.tool_call_id = "call_hex_1";
    t2.name = "get_weather";
    t2.content = "{\"temp\":18}";

    std::vector<hexllm::ChatMessage> conv = {
        { "system", "Be concise." },
        { "user", "Weather in Rome and Paris?" },
        asst,
        t1,
        t2
    };

    const std::string qwen_prompt = qwen.format_chat(conv, true, true);
    CHECK(qwen_prompt.find("<|im_start|>assistant\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":\"Rome\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":\"Paris\"}}\n</tool_call><|im_end|>\n") != std::string::npos);
    CHECK(qwen_prompt.find("<|im_start|>user\n<tool_response>\n{\"temp\":22}\n</tool_response>\n<tool_response>\n{\"temp\":18}\n</tool_response><|im_end|>\n<|im_start|>assistant\n") != std::string::npos);

    const std::string llama_tool_prompt = llama.format_chat(conv, true, false);
    CHECK(llama_tool_prompt.find("<|start_header_id|>ipython<|end_header_id|>\n\n{\"temp\":22}<|eot_id|>") != std::string::npos);
    CHECK(llama_tool_prompt.find("<|start_header_id|>ipython<|end_header_id|>\n\n{\"temp\":18}<|eot_id|>") != std::string::npos);
    /* Llama-3.2 must NOT get Qwen3 empty-think prefill when enable_thinking=false */
    CHECK(llama_tool_prompt.find("<think>") == std::string::npos);
}

void test_tool_prompt_serialization() {
    auto qwen = make_qwen3_tokenizer();

    const std::string body_auto = R"({
        "model": "qwen3",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the weather in Rome?"},
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_0", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Rome\"}"}}
            ]},
            {"role": "tool", "tool_call_id": "call_0", "name": "get_weather", "content": "{\"temp_c\": 24}"}
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get current weather for a city",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "days": {"type": "integer"}
                        },
                        "required": ["city"]
                    }
                }
            }
        ],
        "tool_choice": "auto"
    })";

    hexllm::ChatCompletionRequest req{};
    CHECK(hexllm::parse_chat_completion_request(body_auto, req, true));
    CHECK(req.messages.size() == 4);
    CHECK(req.messages[2].role == "assistant");
    CHECK(req.messages[2].content.empty());
    CHECK(req.messages[2].tool_calls.size() == 1);
    CHECK(req.messages[2].tool_calls[0].name == "get_weather");
    CHECK(req.messages[2].tool_calls[0].arguments == "{\"city\":\"Rome\"}");
    CHECK(req.messages[3].role == "tool");
    CHECK(req.messages[3].tool_call_id == "call_0");
    CHECK(req.messages[3].name == "get_weather");
    CHECK(req.tools.size() == 1);
    CHECK(req.tools[0].name == "get_weather");
    CHECK(req.tool_choice.mode == hexllm::ToolChoice::Mode::Auto);

    const std::string prompt_auto = hexllm::build_chat_prompt(qwen, req, true);
    /* Merged into existing system message rather than creating duplicate system turns */
    CHECK(prompt_auto.find("<|im_start|>system\nYou are a helpful assistant.\n\n# Tools") == 0);
    CHECK(prompt_auto.find("<tools>\n") != std::string::npos);
    CHECK(prompt_auto.find("\"name\":\"get_weather\"") != std::string::npos);
    CHECK(prompt_auto.find("</tools>") != std::string::npos);
    CHECK(prompt_auto.find("<tool_call>") != std::string::npos);
    CHECK(prompt_auto.find("<tool_response>\n{\"temp_c\": 24}\n</tool_response>") != std::string::npos);

    /* tool_choice: "none" must omit <tools> injection completely */
    const std::string body_none = R"({
        "messages": [{"role": "user", "content": "Hello"}],
        "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
        "tool_choice": "none"
    })";
    hexllm::ChatCompletionRequest req_none{};
    CHECK(hexllm::parse_chat_completion_request(body_none, req_none, true));
    CHECK(req_none.tool_choice.mode == hexllm::ToolChoice::Mode::None);
    const std::string prompt_none = hexllm::build_chat_prompt(qwen, req_none, true);
    CHECK(prompt_none.find("<tools>") == std::string::npos);
    CHECK(prompt_none.find("ping") == std::string::npos);

    /* tool_choice: {"type":"function","function":{"name":"ping"}} forces specific function */
    const std::string body_fn = R"({
        "messages": [{"role": "user", "content": "Check server"}],
        "tools": [{"type": "function", "function": {"name": "ping", "description": "Ping host", "parameters": {"type": "object"}}}],
        "tool_choice": {"type": "function", "function": {"name": "ping"}}
    })";
    hexllm::ChatCompletionRequest req_fn{};
    CHECK(hexllm::parse_chat_completion_request(body_fn, req_fn, true));
    CHECK(req_fn.tool_choice.mode == hexllm::ToolChoice::Mode::Function);
    CHECK(req_fn.tool_choice.function_name == "ping");
    const std::string prompt_fn = hexllm::build_chat_prompt(qwen, req_fn, true);
    CHECK(prompt_fn.find("<|im_start|>system\n# Tools") == 0);
    CHECK(prompt_fn.find("MUST call the function \"ping\"") != std::string::npos);
}

void test_tool_call_parsing() {
    /* 1. Single call */
    {
        const std::string raw = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}\n</tool_call>";
        auto res = hexllm::parse_tool_calls(raw);
        CHECK(res.tool_calls.size() == 1);
        CHECK(res.content.empty());
        CHECK(res.tool_calls[0].id == "call_hex_0");
        CHECK(res.tool_calls[0].name == "get_weather");
        CHECK(res.tool_calls[0].arguments == "{\"city\":\"Rome\"}");
    }

    /* 2. Multi-call with prose prefix */
    {
        const std::string raw =
            "Checking both cities now.\n"
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}\n</tool_call>\n"
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\", \"days\": 3}}\n</tool_call>";
        auto res = hexllm::parse_tool_calls(raw);
        CHECK(res.tool_calls.size() == 2);
        CHECK(res.content == "Checking both cities now.");
        CHECK(res.tool_calls[0].id == "call_hex_0");
        CHECK(res.tool_calls[0].name == "get_weather");
        CHECK(res.tool_calls[1].id == "call_hex_1");
        CHECK(res.tool_calls[1].name == "get_weather");
        CHECK(res.tool_calls[1].arguments == "{\"city\":\"Tokyo\",\"days\":3}");
    }

    /* 3. Nested JSON object + array + bool + escaped quotes arguments */
    {
        const std::string raw =
            "<tool_call>\n"
            "{\"name\": \"run_query\", \"arguments\": {"
            "\"sql\": \"SELECT * FROM t WHERE x = \\\"{a}\\\"\", "
            "\"opts\": {\"limit\": 10, \"dry_run\": false, \"tags\": [\"prod\", \"fast\"]}"
            "}}\n"
            "</tool_call>";
        auto res = hexllm::parse_tool_calls(raw);
        CHECK(res.tool_calls.size() == 1);
        CHECK(res.content.empty());
        CHECK(res.tool_calls[0].name == "run_query");
        CHECK(res.tool_calls[0].arguments.find("\"limit\":10") != std::string::npos);
        CHECK(res.tool_calls[0].arguments.find("\"dry_run\":false") != std::string::npos);
        CHECK(res.tool_calls[0].arguments.find("\"tags\":[\"prod\",\"fast\"]") != std::string::npos);
    }

    /* 4. Fenced JSON inside <tool_call> and bare fenced JSON fallback */
    {
        const std::string inside_fence =
            "<tool_call>\n```json\n{\"name\": \"calc\", \"arguments\": {\"expr\": \"6*7\"}}\n```\n</tool_call>";
        auto r1 = hexllm::parse_tool_calls(inside_fence);
        CHECK(r1.tool_calls.size() == 1);
        CHECK(r1.tool_calls[0].name == "calc");
        CHECK(r1.tool_calls[0].arguments == "{\"expr\":\"6*7\"}");

        const std::string bare_fence =
            "```json\n{\"name\": \"calc\", \"arguments\": {\"expr\": \"2+2\"}}\n```";
        auto r2 = hexllm::parse_tool_calls(bare_fence);
        CHECK(r2.tool_calls.size() == 1);
        CHECK(r2.content.empty());
        CHECK(r2.tool_calls[0].name == "calc");
        CHECK(r2.tool_calls[0].arguments == "{\"expr\":\"2+2\"}");

        /* Normal JSON code block must NOT be misclassified as a tool call */
        const std::string normal_code =
            "Here is an example:\n```json\n{\"name\": \"Alice\", \"age\": 30}\n```";
        auto r3 = hexllm::parse_tool_calls(normal_code);
        CHECK(r3.tool_calls.empty());
        CHECK(r3.content == normal_code);
    }

    /* 5. Malformed JSON & missing name safe fallback */
    {
        const std::string bad1 = "<tool_call>\n{\"name\": \"broken\", \"arguments\": {not json\n</tool_call>";
        auto r1 = hexllm::parse_tool_calls(bad1);
        CHECK(r1.tool_calls.empty());
        CHECK(r1.content == bad1);

        const std::string bad2 = "<tool_call>\n{\"arguments\": {\"x\": 1}}\n</tool_call>";
        auto r2 = hexllm::parse_tool_calls(bad2);
        CHECK(r2.tool_calls.empty());
        CHECK(r2.content == bad2);

        const std::string truncated = "<tool_call>\n{\"name\": \"cut_off\"";
        auto r3 = hexllm::parse_tool_calls(truncated);
        CHECK(r3.tool_calls.empty());
        CHECK(r3.content == truncated);
    }
}

void test_thinking_and_streaming_state_machine() {
    /* 1. Non-streaming split_thinking */
    {
        auto r1 = hexllm::split_thinking("<think>\nLet me reason step by step.\n</think>\n\nThe answer is 42.");
        CHECK(r1.reasoning_content == "Let me reason step by step.");
        CHECK(r1.content == "The answer is 42.");

        auto r2 = hexllm::split_thinking("<think>\n\n</think>\n\nDirect answer.");
        CHECK(r2.reasoning_content.empty());
        CHECK(r2.content == "Direct answer.");

        auto r3 = hexllm::split_thinking("Plain answer with no think tags.");
        CHECK(r3.reasoning_content.empty());
        CHECK(r3.content == "Plain answer with no think tags.");
    }

    /* 2. Incremental streaming with split tags across chunks + <tool_call> inside and after <think> */
    {
        hexllm::ChatStreamParser parser(true);
        const std::vector<std::string> chunks = {
            "<th",
            "ink>\nI will use ",
            "<tool_call>example</tool_call> format.\n",
            "</thi",
            "nk>\n\n",
            "<tool",
            "_call>\n{\"name\": \"get_time\", ",
            "\"arguments\": {\"tz\": \"UTC\"}}\n</tool",
            "_call>"
        };

        std::string streamed_reasoning;
        std::string streamed_content;
        std::vector<hexllm::ToolCall> streamed_calls;

        for (const auto &ch : chunks) {
            auto d = parser.push(ch);
            /* Raw XML tags must NEVER leak into delta.content */
            CHECK(d.content.find("<tool") == std::string::npos);
            CHECK(d.content.find("<think") == std::string::npos);
            CHECK(d.content.find("</think") == std::string::npos);
            streamed_reasoning += d.reasoning_content;
            streamed_content   += d.content;
            for (auto &tc : d.tool_calls) streamed_calls.push_back(std::move(tc));
        }
        auto tail = parser.finish();
        streamed_reasoning += tail.reasoning_content;
        streamed_content   += tail.content;
        for (auto &tc : tail.tool_calls) streamed_calls.push_back(std::move(tc));

        CHECK(streamed_reasoning == "I will use <tool_call>example</tool_call> format.\n");
        CHECK(streamed_content.empty());
        CHECK(streamed_calls.size() == 1);
        CHECK(parser.tool_call_count() == 1);
        CHECK(streamed_calls[0].id == "call_hex_0");
        CHECK(streamed_calls[0].name == "get_time");
        CHECK(streamed_calls[0].arguments == "{\"tz\":\"UTC\"}");
    }

    /* 3. Single-byte streaming torture test + false-alarm '<' prefixes */
    {
        const std::string full =
            "<there is a <<think>hidden</think>\n\n<toolbox> & "
            "<tool_call>{\"name\":\"a\",\"arguments\":{\"n\":1}}</tool_call>\n"
            "<tool_call>{\"name\":\"b\",\"arguments\":{\"n\":2}}</tool_call> done";
        hexllm::ChatStreamParser parser(true);
        std::string reasoning, content;
        std::vector<hexllm::ToolCall> calls;

        for (size_t i = 0; i < full.size(); i++) {
            auto d = parser.push(full.substr(i, 1));
            reasoning += d.reasoning_content;
            content   += d.content;
            for (auto &tc : d.tool_calls) calls.push_back(std::move(tc));
        }
        auto tail = parser.finish();
        reasoning += tail.reasoning_content;
        content   += tail.content;
        for (auto &tc : tail.tool_calls) calls.push_back(std::move(tc));

        CHECK(reasoning == "hidden");
        CHECK(content == "<there is a <<toolbox> &  done");
        CHECK(calls.size() == 2);
        CHECK(calls[0].id == "call_hex_0" && calls[0].name == "a" && calls[0].arguments == "{\"n\":1}");
        CHECK(calls[1].id == "call_hex_1" && calls[1].name == "b" && calls[1].arguments == "{\"n\":2}");
    }

    /* 4. Non-streaming OpenAI JSON formatting: reasoning_content, content:null, tool_calls, finish_reason */
    {
        hexllm::GenerateStats gs{};
        gs.prompt_tokens = 12;
        gs.generated_tokens = 20;
        gs.finish_reason = "stop";

        const std::string raw =
            "<think>Need weather.</think>\n\n"
            "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Rome\"}}\n</tool_call>";
        const std::string json_tc = hexllm::format_chat_completion_json(
            "chatcmpl-hex-1", 1700000000, "qwen3", raw, true, gs);
        CHECK(json_tc.find("\"content\":null") != std::string::npos);
        CHECK(json_tc.find("\"reasoning_content\":\"Need weather.\"") != std::string::npos);
        CHECK(json_tc.find("\"tool_calls\":[{\"id\":\"call_hex_0\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Rome\\\"}\"}}]") != std::string::npos);
        CHECK(json_tc.find("\"finish_reason\":\"tool_calls\"") != std::string::npos);

        /* When no reasoning is present, reasoning_content must be omitted */
        const std::string json_plain = hexllm::format_chat_completion_json(
            "chatcmpl-hex-2", 1700000000, "qwen3", "<think>\n\n</think>\n\nHi!", false, gs);
        CHECK(json_plain.find("\"content\":\"Hi!\"") != std::string::npos);
        CHECK(json_plain.find("reasoning_content") == std::string::npos);
        CHECK(json_plain.find("tool_calls") == std::string::npos);
        CHECK(json_plain.find("\"finish_reason\":\"stop\"") != std::string::npos);
    }
}

void test_enable_thinking_toggle_and_prefill() {
    auto qwen  = make_qwen3_tokenizer();
    auto llama = make_llama3_tokenizer();

    /* ServerConfig defaults enable_thinking = true */
    hexllm::ServerConfig sc{};
    CHECK(sc.enable_thinking == true);

    /* 1. Top-level enable_thinking: false */
    {
        const std::string body = R"({
            "messages": [{"role": "user", "content": "Say hi"}],
            "enable_thinking": false
        })";
        hexllm::ChatCompletionRequest req{};
        CHECK(hexllm::parse_chat_completion_request(body, req, true));
        CHECK(req.has_enable_thinking == true);
        CHECK(req.enable_thinking == false);

        const std::string prompt = hexllm::build_chat_prompt(qwen, req, true);
        const std::string expected_suffix = "<|im_start|>assistant\n<think>\n\n</think>\n\n";
        CHECK(prompt.size() >= expected_suffix.size() &&
              prompt.compare(prompt.size() - expected_suffix.size(), expected_suffix.size(), expected_suffix) == 0);

        /* Verify Qwen3 tokenizer encodes <think> and </think> as their special token IDs (3 and 4) */
        auto toks = qwen.encode(expected_suffix, false, true);
        bool saw_think_open = false, saw_think_close = false;
        for (int32_t id : toks) {
            if (id == 3) saw_think_open = true;
            if (id == 4) saw_think_close = true;
        }
        CHECK(saw_think_open && saw_think_close);

        /* Llama-3 must NOT get empty-think prefill */
        const std::string llama_prompt = hexllm::build_chat_prompt(llama, req, true);
        CHECK(llama_prompt.find("<think>") == std::string::npos);
    }

    /* 2. chat_template_kwargs: {"enable_thinking": false} */
    {
        const std::string body = R"({
            "messages": [{"role": "user", "content": "Fast reply"}],
            "chat_template_kwargs": {"enable_thinking": false}
        })";
        hexllm::ChatCompletionRequest req{};
        CHECK(hexllm::parse_chat_completion_request(body, req, true));
        CHECK(req.has_enable_thinking == true);
        CHECK(req.enable_thinking == false);

        const std::string prompt = hexllm::build_chat_prompt(qwen, req, true);
        CHECK(prompt.find("<|im_start|>assistant\n<think>\n\n</think>\n\n") != std::string::npos);
    }

    /* 3. Server default false, overridden to true by request */
    {
        const std::string body_default = R"({"messages":[{"role":"user","content":"Hi"}]})";
        hexllm::ChatCompletionRequest req_def{};
        CHECK(hexllm::parse_chat_completion_request(body_default, req_def, false));
        CHECK(req_def.has_enable_thinking == false);
        CHECK(req_def.enable_thinking == false);
        CHECK(hexllm::build_chat_prompt(qwen, req_def, false).find("<think>\n\n</think>\n\n") != std::string::npos);

        const std::string body_override = R"({"messages":[{"role":"user","content":"Hi"}],"enable_thinking":true})";
        hexllm::ChatCompletionRequest req_ov{};
        CHECK(hexllm::parse_chat_completion_request(body_override, req_ov, false));
        CHECK(req_ov.has_enable_thinking == true);
        CHECK(req_ov.enable_thinking == true);
        CHECK(hexllm::build_chat_prompt(qwen, req_ov, false).find("<think>") == std::string::npos);
    }
}

} // namespace

int main() {
    test_api_key_file();
    test_bearer_auth();
    test_prefix_match();
    test_chat_message_extraction();
    test_qwen3_and_llama3_templates_and_stops();
    test_tool_prompt_serialization();
    test_tool_call_parsing();
    test_thinking_and_streaming_state_machine();
    test_enable_thinking_toggle_and_prefill();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_hex_llm_server: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_hex_llm_server: ALL PASS\n");
    return 0;
}
