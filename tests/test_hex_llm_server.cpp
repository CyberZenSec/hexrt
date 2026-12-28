/*
 * test_hex_llm_server.cpp — Unit tests for hex-llm server auth, JSON content parts, and KV prefix cache.
 * Runs in CI (ctest -L unit) without Qualcomm SDK or CDSP hardware.
 */

#include "hex_llm_runtime.hpp"
#include "hex_llm_server.hpp"

#include <cstdio>
#include <cstdlib>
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

} // namespace

int main() {
    test_api_key_file();
    test_bearer_auth();
    test_prefix_match();
    test_chat_message_extraction();
    if (g_failures != 0) {
        std::fprintf(stderr, "test_hex_llm_server: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("test_hex_llm_server: ALL PASS\n");
    return 0;
}
