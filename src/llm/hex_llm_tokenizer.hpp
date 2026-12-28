#pragma once

#include "hexrt/hllm_format.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace hexllm {

struct ToolCall {
    std::string id{};
    std::string name{};
    std::string arguments{}; /* JSON string per OpenAI spec */
};

struct ChatMessage {
    std::string           role{};
    std::string           content{};
    std::string           tool_call_id{}; /* Optional, for role == "tool" */
    std::string           name{};         /* Optional tool/function name */
    std::vector<ToolCall> tool_calls{};   /* Optional, for role == "assistant" */
};

class Tokenizer {
public:
    bool load_from_blob(const uint8_t *data, size_t len, uint32_t tok_type,
                        int32_t bos, int32_t eos, int32_t eot, int32_t pad,
                        const std::string &chat_template);

    std::vector<int32_t> encode(const std::string &text, bool add_bos = false, bool parse_special = true) const;
    std::string decode_token(int32_t id) const;
    std::string decode(const std::vector<int32_t> &ids) const;

    std::string format_chat(const std::vector<ChatMessage> &messages,
                            bool add_generation_prompt = true,
                            bool enable_thinking = true) const;

    bool is_stop_token(int32_t id) const;
    bool is_special(int32_t id) const;
    bool is_chatml() const;
    int32_t bos_id() const { return bos_id_; }
    int32_t eos_id() const { return eos_id_; }
    int32_t eot_id() const { return eot_id_; }
    size_t vocab_size() const { return vocab_.size(); }
    const std::string &chat_template() const { return chat_template_; }

private:
    struct MergeVal {
        uint32_t rank;
        int32_t  merged_id;
    };

    void init_gpt2_byte_tables();
    std::string bytes_to_gpt2_unicode(const std::string &raw) const;
    std::string gpt2_unicode_to_bytes(const std::string &u8) const;
    void encode_bpe_piece(const std::string &piece, std::vector<int32_t> &out) const;
    std::vector<std::string> pretokenize_byte_bpe(const std::string &s) const;

    uint32_t tok_type_ = HLLM_TOK_NONE;
    int32_t  bos_id_   = -1;
    int32_t  eos_id_   = -1;
    int32_t  eot_id_   = -1;
    int32_t  pad_id_   = -1;
    std::string chat_template_ = "llama3";

    std::vector<std::string> vocab_;
    std::vector<uint8_t>     flags_;
    std::vector<float>       scores_;
    std::unordered_map<std::string, int32_t> str_to_id_;
    std::unordered_map<uint64_t, MergeVal>   merges_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_; /* sorted longest-first */
    std::vector<int32_t> stop_tokens_;

    /* Bijective GPT-2 byte <-> UTF-8 string map */
    std::string byte_to_u8_[256];
    std::unordered_map<std::string, uint8_t> u8_to_byte_;
};

/* Incremental UTF-8 safe stream decoder for token-by-token output */
class StreamDecoder {
public:
    explicit StreamDecoder(const Tokenizer &tok) : tok_(tok) {}
    std::string push(int32_t id);
    std::string flush();

private:
    const Tokenizer &tok_;
    std::string pending_;
};

} // namespace hexllm
