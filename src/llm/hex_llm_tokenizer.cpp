#include "hex_llm_tokenizer.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <limits>

namespace hexllm {

namespace {

std::string cp_to_utf8(uint32_t cp) {
    std::string out;
    if (cp < 0x80) {
        out.push_back((char)cp);
    } else if (cp < 0x800) {
        out.push_back((char)(0xC0 | (cp >> 6)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back((char)(0xE0 | (cp >> 12)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        out.push_back((char)(0xF0 | (cp >> 18)));
        out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back((char)(0x80 | (cp & 0x3F)));
    }
    return out;
}

size_t utf8_char_len(unsigned char c) {
    if ((c & 0x80) == 0) return 1;
    if ((c & 0xE0) == 0xC0) return 2;
    if ((c & 0xF0) == 0xE0) return 3;
    if ((c & 0xF8) == 0xF0) return 4;
    return 1;
}

bool is_ascii_letter(unsigned char c) {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

bool is_ascii_digit(unsigned char c) {
    return (c >= '0' && c <= '9');
}

bool is_utf8_letter_start(unsigned char c) {
    return is_ascii_letter(c) || c >= 0xC0;
}

std::string escape_json_str(const std::string &s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
        case '"':  out += "\\\""; break;
        case '\\': out += "\\\\"; break;
        case '\b': out += "\\b";  break;
        case '\f': out += "\\f";  break;
        case '\n': out += "\\n";  break;
        case '\r': out += "\\r";  break;
        case '\t': out += "\\t";  break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                out += buf;
            } else {
                out.push_back((char)c);
            }
        }
    }
    return out;
}

std::string trim_ws(const std::string &s) {
    size_t a = 0;
    while (a < s.size() && std::isspace((unsigned char)s[a])) a++;
    size_t b = s.size();
    while (b > a && std::isspace((unsigned char)s[b - 1])) b--;
    return s.substr(a, b - a);
}

std::string format_assistant_body(const ChatMessage &m) {
    std::string body = m.content;
    for (const auto &tc : m.tool_calls) {
        if (!body.empty() && body.back() != '\n') body.push_back('\n');
        std::string args = trim_ws(tc.arguments);
        std::string args_repr;
        if (args.empty()) {
            args_repr = "{}";
        } else if (args.front() == '{' || args.front() == '[') {
            args_repr = args;
        } else {
            args_repr = "\"" + escape_json_str(args) + "\"";
        }
        body += "<tool_call>\n{\"name\": \"" + escape_json_str(tc.name) +
                "\", \"arguments\": " + args_repr + "}\n</tool_call>";
    }
    return body;
}

} // namespace

void Tokenizer::init_gpt2_byte_tables() {
    bool printable[256]{};
    for (int b = 33; b <= 126; b++) printable[b] = true;
    for (int b = 161; b <= 172; b++) printable[b] = true;
    for (int b = 174; b <= 255; b++) printable[b] = true;

    u8_to_byte_.clear();
    uint32_t n = 0;
    for (int b = 0; b < 256; b++) {
        uint32_t cp = printable[b] ? (uint32_t)b : (256u + n++);
        std::string u8 = cp_to_utf8(cp);
        byte_to_u8_[b] = u8;
        u8_to_byte_[u8] = (uint8_t)b;
    }
}

bool Tokenizer::load_from_blob(const uint8_t *data, size_t len, uint32_t tok_type,
                               int32_t bos, int32_t eos, int32_t eot, int32_t pad,
                               const std::string &chat_template) {
    tok_type_      = tok_type;
    bos_id_        = bos;
    eos_id_        = eos;
    eot_id_        = eot;
    pad_id_        = pad;
    chat_template_ = chat_template.empty() ? "llama3" : chat_template;

    init_gpt2_byte_tables();
    vocab_.clear();
    flags_.clear();
    scores_.clear();
    str_to_id_.clear();
    merges_.clear();
    special_tokens_.clear();
    stop_tokens_.clear();

    if (!data || len < sizeof(hllm_tok_header_t)) return false;

    hllm_tok_header_t hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    size_t off = sizeof(hdr);

    vocab_.resize(hdr.num_vocab);
    flags_.resize(hdr.num_vocab);
    scores_.resize(hdr.num_vocab);
    str_to_id_.reserve(hdr.num_vocab * 2);

    for (uint32_t i = 0; i < hdr.num_vocab; i++) {
        if (off + sizeof(hllm_tok_entry_t) > len) return false;
        hllm_tok_entry_t e{};
        std::memcpy(&e, data + off, sizeof(e));
        off += sizeof(e);
        if (off + e.len > len) return false;
        std::string tok(reinterpret_cast<const char *>(data + off), e.len);
        off += e.len;

        vocab_[i]  = tok;
        flags_[i]  = e.flags;
        scores_[i] = e.score;
        if (!tok.empty()) {
            str_to_id_[tok] = (int32_t)i;
            if (e.flags & 1u) {
                special_tokens_.emplace_back(tok, (int32_t)i);
            }
        }
    }

    /* Sort special tokens longest-first for greedy prefix matching */
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto &a, const auto &b) { return a.first.size() > b.first.size(); });

    merges_.reserve(hdr.num_merges * 2);
    for (uint32_t i = 0; i < hdr.num_merges; i++) {
        if (off + sizeof(hllm_tok_merge_t) > len) return false;
        hllm_tok_merge_t m{};
        std::memcpy(&m, data + off, sizeof(m));
        off += sizeof(m);
        uint64_t key = ((uint64_t)(uint32_t)m.left << 32) | (uint32_t)m.right;
        merges_[key] = { i, m.merged };
    }

    auto add_stop_id = [&](int32_t id) {
        if (id < 0) return;
        for (int32_t existing : stop_tokens_) {
            if (existing == id) return;
        }
        stop_tokens_.push_back(id);
    };
    auto add_stop_str = [&](const char *tok_str) {
        auto it = str_to_id_.find(tok_str);
        if (it != str_to_id_.end()) {
            add_stop_id(it->second);
        }
    };

    add_stop_id(eos_id_);
    add_stop_id(eot_id_);
    if (is_chatml()) {
        add_stop_str("<|im_end|>");
        add_stop_str("<|endoftext|>");
    } else if (chat_template_ != "raw") {
        add_stop_str("<|eot_id|>");
        add_stop_str("<|end_of_text|>");
        add_stop_str("<|eom_id|>");
    }

    return true;
}

std::string Tokenizer::bytes_to_gpt2_unicode(const std::string &raw) const {
    std::string out;
    out.reserve(raw.size() * 2);
    for (unsigned char c : raw) {
        out += byte_to_u8_[c];
    }
    return out;
}

std::string Tokenizer::gpt2_unicode_to_bytes(const std::string &u8) const {
    std::string out;
    out.reserve(u8.size());
    size_t i = 0;
    while (i < u8.size()) {
        size_t clen = utf8_char_len((unsigned char)u8[i]);
        if (i + clen > u8.size()) clen = u8.size() - i;
        std::string ch = u8.substr(i, clen);
        auto it = u8_to_byte_.find(ch);
        if (it != u8_to_byte_.end()) {
            out.push_back((char)it->second);
        } else {
            out += ch;
        }
        i += clen;
    }
    return out;
}

/*
 * Fast Llama-3 / GPT-4 / Qwen2 regex-equivalent pre-tokenizer (zero std::regex overhead):
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)
 *   | [^\r\n\p{L}\p{N}]?\p{L}+
 *   | \p{N}{1,3}
 *   | ?[^\s\p{L}\p{N}]+[\r\n]*
 *   | \s*[\r\n]+
 *   | \s+(?!\S)
 *   | \s+
 */
std::vector<std::string> Tokenizer::pretokenize_byte_bpe(const std::string &s) const {
    std::vector<std::string> pieces;
    const size_t n = s.size();
    size_t i = 0;

    auto match_contraction = [&](size_t pos) -> size_t {
        if (pos >= n || s[pos] != '\'') return 0;
        if (pos + 2 <= n) {
            char c1 = (char)std::tolower((unsigned char)s[pos + 1]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        }
        if (pos + 3 <= n) {
            char c1 = (char)std::tolower((unsigned char)s[pos + 1]);
            char c2 = (char)std::tolower((unsigned char)s[pos + 2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return 3;
        }
        return 0;
    };

    while (i < n) {
        /* 1. Contractions ('s, 't, 're, 've, 'm, 'll, 'd) */
        size_t clen = match_contraction(i);
        if (clen > 0) {
            pieces.push_back(s.substr(i, clen));
            i += clen;
            continue;
        }

        unsigned char c = (unsigned char)s[i];

        /* 2. Digits (1..3 consecutive digits, matching Llama-3 \p{N}{1,3}) */
        if (is_ascii_digit(c)) {
            size_t j = i;
            while (j < n && (j - i) < 3 && is_ascii_digit((unsigned char)s[j])) j++;
            pieces.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }

        /* 3. Optional single non-newline/non-alnum prefix + letters: [^\r\n\p{L}\p{N}]?\p{L}+ */
        if (is_utf8_letter_start(c)) {
            size_t j = i;
            while (j < n && is_utf8_letter_start((unsigned char)s[j])) {
                j += utf8_char_len((unsigned char)s[j]);
            }
            pieces.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }
        if (c != '\r' && c != '\n' && i + 1 < n && is_utf8_letter_start((unsigned char)s[i + 1])) {
            size_t j = i + 1;
            while (j < n && is_utf8_letter_start((unsigned char)s[j])) {
                j += utf8_char_len((unsigned char)s[j]);
            }
            pieces.push_back(s.substr(i, j - i));
            i = j;
            continue;
        }

        /* 4. Newlines: \s*[\r\n]+ or standalone whitespace */
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            /* Check for optional single space + punctuation: ' ' + [^\s\p{L}\p{N}]+[\r\n]* */
            if (c == ' ' && i + 1 < n) {
                unsigned char nx = (unsigned char)s[i + 1];
                if (nx != ' ' && nx != '\t' && nx != '\r' && nx != '\n' &&
                    !is_utf8_letter_start(nx) && !is_ascii_digit(nx)) {
                    size_t j = i + 1;
                    while (j < n) {
                        unsigned char ch = (unsigned char)s[j];
                        if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' ||
                            is_utf8_letter_start(ch) || is_ascii_digit(ch)) break;
                        j++;
                    }
                    while (j < n && (s[j] == '\r' || s[j] == '\n')) j++;
                    pieces.push_back(s.substr(i, j - i));
                    i = j;
                    continue;
                }
            }

            size_t j = i;
            while (j < n && (s[j] == ' ' || s[j] == '\t')) j++;
            if (j < n && (s[j] == '\r' || s[j] == '\n')) {
                while (j < n && (s[j] == '\r' || s[j] == '\n')) j++;
                pieces.push_back(s.substr(i, j - i));
                i = j;
                continue;
            }
            /* \s+(?!\S) | \s+ : if followed by non-space and len > 1, leave last space for next word */
            if (j < n && (j - i) > 1) {
                pieces.push_back(s.substr(i, j - i - 1));
                i = j - 1;
            } else {
                pieces.push_back(s.substr(i, j - i));
                i = j;
            }
            continue;
        }

        /* 5. Punctuation run + trailing newlines */
        size_t j = i;
        while (j < n) {
            unsigned char ch = (unsigned char)s[j];
            if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n' ||
                is_utf8_letter_start(ch) || is_ascii_digit(ch)) break;
            j++;
        }
        while (j < n && (s[j] == '\r' || s[j] == '\n')) j++;
        pieces.push_back(s.substr(i, j - i));
        i = j;
    }

    return pieces;
}

void Tokenizer::encode_bpe_piece(const std::string &piece, std::vector<int32_t> &out) const {
    if (piece.empty()) return;

    std::vector<int32_t> syms;
    if (tok_type_ == HLLM_TOK_BYTE_BPE) {
        /* Map raw bytes -> GPT-2 unicode symbols -> initial token IDs */
        syms.reserve(piece.size());
        for (unsigned char b : piece) {
            auto it = str_to_id_.find(byte_to_u8_[b]);
            if (it != str_to_id_.end()) {
                syms.push_back(it->second);
            }
        }
    } else {
        /* SentencePiece BPE: split into UTF-8 characters (with <0xHH> byte fallback) */
        size_t i = 0;
        while (i < piece.size()) {
            size_t clen = utf8_char_len((unsigned char)piece[i]);
            if (i + clen > piece.size()) clen = piece.size() - i;
            std::string ch = piece.substr(i, clen);
            auto it = str_to_id_.find(ch);
            if (it != str_to_id_.end()) {
                syms.push_back(it->second);
            } else {
                for (size_t k = 0; k < clen; k++) {
                    char hex[8];
                    std::snprintf(hex, sizeof(hex), "<0x%02X>", (unsigned char)piece[i + k]);
                    auto bit = str_to_id_.find(hex);
                    if (bit != str_to_id_.end()) syms.push_back(bit->second);
                }
            }
            i += clen;
        }
    }

    if (syms.size() <= 1) {
        for (int32_t id : syms) out.push_back(id);
        return;
    }

    /* Iteratively apply the lowest-rank (highest-priority) BPE merge */
    while (syms.size() >= 2) {
        uint32_t best_rank = std::numeric_limits<uint32_t>::max();
        size_t   best_pos  = std::numeric_limits<size_t>::max();
        int32_t  best_id   = -1;

        for (size_t i = 0; i + 1 < syms.size(); i++) {
            uint64_t key = ((uint64_t)(uint32_t)syms[i] << 32) | (uint32_t)syms[i + 1];
            auto it = merges_.find(key);
            if (it != merges_.end() && it->second.rank < best_rank) {
                best_rank = it->second.rank;
                best_pos  = i;
                best_id   = it->second.merged_id;
            }
        }

        if (best_pos == std::numeric_limits<size_t>::max()) break;
        syms[best_pos] = best_id;
        syms.erase(syms.begin() + (ptrdiff_t)best_pos + 1);
    }

    for (int32_t id : syms) out.push_back(id);
}

std::vector<int32_t> Tokenizer::encode(const std::string &text, bool add_bos, bool parse_special) const {
    std::vector<int32_t> out;
    if (add_bos && bos_id_ >= 0) {
        out.push_back(bos_id_);
    }
    if (text.empty()) return out;

    /* Split text around special tokens if enabled */
    size_t pos = 0;
    while (pos < text.size()) {
        size_t next_sp_pos = std::string::npos;
        size_t next_sp_len = 0;
        int32_t next_sp_id = -1;

        if (parse_special && !special_tokens_.empty()) {
            for (const auto &sp : special_tokens_) {
                size_t found = text.find(sp.first, pos);
                if (found != std::string::npos) {
                    if (found < next_sp_pos || (found == next_sp_pos && sp.first.size() > next_sp_len)) {
                        next_sp_pos = found;
                        next_sp_len = sp.first.size();
                        next_sp_id  = sp.second;
                    }
                }
            }
        }

        size_t chunk_end = (next_sp_pos == std::string::npos) ? text.size() : next_sp_pos;
        if (chunk_end > pos) {
            std::string seg = text.substr(pos, chunk_end - pos);
            if (tok_type_ == HLLM_TOK_BYTE_BPE) {
                auto pieces = pretokenize_byte_bpe(seg);
                for (const auto &pc : pieces) encode_bpe_piece(pc, out);
            } else {
                /* SentencePiece: replace spaces with U+2581 */
                std::string spm;
                if (pos == 0) spm += "\xE2\x96\x81";
                for (char ch : seg) {
                    if (ch == ' ') spm += "\xE2\x96\x81";
                    else spm.push_back(ch);
                }
                encode_bpe_piece(spm, out);
            }
        }

        if (next_sp_id >= 0) {
            out.push_back(next_sp_id);
            pos = next_sp_pos + next_sp_len;
        } else {
            break;
        }
    }

    return out;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || (size_t)id >= vocab_.size()) return "";
    if (flags_[id] & 1u) {
        const std::string &raw = vocab_[id];
        /* Preserve semantic reasoning/tool markup tokens (Qwen3 added tokens)
         * while suppressing control/template tokens (<|im_start|>, <|im_end|>, <|eot_id|>, etc.). */
        if (raw == "<think>" || raw == "</think>" ||
            raw == "<tool_call>" || raw == "</tool_call>" ||
            raw == "<tool_response>" || raw == "</tool_response>") {
            return raw;
        }
        return "";
    }
    const std::string &raw = vocab_[id];
    if (tok_type_ == HLLM_TOK_BYTE_BPE) {
        return gpt2_unicode_to_bytes(raw);
    }
    /* SentencePiece: replace U+2581 with space, handle <0xHH> byte tokens */
    if (raw.size() == 6 && raw.compare(0, 3, "<0x") == 0 && raw[5] == '>') {
        unsigned int val = 0;
        if (std::sscanf(raw.c_str() + 3, "%02X", &val) == 1) {
            return std::string(1, (char)val);
        }
    }
    std::string out;
    size_t i = 0;
    while (i < raw.size()) {
        if (i + 3 <= raw.size() &&
            (unsigned char)raw[i] == 0xE2 && (unsigned char)raw[i + 1] == 0x96 && (unsigned char)raw[i + 2] == 0x81) {
            out.push_back(' ');
            i += 3;
        } else {
            out.push_back(raw[i++]);
        }
    }
    return out;
}

std::string Tokenizer::decode(const std::vector<int32_t> &ids) const {
    std::string out;
    for (int32_t id : ids) out += decode_token(id);
    return out;
}

bool Tokenizer::is_stop_token(int32_t id) const {
    if (id < 0) return true;
    if (eos_id_ >= 0 && id == eos_id_) return true;
    if (eot_id_ >= 0 && id == eot_id_) return true;
    for (int32_t sid : stop_tokens_) {
        if (sid == id) return true;
    }
    return false;
}

bool Tokenizer::is_special(int32_t id) const {
    if (id < 0 || (size_t)id >= flags_.size()) return false;
    return (flags_[id] & 1u) != 0;
}

bool Tokenizer::is_chatml() const {
    return chat_template_ == "chatml" || chat_template_ == "qwen3" ||
           chat_template_ == "qwen2"  || chat_template_ == "qwen";
}

std::string Tokenizer::format_chat(const std::vector<ChatMessage> &messages,
                                   bool add_generation_prompt,
                                   bool enable_thinking) const {
    std::string out;
    if (is_chatml()) {
        for (size_t i = 0; i < messages.size(); i++) {
            const auto &m = messages[i];
            if (m.role == "tool") {
                const bool prev_is_tool = (i > 0 && messages[i - 1].role == "tool");
                const bool next_is_tool = (i + 1 < messages.size() && messages[i + 1].role == "tool");
                if (!prev_is_tool) {
                    out += "<|im_start|>user\n";
                } else {
                    out += "\n";
                }
                if (m.content.rfind("<tool_response>", 0) == 0) {
                    out += m.content;
                } else {
                    out += "<tool_response>\n" + m.content + "\n</tool_response>";
                }
                if (!next_is_tool) {
                    out += "<|im_end|>\n";
                }
            } else if (m.role == "assistant") {
                out += "<|im_start|>assistant\n" + format_assistant_body(m) + "<|im_end|>\n";
            } else {
                out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
            }
        }
        if (add_generation_prompt) {
            out += "<|im_start|>assistant\n";
            if (!enable_thinking) {
                out += "<think>\n\n</think>\n\n";
            }
        }
    } else if (chat_template_ == "raw") {
        for (const auto &m : messages) {
            out += (m.role == "assistant") ? format_assistant_body(m) : m.content;
        }
    } else {
        /* Exact Llama-3 / Llama-3.2 / BitNet b1.58-2B-4T Instruct template */
        out += "<|begin_of_text|>";
        for (const auto &m : messages) {
            if (m.role == "tool") {
                out += "<|start_header_id|>ipython<|end_header_id|>\n\n" + m.content + "<|eot_id|>";
            } else if (m.role == "assistant") {
                out += "<|start_header_id|>assistant<|end_header_id|>\n\n" + format_assistant_body(m) + "<|eot_id|>";
            } else {
                out += "<|start_header_id|>" + m.role + "<|end_header_id|>\n\n" + m.content + "<|eot_id|>";
            }
        }
        if (add_generation_prompt) {
            out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
        }
    }
    return out;
}

std::string StreamDecoder::push(int32_t id) {
    pending_ += tok_.decode_token(id);
    if (pending_.empty()) return "";

    /* Check if trailing bytes are an incomplete UTF-8 sequence */
    size_t valid_end = 0;
    size_t i = 0;
    while (i < pending_.size()) {
        unsigned char c = (unsigned char)pending_[i];
        size_t need = utf8_char_len(c);
        if (i + need > pending_.size()) break;
        i += need;
        valid_end = i;
    }

    if (valid_end == 0) return "";
    std::string ready = pending_.substr(0, valid_end);
    pending_.erase(0, valid_end);
    return ready;
}

std::string StreamDecoder::flush() {
    std::string out = pending_;
    pending_.clear();
    return out;
}

} // namespace hexllm
