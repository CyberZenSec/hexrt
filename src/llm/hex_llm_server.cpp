#include "hex_llm_server.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <mutex>
#include <netinet/in.h>
#include <sstream>
#include <sys/socket.h>
#include <unistd.h>
#include <variant>

namespace hexllm {

namespace {

std::atomic<bool> g_stop_server{false};

void on_signal(int) {
    g_stop_server.store(true, std::memory_order_relaxed);
}

std::string trim_http_ws(const std::string &s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) a++;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) b--;
    return s.substr(a, b - a);
}

bool constant_time_equal(const std::string &a, const std::string &b) {
    const size_t max_len = std::max(a.size(), b.size());
    volatile uint8_t diff = (a.size() != b.size()) ? 1u : 0u;
    for (size_t i = 0; i < max_len; i++) {
        uint8_t ca = (i < a.size()) ? (uint8_t)a[i] : 0u;
        uint8_t cb = (i < b.size()) ? (uint8_t)b[i] : 0u;
        diff |= (uint8_t)(ca ^ cb);
    }
    return diff == 0u;
}

/* ============================================================================
 * Minimal Self-Contained JSON Parser & Escaper (zero external dependencies)
 * ============================================================================ */

struct JsonVal {
    using Object = std::map<std::string, JsonVal>;
    using Array  = std::vector<JsonVal>;
    std::variant<std::nullptr_t, bool, double, std::string, Array, Object> v = nullptr;

    bool is_null()   const { return std::holds_alternative<std::nullptr_t>(v); }
    bool is_bool()   const { return std::holds_alternative<bool>(v); }
    bool is_num()    const { return std::holds_alternative<double>(v); }
    bool is_str()    const { return std::holds_alternative<std::string>(v); }
    bool is_array()  const { return std::holds_alternative<Array>(v); }
    bool is_object() const { return std::holds_alternative<Object>(v); }

    bool as_bool(bool def = false) const { return is_bool() ? std::get<bool>(v) : def; }
    double as_num(double def = 0.0) const { return is_num() ? std::get<double>(v) : def; }
    const std::string &as_str() const {
        static const std::string empty;
        return is_str() ? std::get<std::string>(v) : empty;
    }
    const Array &as_array() const {
        static const Array empty;
        return is_array() ? std::get<Array>(v) : empty;
    }
    const Object &as_object() const {
        static const Object empty;
        return is_object() ? std::get<Object>(v) : empty;
    }
    const JsonVal *get(const std::string &k) const {
        if (!is_object()) return nullptr;
        const auto &o = std::get<Object>(v);
        auto it = o.find(k);
        return it == o.end() ? nullptr : &it->second;
    }
};

struct JsonParser {
    const std::string &s;
    size_t i = 0;

    void ws() { while (i < s.size() && std::isspace((unsigned char)s[i])) i++; }

    bool parse(JsonVal &out) {
        ws();
        if (i >= s.size()) return false;
        char c = s[i];
        if (c == '{') return parse_obj(out);
        if (c == '[') return parse_arr(out);
        if (c == '"') { std::string str; if (!parse_str(str)) return false; out.v = std::move(str); return true; }
        if (c == 't' && s.compare(i, 4, "true") == 0)  { i += 4; out.v = true; return true; }
        if (c == 'f' && s.compare(i, 5, "false") == 0) { i += 5; out.v = false; return true; }
        if (c == 'n' && s.compare(i, 4, "null") == 0)  { i += 4; out.v = nullptr; return true; }
        if (c == '-' || std::isdigit((unsigned char)c)) return parse_num(out);
        return false;
    }

    bool parse_str(std::string &out) {
        if (i >= s.size() || s[i] != '"') return false;
        i++;
        out.clear();
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= s.size()) return false;
                char e = s[i++];
                switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (i + 4 > s.size()) return false;
                    unsigned int cp = 0;
                    if (std::sscanf(s.c_str() + i, "%4x", &cp) != 1) return false;
                    i += 4;
                    if (cp < 0x80) out.push_back((char)cp);
                    else if (cp < 0x800) {
                        out.push_back((char)(0xC0 | (cp >> 6)));
                        out.push_back((char)(0x80 | (cp & 0x3F)));
                    } else {
                        out.push_back((char)(0xE0 | (cp >> 12)));
                        out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                        out.push_back((char)(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_num(JsonVal &out) {
        char *end = nullptr;
        double val = std::strtod(s.c_str() + i, &end);
        if (end == s.c_str() + i) return false;
        i = (size_t)(end - s.c_str());
        out.v = val;
        return true;
    }

    bool parse_arr(JsonVal &out) {
        i++; /* '[' */
        JsonVal::Array arr;
        ws();
        if (i < s.size() && s[i] == ']') { i++; out.v = std::move(arr); return true; }
        while (i < s.size()) {
            JsonVal elem;
            if (!parse(elem)) return false;
            arr.push_back(std::move(elem));
            ws();
            if (i < s.size() && s[i] == ',') { i++; continue; }
            if (i < s.size() && s[i] == ']') { i++; out.v = std::move(arr); return true; }
            return false;
        }
        return false;
    }

    bool parse_obj(JsonVal &out) {
        i++; /* '{' */
        JsonVal::Object obj;
        ws();
        if (i < s.size() && s[i] == '}') { i++; out.v = std::move(obj); return true; }
        while (i < s.size()) {
            ws();
            std::string key;
            if (!parse_str(key)) return false;
            ws();
            if (i >= s.size() || s[i] != ':') return false;
            i++;
            JsonVal val;
            if (!parse(val)) return false;
            obj[std::move(key)] = std::move(val);
            ws();
            if (i < s.size() && s[i] == ',') { i++; continue; }
            if (i < s.size() && s[i] == '}') { i++; out.v = std::move(obj); return true; }
            return false;
        }
        return false;
    }
};

std::string json_escape(const std::string &s) {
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

bool send_all(int fd, const void *data, size_t len) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    while (len > 0) {
        ssize_t n = send(fd, p, len, MSG_NOSIGNAL);
        if (n <= 0) return false;
        p += n;
        len -= (size_t)n;
    }
    return true;
}

void send_http_json(int fd, int status, const char *status_text, const std::string &body,
                    const char *extra_headers = nullptr) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
    if (extra_headers && extra_headers[0]) {
        oss << extra_headers;
    }
    oss << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    std::string resp = oss.str();
    send_all(fd, resp.data(), resp.size());
}

void send_sse_headers(int fd) {
    const char *hdr =
        "HTTP/1.1 200 OK\r\n"
        "Content-Type: text/event-stream\r\n"
        "Cache-Control: no-cache\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "Connection: close\r\n\r\n";
    send_all(fd, hdr, std::strlen(hdr));
}

bool read_http_request(int fd, std::string &method, std::string &path,
                       std::map<std::string, std::string> &headers, std::string &body) {
    std::string buf;
    char tmp[4096];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
        buf.append(tmp, (size_t)n);
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > 1024 * 1024) return false;
    }

    std::string hdrs = buf.substr(0, hdr_end);
    body = buf.substr(hdr_end + 4);

    std::istringstream iss(hdrs);
    std::string version;
    if (!(iss >> method >> path >> version)) return false;

    /* Strip query string from path */
    size_t qpos = path.find('?');
    if (qpos != std::string::npos) path.resize(qpos);

    headers.clear();
    size_t content_len = 0;
    std::string line;
    std::getline(iss, line);
    while (std::getline(iss, line)) {
        size_t colon = line.find(':');
        if (colon == std::string::npos) continue;
        std::string key = trim_http_ws(line.substr(0, colon));
        for (auto &ch : key) ch = (char)std::tolower((unsigned char)ch);
        std::string val = trim_http_ws(line.substr(colon + 1));
        if (!key.empty()) headers[key] = val;
        if (key == "content-length") {
            content_len = (size_t)std::strtoull(val.c_str(), nullptr, 10);
        }
    }

    static constexpr size_t kMaxBodyBytes = 8u * 1024u * 1024u;
    if (content_len > kMaxBodyBytes) return false;

    while (body.size() < content_len) {
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        body.append(tmp, (size_t)n);
        if (body.size() > kMaxBodyBytes) return false;
    }
    if (body.size() > content_len) body.resize(content_len);
    return true;
}

bool extract_messages_from_obj(const JsonVal &req, std::vector<ChatMessage> &cm) {
    const auto *msgs = req.get("messages");
    if (!msgs || !msgs->is_array()) return false;
    cm.clear();
    for (const auto &m : msgs->as_array()) {
        if (!m.is_object()) continue;
        const auto *r = m.get("role");
        const auto *c = m.get("content");
        if (!r || !r->is_str() || !c) continue;
        if (c->is_str()) {
            cm.push_back({ r->as_str(), c->as_str() });
        } else if (c->is_array()) {
            std::string joined;
            for (const auto &part : c->as_array()) {
                if (!part.is_object()) continue;
                const auto *pt = part.get("type");
                const auto *tx = part.get("text");
                if (tx && tx->is_str() && (!pt || !pt->is_str() || pt->as_str() == "text")) {
                    if (!joined.empty()) joined.push_back('\n');
                    joined += tx->as_str();
                }
            }
            cm.push_back({ r->as_str(), std::move(joined) });
        }
    }
    return true;
}

GenerateConfig parse_gen_config(const JsonVal &j, const SamplerConfig &default_sampler) {
    GenerateConfig gc{};
    gc.sampler = default_sampler;
    if (const auto *v = j.get("max_tokens"))            gc.max_tokens = std::max(1, (int)v->as_num(256));
    if (const auto *v = j.get("max_completion_tokens")) gc.max_tokens = std::max(1, (int)v->as_num(256));
    if (const auto *v = j.get("temperature"))           gc.sampler.temperature = (float)v->as_num(default_sampler.temperature);
    if (const auto *v = j.get("top_p"))                 gc.sampler.top_p = (float)v->as_num(default_sampler.top_p);
    if (const auto *v = j.get("min_p"))                 gc.sampler.min_p = (float)v->as_num(default_sampler.min_p);
    if (const auto *v = j.get("top_k"))                 gc.sampler.top_k = (int)v->as_num(default_sampler.top_k);
    if (const auto *v = j.get("repetition_penalty"))    gc.sampler.repeat_penalty = (float)v->as_num(default_sampler.repeat_penalty);
    if (const auto *v = j.get("seed"))                  gc.sampler.seed = (uint64_t)v->as_num((double)default_sampler.seed);
    if (const auto *v = j.get("stop")) {
        if (v->is_str()) gc.stop_strings.push_back(v->as_str());
        else if (v->is_array()) {
            for (const auto &e : v->as_array()) if (e.is_str()) gc.stop_strings.push_back(e.as_str());
        }
    }
    return gc;
}

} // namespace

bool load_api_key_from_file(const std::string &path, std::string &key_out, std::string &err_out) {
    std::ifstream in(path, std::ios::in | std::ios::binary);
    if (!in) {
        err_out = "Failed to open API key file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    std::string raw = ss.str();
    while (!raw.empty() && (raw.back() == '\n' || raw.back() == '\r')) {
        raw.pop_back();
    }
    if (raw.empty()) {
        err_out = "API key file is empty: " + path;
        return false;
    }
    if (raw.find('\n') != std::string::npos || raw.find('\r') != std::string::npos) {
        err_out = "API key file contains multiple lines: " + path;
        return false;
    }
    key_out = std::move(raw);
    return true;
}

bool verify_bearer_auth(const std::string &expected_key, const std::string &auth_header) {
    if (expected_key.empty()) return true;
    std::string trimmed = trim_http_ws(auth_header);
    if (trimmed.size() < 7) return false;
    std::string scheme = trimmed.substr(0, 7);
    for (auto &ch : scheme) ch = (char)std::tolower((unsigned char)ch);
    if (scheme != "bearer ") return false;
    std::string token = trim_http_ws(trimmed.substr(7));
    if (token.empty()) return false;
    return constant_time_equal(expected_key, token);
}

bool extract_chat_messages_json(const std::string &body, std::vector<ChatMessage> &out) {
    JsonVal req;
    JsonParser parser{ body, 0 };
    if (!parser.parse(req) || !req.is_object()) return false;
    return extract_messages_from_obj(req, out);
}

int run_openai_server(Runtime &rt, const ServerConfig &cfg) {
    std::string active_key;
    if (!cfg.api_key_file.empty()) {
        std::string err;
        if (!load_api_key_from_file(cfg.api_key_file, active_key, err)) {
            std::fprintf(stderr, "[hex-llm] %s\n", err.c_str());
            return 1;
        }
    } else if (!cfg.api_key.empty()) {
        active_key = cfg.api_key;
    } else if (const char *env_key = std::getenv("HEX_LLM_API_KEY"); env_key && env_key[0]) {
        active_key = env_key;
    }

    signal(SIGPIPE, SIG_IGN);
    struct sigaction sa{};
    sa.sa_handler = on_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; /* No SA_RESTART so accept() unblocks immediately on SIGINT/SIGTERM */
    sigaction(SIGINT,  &sa, nullptr);
    sigaction(SIGTERM, &sa, nullptr);
    g_stop_server.store(false, std::memory_order_relaxed);

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) {
        std::perror("[hex-llm] socket");
        return 1;
    }
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct timeval tv{};
    tv.tv_sec = 0;
    tv.tv_usec = 250000; /* 250ms accept timeout fallback */
    setsockopt(srv, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)cfg.port);
    if (inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "[hex-llm] Invalid bind host: %s\n", cfg.host.c_str());
        close(srv);
        return 1;
    }
    if (bind(srv, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        std::perror("[hex-llm] bind");
        close(srv);
        return 1;
    }
    if (listen(srv, 16) != 0) {
        std::perror("[hex-llm] listen");
        close(srv);
        return 1;
    }

    const std::string model_id = cfg.model_alias.empty() ? std::string(rt.header().model_name) : cfg.model_alias;
    std::fprintf(stderr,
        "[hex-llm] OpenAI-compatible server listening on http://%s:%d\n"
        "[hex-llm]   model=%s | backend=bare-metal-hexagon-v73-hvx (zero QAIRT) | auth=%s | prefix_cache=%s | idle_power=%dms\n"
        "[hex-llm]   endpoints: GET /health, GET /v1/models, POST /v1/completions, POST /v1/chat/completions\n",
        cfg.host.c_str(), cfg.port, model_id.c_str(),
        active_key.empty() ? "disabled" : "bearer",
        cfg.prefix_cache ? "on" : "off",
        cfg.idle_power_ms);

    std::mutex rt_mtx;
    uint64_t req_seq = 0;
    auto last_infer = std::chrono::steady_clock::now();

    while (!g_stop_server.load(std::memory_order_relaxed)) {
        if (cfg.idle_power_ms > 0 && rt.is_power_active()) {
            auto idle_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               std::chrono::steady_clock::now() - last_infer)
                               .count();
            if (idle_ms >= cfg.idle_power_ms) {
                std::lock_guard<std::mutex> lk(rt_mtx);
                rt.set_power_active(false);
            }
        }

        int cfd = accept(srv, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR && g_stop_server.load(std::memory_order_relaxed)) break;
            continue;
        }

        /* Blocking socket timeout on client */
        struct timeval ctv{};
        ctv.tv_sec = 30;
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &ctv, sizeof(ctv));

        std::string method, path, body;
        std::map<std::string, std::string> headers;
        if (!read_http_request(cfd, method, path, headers, body)) {
            close(cfd);
            continue;
        }

        if (method == "OPTIONS") {
            send_http_json(cfd, 200, "OK", "{}");
            close(cfd);
            continue;
        }

        if (method == "GET" && path == "/health") {
            std::ostringstream oss;
            oss << "{\"status\":\"ok\","
                << "\"backend\":\"bare-metal-hexagon-v73-hvx\","
                << "\"qairt\":false,"
                << "\"model\":\"" << json_escape(model_id) << "\","
                << "\"hvx_units\":" << rt.hwinfo().hvx_units_128b << ","
                << "\"vtcm_mib\":" << (rt.hwinfo().vtcm_acquired_bytes / (1024.0 * 1024.0)) << ","
                << "\"max_seq\":" << rt.max_seq() << ","
                << "\"power_state\":\"" << (rt.is_power_active() ? "active" : "idle") << "\"}";
            send_http_json(cfd, 200, "OK", oss.str());
            close(cfd);
            continue;
        }

        if (!active_key.empty()) {
            auto it = headers.find("authorization");
            const std::string auth_val = (it == headers.end()) ? std::string() : it->second;
            if (!verify_bearer_auth(active_key, auth_val)) {
                send_http_json(
                    cfd, 401, "Unauthorized",
                    "{\"error\":{\"message\":\"Invalid or missing API key\",\"type\":\"authentication_error\"}}",
                    "WWW-Authenticate: Bearer\r\n");
                close(cfd);
                continue;
            }
        }

        if (method == "GET" && path == "/v1/models") {
            long now = (long)std::time(nullptr);
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(model_id)
                << "\",\"object\":\"model\",\"created\":" << now
                << ",\"owned_by\":\"hexrt-bare-metal-v73\"}]}";
            send_http_json(cfd, 200, "OK", oss.str());
            close(cfd);
            continue;
        }

        if (method == "POST" && (path == "/v1/chat/completions" || path == "/v1/completions")) {
            JsonVal req;
            JsonParser parser{ body, 0 };
            if (!parser.parse(req) || !req.is_object()) {
                send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\"}}");
                close(cfd);
                continue;
            }

            const bool is_chat = (path == "/v1/chat/completions");
            const bool stream  = req.get("stream") ? req.get("stream")->as_bool(false) : false;
            GenerateConfig gc  = parse_gen_config(req, cfg.default_sampler);
            gc.cancel_flag     = &g_stop_server;

            std::string prompt;
            bool add_bos = false;
            if (is_chat) {
                std::vector<ChatMessage> cm;
                if (!extract_messages_from_obj(req, cm)) {
                    send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Missing messages array\"}}");
                    close(cfd);
                    continue;
                }
                prompt = rt.tokenizer().format_chat(cm, true);
            } else {
                const auto *pr = req.get("prompt");
                if (!pr || !pr->is_str()) {
                    send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Missing prompt string\"}}");
                    close(cfd);
                    continue;
                }
                prompt  = pr->as_str();
                add_bos = (rt.tokenizer().bos_id() >= 0);
            }

            std::lock_guard<std::mutex> lk(rt_mtx);
            std::vector<int32_t> ptoks = rt.tokenizer().encode(prompt, add_bos, true);
            if (ptoks.empty()) ptoks.push_back(rt.tokenizer().bos_id() >= 0 ? rt.tokenizer().bos_id() : 0);
            if (ptoks.size() >= rt.max_seq()) {
                send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Prompt exceeds max_seq\"}}");
                close(cfd);
                continue;
            }

            if (!cfg.prefix_cache) {
                rt.reset_kv();
            }
            const std::string cid = (is_chat ? "chatcmpl-hex-" : "cmpl-hex-") + std::to_string(++req_seq);
            const long created    = (long)std::time(nullptr);

            if (stream) {
                send_sse_headers(cfd);
                GenerateStats gs{};
                rt.generate(ptoks, gc, [&](const std::string &piece, int32_t) -> bool {
                    std::ostringstream ev;
                    if (is_chat) {
                        ev << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\","
                           << "\"created\":" << created << ",\"model\":\"" << json_escape(model_id) << "\","
                           << "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" << json_escape(piece)
                           << "\"},\"finish_reason\":null}]}\n\n";
                    } else {
                        ev << "data: {\"id\":\"" << cid << "\",\"object\":\"text_completion\","
                           << "\"created\":" << created << ",\"model\":\"" << json_escape(model_id) << "\","
                           << "\"choices\":[{\"index\":0,\"text\":\"" << json_escape(piece)
                           << "\",\"finish_reason\":null}]}\n\n";
                    }
                    std::string s = ev.str();
                    return send_all(cfd, s.data(), s.size());
                }, &gs, 0, cfg.prefix_cache);

                std::ostringstream fin;
                if (is_chat) {
                    fin << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\","
                        << "\"created\":" << created << ",\"model\":\"" << json_escape(model_id) << "\","
                        << "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << gs.finish_reason << "\"}],"
                        << "\"usage\":{\"prompt_tokens\":" << gs.prompt_tokens
                        << ",\"completion_tokens\":" << gs.generated_tokens
                        << ",\"total_tokens\":" << (gs.prompt_tokens + gs.generated_tokens)
                        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << gs.cached_tokens << "}}}\n\n"
                        << "data: [DONE]\n\n";
                } else {
                    fin << "data: {\"id\":\"" << cid << "\",\"object\":\"text_completion\","
                        << "\"created\":" << created << ",\"model\":\"" << json_escape(model_id) << "\","
                        << "\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" << gs.finish_reason << "\"}],"
                        << "\"usage\":{\"prompt_tokens\":" << gs.prompt_tokens
                        << ",\"completion_tokens\":" << gs.generated_tokens
                        << ",\"total_tokens\":" << (gs.prompt_tokens + gs.generated_tokens)
                        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << gs.cached_tokens << "}}}\n\n"
                        << "data: [DONE]\n\n";
                }
                std::string fs = fin.str();
                send_all(cfd, fs.data(), fs.size());
                last_infer = std::chrono::steady_clock::now();
                close(cfd);
                continue;
            }

            GenerateStats gs{};
            std::string text = rt.generate(ptoks, gc, nullptr, &gs, 0, cfg.prefix_cache);
            last_infer = std::chrono::steady_clock::now();

            std::ostringstream resp;
            if (is_chat) {
                resp << "{\"id\":\"" << cid << "\",\"object\":\"chat.completion\","
                     << "\"created\":" << created << ",\"model\":\"" << json_escape(model_id) << "\","
                     << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                     << json_escape(text) << "\"},\"finish_reason\":\"" << gs.finish_reason << "\"}],"
                     << "\"usage\":{\"prompt_tokens\":" << gs.prompt_tokens
                     << ",\"completion_tokens\":" << gs.generated_tokens
                     << ",\"total_tokens\":" << (gs.prompt_tokens + gs.generated_tokens)
                     << ",\"prompt_tokens_details\":{\"cached_tokens\":" << gs.cached_tokens << "}},"
                     << "\"timings\":{\"prefill_ms\":" << gs.prefill_ms
                     << ",\"prefill_tps\":" << gs.prefill_tps
                     << ",\"decode_ms\":" << gs.decode_ms
                     << ",\"decode_tps\":" << gs.decode_tps << "}}";
            } else {
                resp << "{\"id\":\"" << cid << "\",\"object\":\"text_completion\","
                     << "\"created\":" << created << ",\"model\":\"" << json_escape(model_id) << "\","
                     << "\"choices\":[{\"index\":0,\"text\":\"" << json_escape(text)
                     << "\",\"finish_reason\":\"" << gs.finish_reason << "\"}],"
                     << "\"usage\":{\"prompt_tokens\":" << gs.prompt_tokens
                     << ",\"completion_tokens\":" << gs.generated_tokens
                     << ",\"total_tokens\":" << (gs.prompt_tokens + gs.generated_tokens)
                     << ",\"prompt_tokens_details\":{\"cached_tokens\":" << gs.cached_tokens << "}},"
                     << "\"timings\":{\"prefill_ms\":" << gs.prefill_ms
                     << ",\"prefill_tps\":" << gs.prefill_tps
                     << ",\"decode_ms\":" << gs.decode_ms
                     << ",\"decode_tps\":" << gs.decode_tps << "}}";
            }
            send_http_json(cfd, 200, "OK", resp.str());
            close(cfd);
            continue;
        }

        send_http_json(cfd, 404, "Not Found", "{\"error\":{\"message\":\"Endpoint not found\"}}");
        close(cfd);
    }

    close(srv);
    std::fprintf(stderr, "\n[hex-llm] Server stopped cleanly.\n");
    return 0;
}

} // namespace hexllm
