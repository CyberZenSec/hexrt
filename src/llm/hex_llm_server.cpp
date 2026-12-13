#include "hex_llm_server.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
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
    g_stop_server.store(true);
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

void send_http_json(int fd, int status, const char *status_text, const std::string &body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
        << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
        << "Content-Length: " << body.size() << "\r\n"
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

bool read_http_request(int fd, std::string &method, std::string &path, std::string &body) {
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

    size_t content_len = 0;
    std::string line;
    std::getline(iss, line);
    while (std::getline(iss, line)) {
        std::string lower = line;
        for (auto &ch : lower) ch = (char)std::tolower((unsigned char)ch);
        if (lower.rfind("content-length:", 0) == 0) {
            content_len = (size_t)std::strtoull(lower.c_str() + 15, nullptr, 10);
        }
    }

    while (body.size() < content_len) {
        ssize_t n = recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        body.append(tmp, (size_t)n);
    }
    if (body.size() > content_len && content_len > 0) body.resize(content_len);
    return true;
}

GenerateConfig parse_gen_config(const JsonVal &j) {
    GenerateConfig gc{};
    if (const auto *v = j.get("max_tokens"))            gc.max_tokens = std::max(1, (int)v->as_num(256));
    if (const auto *v = j.get("max_completion_tokens")) gc.max_tokens = std::max(1, (int)v->as_num(256));
    if (const auto *v = j.get("temperature"))           gc.sampler.temperature = (float)v->as_num(0.6);
    if (const auto *v = j.get("top_p"))                 gc.sampler.top_p = (float)v->as_num(0.9);
    if (const auto *v = j.get("min_p"))                 gc.sampler.min_p = (float)v->as_num(0.05);
    if (const auto *v = j.get("top_k"))                 gc.sampler.top_k = (int)v->as_num(40);
    if (const auto *v = j.get("repetition_penalty"))    gc.sampler.repeat_penalty = (float)v->as_num(1.1);
    if (const auto *v = j.get("seed"))                  gc.sampler.seed = (uint64_t)v->as_num(42);
    if (const auto *v = j.get("stop")) {
        if (v->is_str()) gc.stop_strings.push_back(v->as_str());
        else if (v->is_array()) {
            for (const auto &e : v->as_array()) if (e.is_str()) gc.stop_strings.push_back(e.as_str());
        }
    }
    return gc;
}

} // namespace

int run_openai_server(Runtime &rt, const ServerConfig &cfg) {
    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT,  on_signal);
    signal(SIGTERM, on_signal);
    g_stop_server.store(false);

    int srv = socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) {
        std::perror("[hex-llm] socket");
        return 1;
    }
    int opt = 1;
    setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct timeval tv{};
    tv.tv_sec = 0;
    tv.tv_usec = 250000; /* 250ms accept timeout so Ctrl-C exits promptly */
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
        "[hex-llm]   model=%s | backend=bare-metal-hexagon-v73-hvx (zero QAIRT)\n"
        "[hex-llm]   endpoints: GET /health, GET /v1/models, POST /v1/completions, POST /v1/chat/completions\n",
        cfg.host.c_str(), cfg.port, model_id.c_str());

    std::mutex rt_mtx;
    uint64_t req_seq = 0;

    while (!g_stop_server.load()) {
        int cfd = accept(srv, nullptr, nullptr);
        if (cfd < 0) continue;

        /* Blocking socket timeout on client */
        struct timeval ctv{};
        ctv.tv_sec = 30;
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &ctv, sizeof(ctv));

        std::string method, path, body;
        if (!read_http_request(cfd, method, path, body)) {
            close(cfd);
            continue;
        }

        if (method == "OPTIONS") {
            send_http_json(cfd, 200, "OK", "{}");
            close(cfd);
            continue;
        }

        if (method == "GET" && (path == "/health" || path == "/")) {
            std::ostringstream oss;
            oss << "{\"status\":\"ok\","
                << "\"backend\":\"bare-metal-hexagon-v73-hvx\","
                << "\"qairt\":false,"
                << "\"model\":\"" << json_escape(model_id) << "\","
                << "\"hvx_units\":" << rt.hwinfo().hvx_units_128b << ","
                << "\"vtcm_mib\":" << (rt.hwinfo().vtcm_acquired_bytes / (1024.0 * 1024.0)) << ","
                << "\"max_seq\":" << rt.max_seq() << "}";
            send_http_json(cfd, 200, "OK", oss.str());
            close(cfd);
            continue;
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
            GenerateConfig gc  = parse_gen_config(req);

            std::string prompt;
            bool add_bos = false;
            if (is_chat) {
                const auto *msgs = req.get("messages");
                if (!msgs || !msgs->is_array()) {
                    send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Missing messages array\"}}");
                    close(cfd);
                    continue;
                }
                std::vector<ChatMessage> cm;
                for (const auto &m : msgs->as_array()) {
                    if (!m.is_object()) continue;
                    const auto *r = m.get("role");
                    const auto *c = m.get("content");
                    if (r && r->is_str() && c && c->is_str()) {
                        cm.push_back({ r->as_str(), c->as_str() });
                    }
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

            rt.reset_kv();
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
                }, &gs, 0);

                std::ostringstream fin;
                if (is_chat) {
                    fin << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\","
                        << "\"created\":" << created << ",\"model\":\"" << json_escape(model_id) << "\","
                        << "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << gs.finish_reason << "\"}]}\n\n"
                        << "data: [DONE]\n\n";
                } else {
                    fin << "data: {\"id\":\"" << cid << "\",\"object\":\"text_completion\","
                        << "\"created\":" << created << ",\"model\":\"" << json_escape(model_id) << "\","
                        << "\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" << gs.finish_reason << "\"}]}\n\n"
                        << "data: [DONE]\n\n";
                }
                std::string fs = fin.str();
                send_all(cfd, fs.data(), fs.size());
                close(cfd);
                continue;
            }

            GenerateStats gs{};
            std::string text = rt.generate(ptoks, gc, nullptr, &gs, 0);

            std::ostringstream resp;
            if (is_chat) {
                resp << "{\"id\":\"" << cid << "\",\"object\":\"chat.completion\","
                     << "\"created\":" << created << ",\"model\":\"" << json_escape(model_id) << "\","
                     << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\""
                     << json_escape(text) << "\"},\"finish_reason\":\"" << gs.finish_reason << "\"}],"
                     << "\"usage\":{\"prompt_tokens\":" << gs.prompt_tokens
                     << ",\"completion_tokens\":" << gs.generated_tokens
                     << ",\"total_tokens\":" << (gs.prompt_tokens + gs.generated_tokens) << "},"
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
                     << ",\"total_tokens\":" << (gs.prompt_tokens + gs.generated_tokens) << "},"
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
