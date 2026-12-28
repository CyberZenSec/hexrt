#include "hex_llm_server.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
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
 * Minimal Self-Contained JSON Parser, Serializer & Escaper (zero dependencies)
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

std::string json_serialize(const JsonVal &val) {
    if (val.is_null()) return "null";
    if (val.is_bool()) return val.as_bool() ? "true" : "false";
    if (val.is_num()) {
        double d = val.as_num();
        if (!std::isfinite(d)) return "null";
        if (std::trunc(d) == d && std::fabs(d) < 9007199254740992.0) {
            return std::to_string(static_cast<long long>(d));
        }
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.15g", d);
        return std::string(buf);
    }
    if (val.is_str()) {
        return "\"" + json_escape(val.as_str()) + "\"";
    }
    if (val.is_array()) {
        std::string out = "[";
        const auto &arr = val.as_array();
        for (size_t i = 0; i < arr.size(); i++) {
            if (i > 0) out.push_back(',');
            out += json_serialize(arr[i]);
        }
        out.push_back(']');
        return out;
    }
    std::string out = "{";
    const auto &obj = val.as_object();
    bool first = true;
    for (const auto &kv : obj) {
        if (!first) out.push_back(',');
        first = false;
        out += "\"" + json_escape(kv.first) + "\":" + json_serialize(kv.second);
    }
    out.push_back('}');
    return out;
}

bool is_valid_json(const std::string &s) {
    JsonVal tmp;
    JsonParser p{ s, 0 };
    if (!p.parse(tmp)) return false;
    p.ws();
    return p.i == s.size();
}

std::string strip_markdown_fence(const std::string &raw) {
    std::string s = trim_http_ws(raw);
    if (s.size() >= 6 && s.compare(0, 3, "```") == 0) {
        size_t nl = s.find('\n');
        if (nl != std::string::npos) {
            size_t end_fence = s.rfind("```");
            if (end_fence != std::string::npos && end_fence > nl) {
                return trim_http_ws(s.substr(nl + 1, end_fence - (nl + 1)));
            }
        }
    }
    return s;
}

/* Convert one parsed JSON object into a ToolCall.
 * When strict_keys is true (used for bare fenced JSON fallback outside <tool_call>),
 * requires both "name" and "arguments"/"parameters" and rejects unrelated keys. */
bool extract_single_tool_call(const JsonVal &obj, bool strict_keys, size_t id_num, ToolCall &out) {
    if (!obj.is_object()) return false;
    const auto *name_v = obj.get("name");
    if (!name_v || !name_v->is_str() || name_v->as_str().empty()) return false;

    const auto *args_v = obj.get("arguments");
    if (!args_v) args_v = obj.get("parameters");

    if (strict_keys) {
        if (!args_v || (!args_v->is_object() && !args_v->is_str())) return false;
        for (const auto &kv : obj.as_object()) {
            const std::string &k = kv.first;
            if (k != "name" && k != "arguments" && k != "parameters" && k != "id" && k != "type") {
                return false;
            }
        }
    }

    std::string args_json = "{}";
    if (args_v && !args_v->is_null()) {
        if (args_v->is_str()) {
            std::string trimmed = trim_http_ws(args_v->as_str());
            if (trimmed.empty()) {
                args_json = "{}";
            } else if (is_valid_json(trimmed)) {
                args_json = trimmed;
            } else {
                args_json = "\"" + json_escape(args_v->as_str()) + "\"";
            }
        } else {
            args_json = json_serialize(*args_v);
        }
    }

    out.id        = "call_hex_" + std::to_string(id_num);
    out.name      = name_v->as_str();
    out.arguments = std::move(args_json);
    return true;
}

/* Parse a <tool_call> body (possibly fenced, possibly containing 1+ objects or an array) */
bool parse_tool_call_payload(const std::string &raw_payload, bool strict_keys,
                             size_t id_base, std::vector<ToolCall> &calls_out) {
    std::string payload = strip_markdown_fence(raw_payload);
    if (payload.empty()) return false;

    std::vector<ToolCall> local;
    JsonParser p{ payload, 0 };
    p.ws();
    if (p.i >= payload.size()) return false;

    while (p.i < payload.size()) {
        JsonVal val;
        if (!p.parse(val)) return false;
        if (val.is_object()) {
            ToolCall tc;
            if (!extract_single_tool_call(val, strict_keys, id_base + local.size(), tc)) {
                return false;
            }
            local.push_back(std::move(tc));
        } else if (val.is_array()) {
            if (val.as_array().empty()) return false;
            for (const auto &elem : val.as_array()) {
                ToolCall tc;
                if (!extract_single_tool_call(elem, strict_keys, id_base + local.size(), tc)) {
                    return false;
                }
                local.push_back(std::move(tc));
            }
        } else {
            return false;
        }
        p.ws();
    }

    if (local.empty()) return false;
    for (auto &tc : local) calls_out.push_back(std::move(tc));
    return true;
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
        if (!r || !r->is_str()) continue;

        ChatMessage msg{};
        msg.role = r->as_str();

        if (const auto *c = m.get("content")) {
            if (c->is_str()) {
                msg.content = c->as_str();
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
                msg.content = std::move(joined);
            } else if (!c->is_null()) {
                msg.content = json_serialize(*c);
            }
        }

        if (const auto *tcid = m.get("tool_call_id"); tcid && tcid->is_str()) {
            msg.tool_call_id = tcid->as_str();
        }
        if (const auto *nm = m.get("name"); nm && nm->is_str()) {
            msg.name = nm->as_str();
        }
        if (const auto *tcs = m.get("tool_calls"); tcs && tcs->is_array()) {
            for (const auto &item : tcs->as_array()) {
                if (!item.is_object()) continue;
                const auto *fn = item.get("function");
                if (!fn || !fn->is_object()) continue;
                const auto *fname = fn->get("name");
                if (!fname || !fname->is_str() || fname->as_str().empty()) continue;

                ToolCall tc{};
                if (const auto *idv = item.get("id"); idv && idv->is_str()) {
                    tc.id = idv->as_str();
                }
                tc.name = fname->as_str();
                if (const auto *args = fn->get("arguments"); args && !args->is_null()) {
                    tc.arguments = args->is_str() ? args->as_str() : json_serialize(*args);
                } else {
                    tc.arguments = "{}";
                }
                msg.tool_calls.push_back(std::move(tc));
            }
        }

        cm.push_back(std::move(msg));
    }
    return true;
}

bool parse_chat_completion_obj(const JsonVal &req, ChatCompletionRequest &out,
                               bool default_enable_thinking) {
    out = ChatCompletionRequest{};
    out.enable_thinking = default_enable_thinking;

    if (!extract_messages_from_obj(req, out.messages)) {
        return false;
    }

    if (const auto *sv = req.get("stream")) {
        out.stream = sv->as_bool(false);
    }

    /* Tools array: [{"type":"function","function":{"name":...,"description":...,"parameters":{...}}}] */
    if (const auto *tools_v = req.get("tools"); tools_v && tools_v->is_array()) {
        for (const auto &item : tools_v->as_array()) {
            if (!item.is_object()) continue;
            if (const auto *tv = item.get("type"); tv && tv->is_str() && tv->as_str() != "function") {
                continue;
            }
            const auto *fn = item.get("function");
            if (!fn || !fn->is_object()) continue;
            const auto *fname = fn->get("name");
            if (!fname || !fname->is_str() || fname->as_str().empty()) continue;

            ToolDef td{};
            td.name = fname->as_str();
            if (const auto *desc = fn->get("description"); desc && desc->is_str()) {
                td.description = desc->as_str();
            }
            if (const auto *params = fn->get("parameters"); params && !params->is_null()) {
                td.parameters_json = params->is_str() ? params->as_str() : json_serialize(*params);
            } else {
                td.parameters_json = "{}";
            }
            out.tools.push_back(std::move(td));
        }
    }

    /* tool_choice: "auto" | "none" | "required" | {"type":"function","function":{"name":"..."}} */
    if (const auto *tc_v = req.get("tool_choice")) {
        if (tc_v->is_str()) {
            const std::string &mode = tc_v->as_str();
            if (mode == "none")          out.tool_choice.mode = ToolChoice::Mode::None;
            else if (mode == "required") out.tool_choice.mode = ToolChoice::Mode::Required;
            else                         out.tool_choice.mode = ToolChoice::Mode::Auto;
        } else if (tc_v->is_object()) {
            const auto *fn = tc_v->get("function");
            const auto *fname = (fn && fn->is_object()) ? fn->get("name") : nullptr;
            if (fname && fname->is_str() && !fname->as_str().empty()) {
                out.tool_choice.mode = ToolChoice::Mode::Function;
                out.tool_choice.function_name = fname->as_str();
            }
        }
    }

    /* Thinking mode toggle: chat_template_kwargs.enable_thinking and/or top-level enable_thinking */
    if (const auto *kwargs = req.get("chat_template_kwargs"); kwargs && kwargs->is_object()) {
        if (const auto *et = kwargs->get("enable_thinking"); et && et->is_bool()) {
            out.has_enable_thinking = true;
            out.enable_thinking = et->as_bool();
        }
    }
    if (const auto *et = req.get("enable_thinking"); et && et->is_bool()) {
        out.has_enable_thinking = true;
        out.enable_thinking = et->as_bool();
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

std::string build_tools_system_block(const std::vector<ToolDef> &tools, const ToolChoice &tool_choice) {
    std::ostringstream oss;
    oss << "# Tools\n\n"
        << "You may call one or more functions to assist with the user query.\n\n"
        << "You are provided with function signatures within <tools></tools> XML tags:\n"
        << "<tools>\n";
    for (const auto &t : tools) {
        oss << "{\"type\":\"function\",\"function\":{\"name\":\"" << json_escape(t.name) << "\"";
        if (!t.description.empty()) {
            oss << ",\"description\":\"" << json_escape(t.description) << "\"";
        }
        std::string params = trim_http_ws(t.parameters_json);
        if (params.empty() || !is_valid_json(params)) params = "{}";
        oss << ",\"parameters\":" << params << "}}\n";
    }
    oss << "</tools>\n\n"
        << "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
        << "<tool_call>\n"
        << "{\"name\": <function-name>, \"arguments\": <args-json-object>}\n"
        << "</tool_call>";

    if (tool_choice.mode == ToolChoice::Mode::Required) {
        oss << "\n\nYou MUST call at least one of the provided tools in your response using <tool_call></tool_call> tags.";
    } else if (tool_choice.mode == ToolChoice::Mode::Function && !tool_choice.function_name.empty()) {
        oss << "\n\nYou MUST call the function \"" << tool_choice.function_name
            << "\" in your response using <tool_call></tool_call> tags.";
    }
    return oss.str();
}

bool emit_chat_sse_delta(int fd, const std::string &cid, long created, const std::string &model_id,
                         const ChatStreamDelta &d, bool &sent_role, size_t &emitted_tool_calls) {
    auto send_chunk = [&](const std::string &delta_body) -> bool {
        std::ostringstream ev;
        ev << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\","
           << "\"created\":" << created << ",\"model\":\"" << json_escape(model_id) << "\","
           << "\"choices\":[{\"index\":0,\"delta\":{";
        if (!sent_role) {
            ev << "\"role\":\"assistant\",";
            sent_role = true;
        }
        ev << delta_body << "},\"finish_reason\":null}]}\n\n";
        std::string s = ev.str();
        return send_all(fd, s.data(), s.size());
    };

    if (!d.reasoning_content.empty()) {
        if (!send_chunk("\"reasoning_content\":\"" + json_escape(d.reasoning_content) + "\"")) {
            return false;
        }
    }
    if (!d.content.empty()) {
        if (!send_chunk("\"content\":\"" + json_escape(d.content) + "\"")) {
            return false;
        }
    }
    for (const auto &tc : d.tool_calls) {
        const size_t idx = emitted_tool_calls++;
        std::ostringstream tcb;
        tcb << "\"tool_calls\":[{\"index\":" << idx
            << ",\"id\":\"" << json_escape(tc.id) << "\""
            << ",\"type\":\"function\""
            << ",\"function\":{\"name\":\"" << json_escape(tc.name) << "\""
            << ",\"arguments\":\"" << json_escape(tc.arguments) << "\"}}]";
        if (!send_chunk(tcb.str())) {
            return false;
        }
    }
    return true;
}

} // namespace

/* ============================================================================
 * ChatStreamParser: Incremental <think> + <tool_call> State Machine
 * ============================================================================ */

void ChatStreamParser::emit_content(const std::string &s, ChatStreamDelta &out) {
    if (s.empty()) return;
    size_t start = 0;
    if (skip_leading_content_nl_) {
        while (start < s.size() && (s[start] == '\r' || s[start] == '\n')) start++;
        if (start < s.size()) {
            skip_leading_content_nl_ = false;
        }
    }
    if (start < s.size()) {
        out.content.append(s, start, std::string::npos);
    }
}

void ChatStreamParser::emit_reasoning(const std::string &s, ChatStreamDelta &out) {
    if (s.empty()) return;
    size_t start = 0;
    if (skip_leading_think_nl_) {
        while (start < s.size() && (s[start] == '\r' || s[start] == '\n')) start++;
        if (start < s.size()) {
            skip_leading_think_nl_ = false;
        }
    }
    if (start < s.size()) {
        out.reasoning_content.append(s, start, std::string::npos);
    }
}

void ChatStreamParser::drain(ChatStreamDelta &out) {
    static constexpr const char kThinkOpen[]  = "<think>";
    static constexpr const char kThinkClose[] = "</think>";
    static constexpr const char kToolOpen[]   = "<tool_call>";
    static constexpr const char kToolClose[]  = "</tool_call>";

    while (!pending_.empty()) {
        if (state_ == State::InToolCall) {
            tool_buf_ += pending_;
            pending_.clear();

            size_t end_pos = tool_buf_.find(kToolClose);
            if (end_pos == std::string::npos) {
                break; /* Wait for closing </tool_call> */
            }
            const size_t block_end = end_pos + sizeof(kToolClose) - 1;
            std::string block = tool_buf_.substr(0, block_end);
            std::string rest  = tool_buf_.substr(block_end);
            tool_buf_.clear();
            state_ = State::Normal;

            ParsedToolCalls parsed = parse_tool_calls(block, next_tool_id_);
            if (!parsed.tool_calls.empty()) {
                next_tool_id_ += parsed.tool_calls.size();
                for (auto &tc : parsed.tool_calls) {
                    out.tool_calls.push_back(std::move(tc));
                }
                skip_leading_content_nl_ = true;
            } else {
                /* Malformed JSON inside <tool_call>...</tool_call>: safe fallback to content */
                emit_content(block, out);
            }
            pending_ = std::move(rest);
            continue;
        }

        const char *tags[2];
        size_t tag_lens[2];
        int num_tags = 0;
        if (state_ == State::Normal) {
            tags[num_tags]     = kThinkOpen;
            tag_lens[num_tags] = sizeof(kThinkOpen) - 1;
            num_tags++;
            if (parse_tools_) {
                tags[num_tags]     = kToolOpen;
                tag_lens[num_tags] = sizeof(kToolOpen) - 1;
                num_tags++;
            }
        } else { /* State::InThink */
            tags[num_tags]     = kThinkClose;
            tag_lens[num_tags] = sizeof(kThinkClose) - 1;
            num_tags++;
        }

        size_t lt = pending_.find('<');
        if (lt == std::string::npos) {
            if (state_ == State::InThink) emit_reasoning(pending_, out);
            else                          emit_content(pending_, out);
            pending_.clear();
            break;
        }
        if (lt > 0) {
            std::string prefix = pending_.substr(0, lt);
            pending_.erase(0, lt);
            if (state_ == State::InThink) emit_reasoning(prefix, out);
            else                          emit_content(prefix, out);
        }

        /* Now pending_[0] == '<'. Check exact match with any active tag. */
        int matched = -1;
        for (int t = 0; t < num_tags; t++) {
            if (pending_.size() >= tag_lens[t] &&
                pending_.compare(0, tag_lens[t], tags[t]) == 0) {
                matched = t;
                break;
            }
        }
        if (matched >= 0) {
            pending_.erase(0, tag_lens[matched]);
            if (state_ == State::Normal) {
                if (matched == 0) {
                    state_ = State::InThink;
                    skip_leading_think_nl_ = true;
                } else {
                    state_ = State::InToolCall;
                    tool_buf_ = kToolOpen;
                }
            } else { /* matched </think> */
                state_ = State::Normal;
                skip_leading_content_nl_ = true;
            }
            continue;
        }

        /* Check whether pending_ is a strict prefix of any active tag. */
        bool is_prefix = false;
        for (int t = 0; t < num_tags; t++) {
            if (pending_.size() < tag_lens[t] &&
                std::strncmp(tags[t], pending_.data(), pending_.size()) == 0) {
                is_prefix = true;
                break;
            }
        }
        if (is_prefix) {
            break; /* Hold partial tag until next chunk */
        }

        /* Not a match and not a prefix: emit '<' and keep scanning. */
        if (state_ == State::InThink) emit_reasoning(pending_.substr(0, 1), out);
        else                          emit_content(pending_.substr(0, 1), out);
        pending_.erase(0, 1);
    }
}

ChatStreamDelta ChatStreamParser::push(const std::string &chunk) {
    ChatStreamDelta out{};
    if (chunk.empty()) return out;
    pending_ += chunk;
    drain(out);
    return out;
}

ChatStreamDelta ChatStreamParser::finish() {
    ChatStreamDelta out{};
    drain(out);

    if (state_ == State::InToolCall) {
        tool_buf_ += pending_;
        pending_.clear();
        if (!tool_buf_.empty()) {
            ParsedToolCalls parsed = parse_tool_calls(tool_buf_, next_tool_id_);
            if (!parsed.tool_calls.empty()) {
                next_tool_id_ += parsed.tool_calls.size();
                for (auto &tc : parsed.tool_calls) {
                    out.tool_calls.push_back(std::move(tc));
                }
            } else {
                emit_content(tool_buf_, out);
            }
            tool_buf_.clear();
        }
        state_ = State::Normal;
    } else if (!pending_.empty()) {
        if (state_ == State::InThink) emit_reasoning(pending_, out);
        else                          emit_content(pending_, out);
        pending_.clear();
    }
    return out;
}

/* ============================================================================
 * Public Pure Helpers
 * ============================================================================ */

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

bool parse_chat_completion_request(const std::string &body,
                                   ChatCompletionRequest &out,
                                   bool default_enable_thinking) {
    JsonVal req;
    JsonParser parser{ body, 0 };
    if (!parser.parse(req) || !req.is_object()) return false;
    return parse_chat_completion_obj(req, out, default_enable_thinking);
}

std::vector<ChatMessage> prepare_chat_messages(const std::vector<ChatMessage> &messages,
                                               const std::vector<ToolDef> &tools,
                                               const ToolChoice &tool_choice) {
    if (tools.empty() || tool_choice.mode == ToolChoice::Mode::None) {
        return messages;
    }
    std::string tool_block = build_tools_system_block(tools, tool_choice);
    std::vector<ChatMessage> out = messages;
    if (!out.empty() && out.front().role == "system") {
        if (!out.front().content.empty()) {
            out.front().content += "\n\n";
        }
        out.front().content += tool_block;
    } else {
        ChatMessage sys{};
        sys.role = "system";
        sys.content = std::move(tool_block);
        out.insert(out.begin(), std::move(sys));
    }
    return out;
}

std::string build_chat_prompt(const Tokenizer &tok,
                              const ChatCompletionRequest &req,
                              bool default_enable_thinking) {
    const bool thinking = req.has_enable_thinking ? req.enable_thinking : default_enable_thinking;
    std::vector<ChatMessage> prepared = prepare_chat_messages(req.messages, req.tools, req.tool_choice);
    return tok.format_chat(prepared, true, thinking);
}

ParsedToolCalls parse_tool_calls(const std::string &text, size_t id_offset) {
    static constexpr const char kOpen[]  = "<tool_call>";
    static constexpr const char kClose[] = "</tool_call>";
    static constexpr size_t kOpenLen  = sizeof(kOpen) - 1;
    static constexpr size_t kCloseLen = sizeof(kClose) - 1;

    ParsedToolCalls res{};
    std::string remaining;
    size_t pos = 0;
    bool saw_tag = false;

    while (pos < text.size()) {
        size_t open_pos = text.find(kOpen, pos);
        if (open_pos == std::string::npos) {
            remaining.append(text, pos, std::string::npos);
            break;
        }
        saw_tag = true;
        remaining.append(text, pos, open_pos - pos);

        size_t body_start = open_pos + kOpenLen;
        size_t close_pos = text.find(kClose, body_start);
        if (close_pos == std::string::npos) {
            /* Unclosed <tool_call>: attempt strict parse to EOF; fallback safely to raw text */
            std::string tail_body = text.substr(body_start);
            if (!parse_tool_call_payload(tail_body, false, id_offset + res.tool_calls.size(), res.tool_calls)) {
                remaining.append(text, open_pos, std::string::npos);
            }
            pos = text.size();
            break;
        }

        std::string inner = text.substr(body_start, close_pos - body_start);
        if (!parse_tool_call_payload(inner, false, id_offset + res.tool_calls.size(), res.tool_calls)) {
            /* Malformed JSON inside <tool_call>...</tool_call>: preserve safely in content */
            remaining.append(text, open_pos, (close_pos + kCloseLen) - open_pos);
        }
        pos = close_pos + kCloseLen;
    }

    /* Fallback: bare fenced JSON tool call block when no <tool_call> tags were emitted */
    if (!saw_tag && res.tool_calls.empty()) {
        std::string fallback_rem;
        size_t fpos = 0;
        while (fpos < text.size()) {
            size_t fence_start = text.find("```", fpos);
            if (fence_start == std::string::npos) {
                fallback_rem.append(text, fpos, std::string::npos);
                break;
            }
            size_t header_nl = text.find('\n', fence_start + 3);
            if (header_nl == std::string::npos) {
                fallback_rem.append(text, fpos, std::string::npos);
                break;
            }
            size_t fence_end = text.find("```", header_nl + 1);
            if (fence_end == std::string::npos) {
                fallback_rem.append(text, fpos, std::string::npos);
                break;
            }

            fallback_rem.append(text, fpos, fence_start - fpos);
            std::string body = text.substr(header_nl + 1, fence_end - (header_nl + 1));
            if (!parse_tool_call_payload(body, true, id_offset + res.tool_calls.size(), res.tool_calls)) {
                fallback_rem.append(text, fence_start, (fence_end + 3) - fence_start);
            }
            fpos = fence_end + 3;
        }
        if (!res.tool_calls.empty()) {
            remaining = std::move(fallback_rem);
        }
    }

    if (!res.tool_calls.empty()) {
        res.content = trim_http_ws(remaining);
    } else {
        res.content = text;
    }
    return res;
}

SplitThinkingResult split_thinking(const std::string &text) {
    ChatStreamParser parser(false);
    ChatStreamDelta d1 = parser.push(text);
    ChatStreamDelta d2 = parser.finish();

    SplitThinkingResult res{};
    res.reasoning_content = d1.reasoning_content + d2.reasoning_content;
    res.content           = d1.content + d2.content;

    while (!res.reasoning_content.empty() &&
           (res.reasoning_content.back() == '\r' || res.reasoning_content.back() == '\n')) {
        res.reasoning_content.pop_back();
    }
    if (trim_http_ws(res.reasoning_content).empty()) {
        res.reasoning_content.clear();
    }
    return res;
}

std::string format_chat_completion_json(const std::string &id,
                                        long created,
                                        const std::string &model_id,
                                        const std::string &raw_text,
                                        bool allow_tool_calls,
                                        const GenerateStats &gs) {
    SplitThinkingResult th = split_thinking(raw_text);
    std::string content = th.content;
    std::vector<ToolCall> tool_calls;

    if (allow_tool_calls) {
        ParsedToolCalls pt = parse_tool_calls(content);
        content = std::move(pt.content);
        tool_calls = std::move(pt.tool_calls);
    }

    const std::string finish_reason = tool_calls.empty() ? gs.finish_reason : "tool_calls";

    std::ostringstream resp;
    resp << "{\"id\":\"" << json_escape(id) << "\",\"object\":\"chat.completion\","
         << "\"created\":" << created << ",\"model\":\"" << json_escape(model_id) << "\","
         << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",";
    if (!tool_calls.empty() && content.empty()) {
        resp << "\"content\":null";
    } else {
        resp << "\"content\":\"" << json_escape(content) << "\"";
    }
    if (!th.reasoning_content.empty()) {
        resp << ",\"reasoning_content\":\"" << json_escape(th.reasoning_content) << "\"";
    }
    if (!tool_calls.empty()) {
        resp << ",\"tool_calls\":[";
        for (size_t i = 0; i < tool_calls.size(); i++) {
            if (i > 0) resp << ",";
            resp << "{\"id\":\"" << json_escape(tool_calls[i].id) << "\","
                 << "\"type\":\"function\","
                 << "\"function\":{\"name\":\"" << json_escape(tool_calls[i].name) << "\","
                 << "\"arguments\":\"" << json_escape(tool_calls[i].arguments) << "\"}}";
        }
        resp << "]";
    }
    resp << "},\"finish_reason\":\"" << json_escape(finish_reason) << "\"}],"
         << "\"usage\":{\"prompt_tokens\":" << gs.prompt_tokens
         << ",\"completion_tokens\":" << gs.generated_tokens
         << ",\"total_tokens\":" << (gs.prompt_tokens + gs.generated_tokens)
         << ",\"prompt_tokens_details\":{\"cached_tokens\":" << gs.cached_tokens << "}},"
         << "\"timings\":{\"prefill_ms\":" << gs.prefill_ms
         << ",\"prefill_tps\":" << gs.prefill_tps
         << ",\"decode_ms\":" << gs.decode_ms
         << ",\"decode_tps\":" << gs.decode_tps << "}}";
    return resp.str();
}

/* ============================================================================
 * Blocking OpenAI-Compatible HTTP/1.1 + SSE Server
 * ============================================================================ */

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
        "[hex-llm]   model=%s | backend=bare-metal-hexagon-v73-hvx (zero QAIRT) | auth=%s | prefix_cache=%s | thinking=%s | idle_power=%dms\n"
        "[hex-llm]   endpoints: GET /health, GET /v1/models, POST /v1/completions, POST /v1/chat/completions\n",
        cfg.host.c_str(), cfg.port, model_id.c_str(),
        active_key.empty() ? "disabled" : "bearer",
        cfg.prefix_cache ? "on" : "off",
        cfg.enable_thinking ? "on" : "off",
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
            bool allow_tool_calls = false;
            if (is_chat) {
                ChatCompletionRequest creq{};
                if (!parse_chat_completion_obj(req, creq, cfg.enable_thinking)) {
                    send_http_json(cfd, 400, "Bad Request", "{\"error\":{\"message\":\"Missing messages array\"}}");
                    close(cfd);
                    continue;
                }
                allow_tool_calls = (!creq.tools.empty() && creq.tool_choice.mode != ToolChoice::Mode::None);
                prompt = build_chat_prompt(rt.tokenizer(), creq, cfg.enable_thinking);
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
                if (is_chat) {
                    ChatStreamParser stream_parser(allow_tool_calls);
                    bool sent_role = false;
                    size_t emitted_tool_calls = 0;

                    rt.generate(ptoks, gc, [&](const std::string &piece, int32_t) -> bool {
                        ChatStreamDelta d = stream_parser.push(piece);
                        return emit_chat_sse_delta(cfd, cid, created, model_id, d, sent_role, emitted_tool_calls);
                    }, &gs, 0, cfg.prefix_cache);

                    ChatStreamDelta tail = stream_parser.finish();
                    emit_chat_sse_delta(cfd, cid, created, model_id, tail, sent_role, emitted_tool_calls);

                    const std::string final_reason =
                        (emitted_tool_calls > 0) ? "tool_calls" : gs.finish_reason;
                    std::ostringstream fin;
                    fin << "data: {\"id\":\"" << cid << "\",\"object\":\"chat.completion.chunk\","
                        << "\"created\":" << created << ",\"model\":\"" << json_escape(model_id) << "\","
                        << "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" << json_escape(final_reason) << "\"}],"
                        << "\"usage\":{\"prompt_tokens\":" << gs.prompt_tokens
                        << ",\"completion_tokens\":" << gs.generated_tokens
                        << ",\"total_tokens\":" << (gs.prompt_tokens + gs.generated_tokens)
                        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << gs.cached_tokens << "}}}\n\n"
                        << "data: [DONE]\n\n";
                    std::string fs = fin.str();
                    send_all(cfd, fs.data(), fs.size());
                } else {
                    rt.generate(ptoks, gc, [&](const std::string &piece, int32_t) -> bool {
                        std::ostringstream ev;
                        ev << "data: {\"id\":\"" << cid << "\",\"object\":\"text_completion\","
                           << "\"created\":" << created << ",\"model\":\"" << json_escape(model_id) << "\","
                           << "\"choices\":[{\"index\":0,\"text\":\"" << json_escape(piece)
                           << "\",\"finish_reason\":null}]}\n\n";
                        std::string s = ev.str();
                        return send_all(cfd, s.data(), s.size());
                    }, &gs, 0, cfg.prefix_cache);

                    std::ostringstream fin;
                    fin << "data: {\"id\":\"" << cid << "\",\"object\":\"text_completion\","
                        << "\"created\":" << created << ",\"model\":\"" << json_escape(model_id) << "\","
                        << "\"choices\":[{\"index\":0,\"text\":\"\",\"finish_reason\":\"" << json_escape(gs.finish_reason) << "\"}],"
                        << "\"usage\":{\"prompt_tokens\":" << gs.prompt_tokens
                        << ",\"completion_tokens\":" << gs.generated_tokens
                        << ",\"total_tokens\":" << (gs.prompt_tokens + gs.generated_tokens)
                        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << gs.cached_tokens << "}}}\n\n"
                        << "data: [DONE]\n\n";
                    std::string fs = fin.str();
                    send_all(cfd, fs.data(), fs.size());
                }
                last_infer = std::chrono::steady_clock::now();
                close(cfd);
                continue;
            }

            GenerateStats gs{};
            std::string text = rt.generate(ptoks, gc, nullptr, &gs, 0, cfg.prefix_cache);
            last_infer = std::chrono::steady_clock::now();

            if (is_chat) {
                std::string resp = format_chat_completion_json(cid, created, model_id, text, allow_tool_calls, gs);
                send_http_json(cfd, 200, "OK", resp);
            } else {
                std::ostringstream resp;
                resp << "{\"id\":\"" << cid << "\",\"object\":\"text_completion\","
                     << "\"created\":" << created << ",\"model\":\"" << json_escape(model_id) << "\","
                     << "\"choices\":[{\"index\":0,\"text\":\"" << json_escape(text)
                     << "\",\"finish_reason\":\"" << json_escape(gs.finish_reason) << "\"}],"
                     << "\"usage\":{\"prompt_tokens\":" << gs.prompt_tokens
                     << ",\"completion_tokens\":" << gs.generated_tokens
                     << ",\"total_tokens\":" << (gs.prompt_tokens + gs.generated_tokens)
                     << ",\"prompt_tokens_details\":{\"cached_tokens\":" << gs.cached_tokens << "}},"
                     << "\"timings\":{\"prefill_ms\":" << gs.prefill_ms
                     << ",\"prefill_tps\":" << gs.prefill_tps
                     << ",\"decode_ms\":" << gs.decode_ms
                     << ",\"decode_tps\":" << gs.decode_tps << "}}";
                send_http_json(cfd, 200, "OK", resp.str());
            }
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
