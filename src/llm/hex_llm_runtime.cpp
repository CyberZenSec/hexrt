#include "hex_llm_runtime.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <fstream>
#include <numeric>
#include <sys/stat.h>
#include <unordered_map>

namespace hexllm {

size_t compute_prefix_match(const std::vector<int32_t> &cached, const std::vector<int32_t> &prompt) {
    if (prompt.size() <= 1 || cached.empty()) return 0;
    const size_t limit = std::min(cached.size(), prompt.size() - 1);
    size_t n = 0;
    while (n < limit && cached[n] == prompt[n]) n++;
    return n;
}

namespace {

bool file_exists(const std::string &p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool dir_exists(const std::string &p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

std::string resolve_hllm_path(const std::string &path) {
    if (!dir_exists(path)) return path;
    std::string def = path + "/model.hllm";
    if (file_exists(def)) return def;
    DIR *d = opendir(path.c_str());
    if (!d) return path;
    std::string found;
    while (struct dirent *ent = readdir(d)) {
        std::string name(ent->d_name);
        if (name.size() > 5 && name.compare(name.size() - 5, 5, ".hllm") == 0) {
            std::string cand = path + "/" + name;
            if (file_exists(cand)) {
                if (found.empty() || cand < found) found = cand;
            }
        }
    }
    closedir(d);
    return found.empty() ? path : found;
}

void prepend_search_dir(std::string &path_list, const std::string &dir) {
    if (dir.empty()) return;
    if (path_list.empty()) {
        path_list = dir;
        return;
    }
    /* Avoid duplicate entries */
    size_t pos = 0;
    while (pos <= path_list.size()) {
        size_t sep = path_list.find(';', pos);
        std::string entry = (sep == std::string::npos) ? path_list.substr(pos) : path_list.substr(pos, sep - pos);
        if (entry == dir) return;
        if (sep == std::string::npos) break;
        pos = sep + 1;
    }
    path_list = dir + ";" + path_list;
}

std::string trim_copy(const std::string &s) {
    size_t b = 0;
    while (b < s.size() && std::isspace(static_cast<unsigned char>(s[b]))) b++;
    size_t e = s.size();
    while (e > b && std::isspace(static_cast<unsigned char>(s[e - 1]))) e--;
    return s.substr(b, e - b);
}

std::string normalize_cdsp_arch(const std::string &raw) {
    std::string s = trim_copy(raw);
    if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
        s = trim_copy(s.substr(1, s.size() - 2));
    }
    for (char &c : s) c = (char)std::tolower(static_cast<unsigned char>(c));
    if (s.empty()) return "";
    if (std::isdigit(static_cast<unsigned char>(s[0]))) s = "v" + s;
    if (s.size() >= 2 && s[0] == 'v') {
        bool all_digits = true;
        for (size_t i = 1; i < s.size(); i++) {
            if (!std::isdigit(static_cast<unsigned char>(s[i]))) { all_digits = false; break; }
        }
        if (all_digits) return s;
    }
    return "";
}

std::string detect_cdsp_arch() {
    if (const char *env_arch = std::getenv("HEXRT_CDSP_ARCH")) {
        std::string norm = normalize_cdsp_arch(env_arch);
        if (!norm.empty()) return norm;
    }

    std::string dt_model;
    {
        std::ifstream mf("/proc/device-tree/model", std::ios::binary);
        if (mf) {
            std::getline(mf, dt_model, '\0');
            dt_model = trim_copy(dt_model);
        }
    }

    const std::string conf_dir = "/usr/share/qcom/conf.d";
    DIR *d = opendir(conf_dir.c_str());
    if (!d) return "";

    std::vector<std::string> yamls;
    while (struct dirent *ent = readdir(d)) {
        std::string name(ent->d_name);
        if (name.size() > 5 && name.compare(name.size() - 5, 5, ".yaml") == 0) {
            yamls.push_back(conf_dir + "/" + name);
        } else if (name.size() > 4 && name.compare(name.size() - 4, 4, ".yml") == 0) {
            yamls.push_back(conf_dir + "/" + name);
        }
    }
    closedir(d);
    std::sort(yamls.begin(), yamls.end());

    std::string first_found;
    for (const auto &path : yamls) {
        std::ifstream yf(path);
        if (!yf) continue;
        std::string line;
        bool in_matching_machine = false;
        while (std::getline(yf, line)) {
            size_t hash = line.find('#');
            if (hash != std::string::npos) line.resize(hash);
            std::string t = trim_copy(line);
            if (t.empty()) continue;

            if (!dt_model.empty() && t.back() == ':') {
                std::string key = trim_copy(t.substr(0, t.size() - 1));
                if (key.size() >= 2 && ((key.front() == '"' && key.back() == '"') ||
                                        (key.front() == '\'' && key.back() == '\''))) {
                    key = key.substr(1, key.size() - 2);
                }
                if (key != "machines") {
                    in_matching_machine = (key == dt_model);
                }
            }

            const std::string prefix = "CDSP_ARCH:";
            if (t.compare(0, prefix.size(), prefix) == 0) {
                std::string arch = normalize_cdsp_arch(t.substr(prefix.size()));
                if (!arch.empty()) {
                    if (in_matching_machine) return arch;
                    if (first_found.empty()) first_found = arch;
                }
            }
        }
    }
    return first_found;
}

bool find_file_in_search_path(const std::string &path_list, const std::string &filename) {
    size_t pos = 0;
    while (pos <= path_list.size()) {
        size_t sep = path_list.find(';', pos);
        std::string dir = (sep == std::string::npos) ? path_list.substr(pos) : path_list.substr(pos, sep - pos);
        if (!dir.empty() && file_exists(dir + "/" + filename)) return true;
        if (sep == std::string::npos) break;
        pos = sep + 1;
    }
    return false;
}

using Clock = std::chrono::steady_clock;
using remote_handle64 = uint64_t;
struct remote_buf { void *pv; size_t nLen; };
union remote_arg { remote_buf buf; uint32_t h; uint64_t h64; };
using fn_invoke_t = int (*)(remote_handle64, uint32_t, remote_arg *);

constexpr uint32_t scalars_make(uint32_t m, uint32_t ni, uint32_t no) {
    return ((m & 0x1fu) << 24) | ((ni & 0xffu) << 16) | ((no & 0xffu) << 8);
}

size_t align128(size_t n) { return (n + 127u) & ~(size_t)127u; }
size_t align4k(size_t n)  { return (n + 4095u) & ~(size_t)4095u; }

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void build_rope_table(float *tbl, uint32_t max_seq, uint32_t head_dim, float theta) {
    const uint32_t half = head_dim / 2u;
    for (uint32_t pos = 0; pos < max_seq; pos++) {
        float *row = tbl + (size_t)pos * head_dim;
        for (uint32_t j = 0; j < half; j++) {
            double freq = 1.0 / std::pow((double)theta, (2.0 * j) / (double)head_dim);
            double ang  = (double)pos * freq;
            row[j]        = (float)std::cos(ang);
            row[half + j] = (float)std::sin(ang);
        }
    }
}

} // namespace

Runtime::Runtime() = default;

Runtime::~Runtime() {
    unload();
}

int Runtime::dsp_invoke(uint32_t method, uint32_t n_in, uint32_t n_out, void *pra) {
    auto fn = reinterpret_cast<fn_invoke_t>(fn_invoke_);
    return fn(sess_.handle, scalars_make(method, n_in, n_out), reinterpret_cast<remote_arg *>(pra));
}

bool Runtime::allocate_bank(size_t size_bytes) {
    size_bytes = align4k(size_bytes);
    MappedBank mb{};
    if (hexrt_buf_alloc(&mb.buf, size_bytes) != 0) {
        std::fprintf(stderr, "[hex-llm] hexrt_buf_alloc(%zu MiB) failed\n", size_bytes / (1024 * 1024));
        return false;
    }
    if (hexrt_buf_map_cdsp(&mb.buf, 3) != 0) {
        std::fprintf(stderr, "[hex-llm] hexrt_buf_map_cdsp(%zu MiB) failed (CDSP IOVA full?)\n", size_bytes / (1024 * 1024));
        hexrt_buf_free(&mb.buf);
        return false;
    }

    hexrt_llm_map_bank_req_t req{ mb.buf.dmabuf_fd, (uint32_t)mb.buf.size };
    hexrt_llm_map_bank_resp_t resp{};
    remote_arg pra[2]{};
    pra[0].buf = { &req, sizeof(req) };
    pra[1].buf = { &resp, sizeof(resp) };
    int rc = dsp_invoke(HEXRT_LLM_METHOD_MAP_BANK, 1, 1, pra);
    if (rc != 0) {
        std::fprintf(stderr, "[hex-llm] DSP HAP_mmap MAP_BANK(%zu MiB) failed: 0x%x\n", size_bytes / (1024 * 1024), rc);
        hexrt_buf_free(&mb.buf);
        return false;
    }

    mb.bank_id = resp.bank_id;
    mb.dsp_va  = resp.dsp_va;
    mb.used    = 0;
    total_dmabuf_bytes_ += mb.buf.size;
    banks_.push_back(mb);
    return true;
}

void *Runtime::alloc_in_banks(size_t nbytes, hexrt_llm_buf_ref_t &ref_out, size_t max_bank_bytes) {
    nbytes = align128(nbytes);
    for (auto &b : banks_) {
        size_t off = align128(b.used);
        if (off + nbytes <= b.buf.size) {
            ref_out = { b.bank_id, (uint32_t)off };
            b.used = off + nbytes;
            return static_cast<uint8_t *>(b.buf.cpu_ptr) + off;
        }
    }
    size_t want = std::max(nbytes, max_bank_bytes);
    if (want > 128ull * 1024 * 1024 && nbytes <= 128ull * 1024 * 1024) {
        want = 128ull * 1024 * 1024;
    }
    if (!allocate_bank(want)) return nullptr;
    auto &b = banks_.back();
    ref_out = { b.bank_id, 0 };
    b.used = nbytes;
    return b.buf.cpu_ptr;
}

bool Runtime::load(const std::string &hllm_path_in, uint32_t max_seq_override, uint32_t n_threads, bool kv_q8) {
    LlmRuntimeConfig rt_cfg;
    rt_cfg.max_seq_override = max_seq_override;
    rt_cfg.n_threads        = n_threads;
    rt_cfg.kv_q8            = kv_q8;
    return load(hllm_path_in, rt_cfg);
}

bool Runtime::load(const std::string &hllm_path_in, const LlmRuntimeConfig &rt_cfg) {
    unload();
    auto t0 = Clock::now();

    const std::string hllm_path = resolve_hllm_path(hllm_path_in);

    /* Preserve explicit DSP_LIBRARY_PATH / ADSP_LIBRARY_PATH (e.g. container /vendor/dsp mounts).
     * Only add local ./build or installed /usr/local/share/hexrt when a hexrt_llm skel is present there. */
    const char *env_dsp  = std::getenv("DSP_LIBRARY_PATH");
    const char *env_adsp = std::getenv("ADSP_LIBRARY_PATH");
    const char *env_skel = std::getenv("HEXRT_SKEL_DIR");

    const std::string cdsp_arch = detect_cdsp_arch();
    const std::string arch_so   = (!cdsp_arch.empty() && cdsp_arch != "v73")
                                  ? ("libhexrt_llm_skel_" + cdsp_arch + ".so")
                                  : std::string();

    std::string dsp_path;
    if (env_dsp && env_dsp[0]) {
        dsp_path = env_dsp;
    } else if (env_adsp && env_adsp[0]) {
        dsp_path = env_adsp;
    } else {
        dsp_path = "/usr/lib/dsp/cdsp;/usr/lib/rfsa/adsp";
    }
    if (file_exists("/usr/local/share/hexrt/libhexrt_llm_skel.so") ||
        (!arch_so.empty() && file_exists("/usr/local/share/hexrt/" + arch_so))) {
        prepend_search_dir(dsp_path, "/usr/local/share/hexrt");
    }
    if (file_exists("./build/libhexrt_llm_skel.so") ||
        (!arch_so.empty() && file_exists("./build/" + arch_so))) {
        prepend_search_dir(dsp_path, "./build");
    }
    if (env_skel && env_skel[0]) {
        prepend_search_dir(dsp_path, env_skel);
    }
    setenv("DSP_LIBRARY_PATH",  dsp_path.c_str(), 1);
    setenv("ADSP_LIBRARY_PATH", dsp_path.c_str(), 1);

    /* 1. Open .hllm file & parse header + tensor table + tokenizer */
    FILE *fp = std::fopen(hllm_path.c_str(), "rb");
    if (!fp) {
        std::fprintf(stderr, "[hex-llm] Failed to open %s\n", hllm_path.c_str());
        return false;
    }
    if (std::fread(&hdr_, sizeof(hdr_), 1, fp) != 1 || std::memcmp(hdr_.magic, HLLM_MAGIC, 8) != 0) {
        std::fprintf(stderr, "[hex-llm] Invalid .hllm header in %s\n", hllm_path.c_str());
        std::fclose(fp);
        return false;
    }

    if (hdr_.tok_bytes > 0) {
        std::vector<uint8_t> tok_blob(hdr_.tok_bytes);
        std::fseek(fp, (long)hdr_.tok_offset, SEEK_SET);
        if (std::fread(tok_blob.data(), 1, hdr_.tok_bytes, fp) != hdr_.tok_bytes) {
            std::fprintf(stderr, "[hex-llm] Failed reading tokenizer blob\n");
            std::fclose(fp);
            return false;
        }
        tok_.load_from_blob(tok_blob.data(), tok_blob.size(), hdr_.tok_type,
                            hdr_.bos_token_id, hdr_.eos_token_id, hdr_.eot_token_id, hdr_.pad_token_id,
                            std::string(hdr_.chat_template));
    }

    std::vector<hllm_tensor_entry_t> entries(hdr_.num_tensors);
    std::fseek(fp, (long)hdr_.tensor_table_offset, SEEK_SET);
    if (std::fread(entries.data(), sizeof(hllm_tensor_entry_t), hdr_.num_tensors, fp) != hdr_.num_tensors) {
        std::fprintf(stderr, "[hex-llm] Failed reading tensor directory\n");
        std::fclose(fp);
        return false;
    }
    std::unordered_map<std::string, hllm_tensor_entry_t> tmap;
    for (const auto &e : entries) tmap[std::string(e.name)] = e;

    /* 2. Open bare-metal Hexagon v73 CDSP skel session */
    dl_ = dlopen("libcdsprpc.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!dl_) dl_ = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!dl_) {
        std::fprintf(stderr, "[hex-llm] dlopen libcdsprpc.so.1 failed\n");
        std::fclose(fp);
        return false;
    }
    fn_invoke_ = dlsym(dl_, "remote_handle64_invoke");
    if (!fn_invoke_) {
        std::fprintf(stderr, "[hex-llm] dlsym remote_handle64_invoke failed\n");
        std::fclose(fp);
        return false;
    }

    std::string skel_uri = HEXRT_LLM_SKEL_URI;
    bool opened = false;
    if (!arch_so.empty()) {
        bool has_arch_so = (env_skel && env_skel[0] && file_exists(std::string(env_skel) + "/" + arch_so)) ||
                           find_file_in_search_path(dsp_path, arch_so);
        if (has_arch_so) {
            std::string arch_uri = "file:///" + arch_so + "?hexrt_llm_skel_handle_invoke&_modver=1.0&_dom=cdsp";
            if (hexrt_cdsp_open(&sess_, arch_uri.c_str(), true) == 0) {
                skel_uri = arch_uri;
                opened = true;
            } else {
                std::fprintf(stderr, "[hex-llm] Arch skel %s open failed, falling back to libhexrt_llm_skel.so\n",
                             arch_so.c_str());
            }
        }
    }
    if (!opened && hexrt_cdsp_open(&sess_, HEXRT_LLM_SKEL_URI, true) != 0) {
        std::fprintf(stderr, "[hex-llm] hexrt_cdsp_open(%s) failed\n", HEXRT_LLM_SKEL_URI);
        std::fclose(fp);
        return false;
    }
    (void)skel_uri;

    {
        remote_arg pra[1]{};
        pra[0].buf = { &hw_, sizeof(hw_) };
        if (dsp_invoke(HEXRT_LLM_METHOD_HWINFO, 0, 1, pra) != 0) {
            std::fprintf(stderr, "[hex-llm] HWINFO failed\n");
            std::fclose(fp);
            unload();
            return false;
        }
    }

    /* 3. Build model cfg & stream all tensors directly into <= 120 MiB DMA-BUF banks */
    bool use_kv_q8 = rt_cfg.kv_q8;
    if (const char *env_kvq8 = std::getenv("HEXRT_LLM_KV_Q8")) {
        if (env_kvq8[0] == '1' || env_kvq8[0] == 't' || env_kvq8[0] == 'T' ||
            env_kvq8[0] == 'y' || env_kvq8[0] == 'Y') {
            use_kv_q8 = true;
        } else if (env_kvq8[0] == '0' || env_kvq8[0] == 'f' || env_kvq8[0] == 'F' ||
                   env_kvq8[0] == 'n' || env_kvq8[0] == 'N') {
            use_kv_q8 = false;
        }
    }

    const uint32_t default_ctx_clamp = use_kv_q8 ? 16384u : 4096u;
    const uint32_t max_seq = (rt_cfg.max_seq_override > 0)
                             ? rt_cfg.max_seq_override
                             : std::min<uint32_t>(hdr_.max_seq, default_ctx_clamp);
    if (rt_cfg.max_seq_override > hdr_.max_seq) {
        std::fprintf(stderr,
            "[hex-llm] Warning: requested ctx-size %u exceeds model native max_seq %u (extending RoPE table)\n",
            rt_cfg.max_seq_override, hdr_.max_seq);
    }

    std::memset(&cfg_, 0, sizeof(cfg_));
    cfg_.vocab_size   = hdr_.vocab_padded;
    cfg_.d_model      = hdr_.d_model;
    cfg_.n_layers     = hdr_.n_layers;
    cfg_.n_heads      = hdr_.n_heads;
    cfg_.n_kv_heads   = hdr_.n_kv_heads;
    cfg_.head_dim     = hdr_.head_dim;
    cfg_.d_ff         = hdr_.d_ff;
    cfg_.max_seq      = max_seq;
    cfg_.flags        = hdr_.flags | (use_kv_q8 ? static_cast<uint32_t>(HEXRT_LLM_FLAG_KV_Q8_0) : 0u);
    cfg_.n_threads    = rt_cfg.n_threads ? rt_cfg.n_threads : 4u;
    cfg_.rope_theta   = hdr_.rope_theta;
    cfg_.rms_norm_eps = hdr_.rms_norm_eps;

    auto load_tensor = [&](const std::string &name, hexrt_llm_buf_ref_t &ref, bool optional = false) -> bool {
        auto it = tmap.find(name);
        if (it == tmap.end()) {
            ref = { HEXRT_LLM_BUF_NONE, 0 };
            return optional;
        }
        const auto &e = it->second;
        void *dst = alloc_in_banks(e.nbytes, ref);
        if (!dst) return false;
        std::fseek(fp, (long)(hdr_.data_offset + e.offset), SEEK_SET);
        if (std::fread(dst, 1, e.nbytes, fp) != e.nbytes) {
            std::fprintf(stderr, "[hex-llm] Short read on tensor %s\n", name.c_str());
            return false;
        }
        total_weight_bytes_ += e.nbytes;
        return true;
    };

    /* 3a. Load sharded tok_embd (+ optional separate lm_head), keeping every shard <= 96 MiB! */
    auto load_sharded_q8 = [&](const std::string &wname, const std::string &sname,
                               uint32_t &n_shards, uint32_t *shard_rows,
                               hexrt_llm_buf_ref_t *w_refs, hexrt_llm_buf_ref_t *s_refs) -> bool {
        auto wit = tmap.find(wname);
        auto sit = tmap.find(sname);
        if (wit == tmap.end() || sit == tmap.end()) return false;
        const auto &we = wit->second;
        const auto &se = sit->second;

        const uint32_t total_rows = hdr_.vocab_padded;
        const size_t bytes_per_128 = (size_t)128u * hdr_.d_model;
        const size_t max_shard_bytes = 96ull * 1024 * 1024;
        uint32_t max_rows_per_shard = (uint32_t)((max_shard_bytes / bytes_per_128) * 128u);
        if (max_rows_per_shard < 128u) max_rows_per_shard = 128u;

        n_shards = 0;
        uint32_t row_done = 0;
        while (row_done < total_rows && n_shards < HEXRT_LLM_MAX_EMBD_SHARDS) {
            uint32_t r = std::min(max_rows_per_shard, total_rows - row_done);
            size_t wb  = (size_t)r * hdr_.d_model;
            size_t sb  = (size_t)r * sizeof(float);

            /* Allocate shard in its own bank if large so it never splits awkwardly */
            void *wdst = alloc_in_banks(wb, w_refs[n_shards], std::min<size_t>(wb + sb + 4096u, 112ull * 1024 * 1024));
            void *sdst = alloc_in_banks(sb, s_refs[n_shards]);
            if (!wdst || !sdst) return false;

            std::fseek(fp, (long)(hdr_.data_offset + we.offset + (size_t)row_done * hdr_.d_model), SEEK_SET);
            if (std::fread(wdst, 1, wb, fp) != wb) return false;
            std::fseek(fp, (long)(hdr_.data_offset + se.offset + (size_t)row_done * sizeof(float)), SEEK_SET);
            if (std::fread(sdst, 1, sb, fp) != sb) return false;

            shard_rows[n_shards] = r;
            total_weight_bytes_ += wb + sb;
            row_done += r;
            n_shards++;
        }
        return row_done == total_rows;
    };

    if (!load_sharded_q8("tok_embd", "tok_embd_s", cfg_.n_embd_shards, cfg_.embd_shard_rows,
                         cfg_.tok_embd, cfg_.tok_embd_scales)) {
        std::fprintf(stderr, "[hex-llm] Failed loading tok_embd\n");
        std::fclose(fp);
        unload();
        return false;
    }

    if ((hdr_.flags & HEXRT_LLM_FLAG_TIED_EMBD) || tmap.find("lm_head") == tmap.end()) {
        cfg_.n_lmhead_shards = cfg_.n_embd_shards;
        for (uint32_t s = 0; s < cfg_.n_embd_shards; s++) {
            cfg_.lmhead_shard_rows[s] = cfg_.embd_shard_rows[s];
            cfg_.lm_head[s]           = cfg_.tok_embd[s];
            cfg_.lm_head_scales[s]    = cfg_.tok_embd_scales[s];
        }
    } else {
        if (!load_sharded_q8("lm_head", "lm_head_s", cfg_.n_lmhead_shards, cfg_.lmhead_shard_rows,
                             cfg_.lm_head, cfg_.lm_head_scales)) {
            std::fprintf(stderr, "[hex-llm] Failed loading lm_head\n");
            std::fclose(fp);
            unload();
            return false;
        }
    }

    if (!load_tensor("output_norm", cfg_.output_norm)) {
        std::fprintf(stderr, "[hex-llm] Missing output_norm\n");
        std::fclose(fp);
        unload();
        return false;
    }

    /* 3b. Load all transformer layers */
    const bool scales_opt = (hdr_.flags & HEXRT_LLM_FLAG_WEIGHTS_Q4_0) != 0;
    std::vector<hexrt_llm_layer_desc_t> descs(hdr_.n_layers);
    for (uint32_t il = 0; il < hdr_.n_layers; il++) {
        auto &d = descs[il];
        std::string p = "L" + std::to_string(il) + ".";
        bool ok = true;
        ok &= load_tensor(p + "attn_norm",     d.attn_norm);
        ok &= load_tensor(p + "attn_sub_norm", d.attn_sub_norm, true);
        ok &= load_tensor(p + "ffn_norm",      d.ffn_norm);
        ok &= load_tensor(p + "ffn_sub_norm",  d.ffn_sub_norm, true);
        ok &= load_tensor(p + "wq",    d.wq);    ok &= load_tensor(p + "sq",    d.sq,    scales_opt);
        ok &= load_tensor(p + "wk",    d.wk);    ok &= load_tensor(p + "sk",    d.sk,    scales_opt);
        ok &= load_tensor(p + "wv",    d.wv);    ok &= load_tensor(p + "sv",    d.sv,    scales_opt);
        ok &= load_tensor(p + "wo",    d.wo);    ok &= load_tensor(p + "so",    d.so,    scales_opt);
        ok &= load_tensor(p + "wgate", d.wgate); ok &= load_tensor(p + "sgate", d.sgate, scales_opt);
        ok &= load_tensor(p + "wup",   d.wup);   ok &= load_tensor(p + "sup",   d.sup,   scales_opt);
        ok &= load_tensor(p + "wdown", d.wdown); ok &= load_tensor(p + "sdown", d.sdown, scales_opt);
        ok &= load_tensor(p + "bq",     d.bq,     true);
        ok &= load_tensor(p + "bk",     d.bk,     true);
        ok &= load_tensor(p + "bv",     d.bv,     true);
        ok &= load_tensor(p + "q_norm", d.q_norm, true);
        ok &= load_tensor(p + "k_norm", d.k_norm, true);
        if (!ok) {
            std::fprintf(stderr, "[hex-llm] Failed loading layer %u tensors\n", il);
            std::fclose(fp);
            unload();
            return false;
        }
    }
    std::fclose(fp);

    /* 3c. Allocate FP16 or Q8_0 KV Cache + RoPE cos/sin table + logits_out + hidden_out */
    const size_t kv_bytes = use_kv_q8
        ? (align128((size_t)hdr_.n_kv_heads * max_seq * hdr_.head_dim) +
           align128((size_t)hdr_.n_kv_heads * max_seq * sizeof(float)))
        : ((size_t)max_seq * hdr_.n_kv_heads * hdr_.head_dim * sizeof(uint16_t));
    for (uint32_t il = 0; il < hdr_.n_layers; il++) {
        void *kp = alloc_in_banks(kv_bytes, descs[il].k_cache);
        void *vp = alloc_in_banks(kv_bytes, descs[il].v_cache);
        if (!kp || !vp) { unload(); return false; }
        std::memset(kp, 0, kv_bytes);
        std::memset(vp, 0, kv_bytes);
    }

    float *rope_ptr = (float *)alloc_in_banks((size_t)max_seq * hdr_.head_dim * sizeof(float), cfg_.rope_cos_sin);
    if (!rope_ptr) { unload(); return false; }
    build_rope_table(rope_ptr, max_seq, hdr_.head_dim, hdr_.rope_theta);

    /* Put logits_out & hidden_out into a dedicated small I/O bank for fast cache sync */
    size_t io_bytes = align128((size_t)hdr_.vocab_padded * sizeof(float)) +
                      align128((size_t)hdr_.d_model * sizeof(float)) + 4096u;
    if (!allocate_bank(io_bytes)) { unload(); return false; }
    logits_bank_idx_ = banks_.size() - 1;
    hidden_bank_idx_ = logits_bank_idx_;
    {
        auto &iob = banks_[logits_bank_idx_];
        cfg_.logits_out = { iob.bank_id, 0 };
        logits_cpu_ptr_ = reinterpret_cast<float *>(iob.buf.cpu_ptr);
        size_t hoff = align128((size_t)hdr_.vocab_padded * sizeof(float));
        cfg_.hidden_out = { iob.bank_id, (uint32_t)hoff };
        hidden_cpu_ptr_ = reinterpret_cast<float *>(static_cast<uint8_t *>(iob.buf.cpu_ptr) + hoff);
        iob.used = hoff + align128((size_t)hdr_.d_model * sizeof(float));
    }

    /* Flush all host CPU writes to DMA-BUF banks so CDSP sees clean weights */
    for (const auto &b : banks_) {
        hexrt_buf_sync_end(&b.buf, HEXRT_SYNC_WRITE);
    }

    /* 4. Bind model graph on Hexagon v73 DSP */
    {
        remote_arg pra[2]{};
        pra[0].buf = { &cfg_, sizeof(cfg_) };
        pra[1].buf = { descs.data(), descs.size() * sizeof(hexrt_llm_layer_desc_t) };
        int rc = dsp_invoke(HEXRT_LLM_METHOD_INIT_MODEL, 2, 0, pra);
        if (rc != 0) {
            std::fprintf(stderr, "[hex-llm] DSP INIT_MODEL failed: 0x%x\n", rc);
            unload();
            return false;
        }
    }

    loaded_ = true;
    power_active_ = true;
    power_ctrl_supported_ = true;
    std::fprintf(stderr,
        "[hex-llm] Loaded %s on bare-metal Hexagon v%u (%ux128B HVX, %.1f MiB VTCM, 0 QAIRT)\n"
        "[hex-llm]   layers=%u d=%u ff=%u heads=%u/%u hd=%u vocab=%u max_seq=%u kv=%s | "
        "weights=%.1f MiB across %zu DMA-BUF banks (%.1f MiB total) in %.0f ms\n",
        hdr_.model_name, hw_.arch_version, hw_.hvx_units_128b, hw_.vtcm_acquired_bytes / (1024.0 * 1024.0),
        hdr_.n_layers, hdr_.d_model, hdr_.d_ff, hdr_.n_heads, hdr_.n_kv_heads, hdr_.head_dim,
        hdr_.vocab_size, max_seq, use_kv_q8 ? "Q8_0" : "FP16", total_weight_bytes_ / (1024.0 * 1024.0),
        banks_.size(), total_dmabuf_bytes_ / (1024.0 * 1024.0), ms_since(t0));
    return true;
}

void Runtime::unload() {
    if (sess_.active) {
        hexrt_cdsp_close(&sess_);
    }
    for (auto &b : banks_) {
        hexrt_buf_free(&b.buf);
    }
    banks_.clear();
    if (dl_) {
        dlclose(dl_);
        dl_ = nullptr;
    }
    fn_invoke_ = nullptr;
    logits_cpu_ptr_ = nullptr;
    hidden_cpu_ptr_ = nullptr;
    total_dmabuf_bytes_ = 0;
    total_weight_bytes_ = 0;
    kv_tokens_.clear();
    loaded_ = false;
    power_active_ = false;
}

bool Runtime::set_power_active(bool active) {
    if (!loaded_ || !power_ctrl_supported_) return false;
    if (power_active_ == active) return true;
    hexrt_llm_power_req_t req{ active ? 1u : 0u, 0u };
    remote_arg pra[1]{};
    pra[0].buf = { &req, sizeof(req) };
    int rc = dsp_invoke(HEXRT_LLM_METHOD_SET_POWER, 1, 0, pra);
    if (rc != 0) {
        /* Older skels without HEXRT_LLM_METHOD_SET_POWER return AEE_EUNSUPPORTED; degrade cleanly */
        power_ctrl_supported_ = false;
        return false;
    }
    power_active_ = active;
    return true;
}

bool Runtime::reset_kv() {
    kv_tokens_.clear();
    if (!loaded_) return false;
    return dsp_invoke(HEXRT_LLM_METHOD_RESET_KV, 0, 0, nullptr) == 0;
}

const float *Runtime::hidden_out_ptr() {
    if (!loaded_ || !hidden_cpu_ptr_) return nullptr;
    hexrt_buf_sync_begin(&banks_[hidden_bank_idx_].buf, HEXRT_SYNC_READ);
    hexrt_buf_sync_end(&banks_[hidden_bank_idx_].buf, HEXRT_SYNC_READ);
    return hidden_cpu_ptr_;
}

const float *Runtime::forward_tokens(const int32_t *tokens, uint32_t n_tokens, uint32_t start_pos,
                                     bool compute_logits_last, hexrt_llm_fwd_stats_t *stats_out,
                                     uint32_t stop_after_layer) {
    if (!loaded_ || !tokens || n_tokens == 0) return nullptr;
    if (start_pos + n_tokens > cfg_.max_seq) {
        std::fprintf(stderr, "[hex-llm] Sequence length %u exceeds max_seq %u\n", start_pos + n_tokens, cfg_.max_seq);
        return nullptr;
    }

    hexrt_llm_fwd_req_t req{};
    req.start_pos           = start_pos;
    req.n_tokens            = n_tokens;
    req.compute_logits_last = compute_logits_last ? 1u : 0u;
    req.n_threads           = cfg_.n_threads;
    req.stop_after_layer    = stop_after_layer;

    hexrt_llm_fwd_stats_t st{};
    remote_arg pra[3]{};
    pra[0].buf = { &req, sizeof(req) };
    pra[1].buf = { const_cast<int32_t *>(tokens), (size_t)n_tokens * sizeof(int32_t) };
    pra[2].buf = { &st, sizeof(st) };

    int rc = dsp_invoke(HEXRT_LLM_METHOD_FORWARD_TOKENS, 2, 1, pra);
    if (rc != 0) {
        std::fprintf(stderr, "[hex-llm] FORWARD_TOKENS failed: 0x%x\n", rc);
        kv_tokens_.clear();
        return nullptr;
    }
    power_active_ = true;

    if (stop_after_layer == 0) {
        if (start_pos <= kv_tokens_.size()) {
            kv_tokens_.resize((size_t)start_pos + n_tokens);
            for (uint32_t i = 0; i < n_tokens; i++) {
                kv_tokens_[(size_t)start_pos + i] = tokens[i];
            }
        } else {
            kv_tokens_.clear();
        }
    }

    if (stats_out) *stats_out = st;
    if (!compute_logits_last) return nullptr;

    hexrt_buf_sync_begin(&banks_[logits_bank_idx_].buf, HEXRT_SYNC_READ);
    hexrt_buf_sync_end(&banks_[logits_bank_idx_].buf, HEXRT_SYNC_READ);
    return logits_cpu_ptr_;
}

int32_t Runtime::sample(const float *logits, const SamplerConfig &sc,
                        const std::vector<int32_t> &history, std::mt19937_64 &rng) const {
    const uint32_t V = hdr_.vocab_size;

    /* Fast path: pure greedy without repetition penalty */
    if (sc.temperature <= 0.0f && (sc.repeat_penalty == 1.0f || history.empty())) {
        int32_t best_i = 0;
        float   best_v = logits[0];
        for (uint32_t i = 1; i < V; i++) {
            if (logits[i] > best_v) { best_v = logits[i]; best_i = (int32_t)i; }
        }
        return best_i;
    }

    std::vector<float> work(logits, logits + V);

    /* Apply repetition penalty to recent tokens */
    if (sc.repeat_penalty != 1.0f && !history.empty()) {
        size_t start = history.size() > (size_t)sc.repeat_last_n ? (history.size() - sc.repeat_last_n) : 0;
        for (size_t i = start; i < history.size(); i++) {
            int32_t tid = history[i];
            if (tid >= 0 && (uint32_t)tid < V) {
                if (work[tid] > 0.0f) work[tid] /= sc.repeat_penalty;
                else                  work[tid] *= sc.repeat_penalty;
            }
        }
    }

    if (sc.temperature <= 0.0f) {
        return (int32_t)(std::max_element(work.begin(), work.end()) - work.begin());
    }

    /* Select top-K candidates before softmax */
    int k = (sc.top_k > 0 && (uint32_t)sc.top_k < V) ? sc.top_k : (int)std::min<uint32_t>(V, 256u);
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(V);
    for (uint32_t i = 0; i < V; i++) cand.emplace_back(work[i], (int32_t)i);
    std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                     [](const auto &a, const auto &b) { return a.first > b.first; });
    cand.resize(k);
    std::sort(cand.begin(), cand.end(),
              [](const auto &a, const auto &b) { return a.first > b.first; });

    /* Temperature-scaled softmax */
    float inv_t = 1.0f / sc.temperature;
    float max_l = cand[0].first;
    double sum  = 0.0;
    for (auto &c : cand) {
        c.first = std::exp((c.first - max_l) * inv_t);
        sum += c.first;
    }
    for (auto &c : cand) c.first = (float)(c.first / sum);

    /* Min-P filter */
    if (sc.min_p > 0.0f && !cand.empty()) {
        float thresh = cand[0].first * sc.min_p;
        size_t keep = 1;
        while (keep < cand.size() && cand[keep].first >= thresh) keep++;
        cand.resize(keep);
    }

    /* Top-P (nucleus) filter */
    if (sc.top_p > 0.0f && sc.top_p < 1.0f && cand.size() > 1) {
        float cum = 0.0f;
        size_t keep = 0;
        for (; keep < cand.size(); keep++) {
            cum += cand[keep].first;
            if (cum >= sc.top_p) { keep++; break; }
        }
        if (keep < 1) keep = 1;
        if (keep < cand.size()) cand.resize(keep);
    }

    double psum = 0.0;
    for (const auto &c : cand) psum += c.first;
    std::uniform_real_distribution<double> dist(0.0, psum);
    double r = dist(rng);
    double acc = 0.0;
    for (const auto &c : cand) {
        acc += c.first;
        if (r <= acc) return c.second;
    }
    return cand.back().second;
}

std::string Runtime::generate(const std::vector<int32_t> &prompt_tokens,
                              const GenerateConfig &cfg,
                              const std::function<bool(const std::string &, int32_t)> &on_piece,
                              GenerateStats *stats_out,
                              uint32_t start_pos,
                              bool use_prefix_cache) {
    GenerateStats gs{};
    if (!loaded_ || prompt_tokens.empty()) {
        if (stats_out) *stats_out = gs;
        return "";
    }

    size_t prefix_skip = 0;
    if (use_prefix_cache && start_pos == 0) {
        prefix_skip = prefix_match_len(prompt_tokens);
        if (prefix_skip == 0) {
            reset_kv();
        }
    }

    std::mt19937_64 rng(cfg.sampler.seed ? cfg.sampler.seed : 42u);
    std::vector<int32_t> history = prompt_tokens;
    gs.prompt_tokens = (int)prompt_tokens.size();
    gs.cached_tokens = (int)prefix_skip;

    /* 1. Prefill uncached prompt suffix in chunks of <= 64 tokens (matches HMX W8A8 64-row native tile!) */
    auto t_pf0 = Clock::now();
    uint32_t pos = start_pos + (uint32_t)prefix_skip;
    const float *logits = nullptr;
    const uint32_t chunk_sz = 64;
    const size_t uncached_n = prompt_tokens.size() - prefix_skip;
    for (size_t off = prefix_skip; off < prompt_tokens.size(); off += chunk_sz) {
        if (cfg.cancel_flag && cfg.cancel_flag->load(std::memory_order_relaxed)) {
            gs.finish_reason = "stop";
            if (stats_out) *stats_out = gs;
            return "";
        }
        uint32_t n = (uint32_t)std::min<size_t>(chunk_sz, prompt_tokens.size() - off);
        bool is_last = (off + n == prompt_tokens.size());
        hexrt_llm_fwd_stats_t st{};
        logits = forward_tokens(prompt_tokens.data() + off, n, pos, is_last, &st);
        if (!logits && is_last) {
            gs.finish_reason = "error";
            if (stats_out) *stats_out = gs;
            return "";
        }
        pos += n;
    }
    gs.prefill_ms  = ms_since(t_pf0);
    gs.prefill_tps = (gs.prefill_ms > 0.0 && uncached_n > 0) ? (1000.0 * (double)uncached_n / gs.prefill_ms) : 0.0;

    /* 2. Autoregressive decode loop (1 single FastRPC kick per token!) */
    StreamDecoder decoder(tok_);
    std::string full_text;
    gs.finish_reason = "length";

    auto t_dec0 = Clock::now();
    int decode_calls = 0;
    for (int step = 0; step < cfg.max_tokens; step++) {
        if (cfg.cancel_flag && cfg.cancel_flag->load(std::memory_order_relaxed)) {
            gs.finish_reason = "stop";
            break;
        }
        int32_t next_tok = sample(logits, cfg.sampler, history, rng);
        if (!cfg.ignore_eos && tok_.is_stop_token(next_tok)) {
            gs.finish_reason = "stop";
            break;
        }

        history.push_back(next_tok);
        gs.generated_tokens++;

        std::string piece = decoder.push(next_tok);
        full_text += piece;

        /* Check stop strings */
        bool hit_stop = false;
        for (const auto &ss : cfg.stop_strings) {
            if (!ss.empty() && full_text.size() >= ss.size() &&
                full_text.compare(full_text.size() - ss.size(), ss.size(), ss) == 0) {
                full_text.resize(full_text.size() - ss.size());
                hit_stop = true;
                gs.finish_reason = "stop";
                break;
            }
        }
        if (hit_stop) break;

        if (!piece.empty() && on_piece) {
            if (!on_piece(piece, next_tok)) {
                gs.finish_reason = "stop";
                break;
            }
        }

        if (step + 1 >= cfg.max_tokens || pos >= cfg_.max_seq) break;

        hexrt_llm_fwd_stats_t st{};
        logits = forward_tokens(&next_tok, 1, pos, true, &st);
        if (!logits) { gs.finish_reason = "error"; break; }
        pos++;
        decode_calls++;

        gs.dsp_gemv_us   += st.t_gemv_us;
        gs.dsp_lut_us    += st.t_lut_us;
        gs.dsp_norm_us   += st.t_norm_us;
        gs.dsp_rope_us   += st.t_rope_us;
        gs.dsp_attn_us   += st.t_attn_us;
        gs.dsp_ffn_us    += st.t_ffn_us;
        gs.dsp_lmhead_us += st.t_lmhead_us;
        gs.dsp_total_us  += st.t_total_us;
    }

    std::string tail = decoder.flush();
    if (!tail.empty()) {
        full_text += tail;
        if (on_piece) on_piece(tail, -1);
    }

    gs.decode_ms  = ms_since(t_dec0);
    gs.decode_tps = (decode_calls > 0 && gs.decode_ms > 0.0) ? (1000.0 * decode_calls / gs.decode_ms) : 0.0;

    if (stats_out) *stats_out = gs;
    return full_text;
}

} // namespace hexllm
