/*
 * hex_parakeet_daemon.cpp — Persistent Native Hexagon HTP v73 Parakeet TDT 0.6B v3 ASR Engine
 *
 * Keeps NVIDIA Parakeet TDT 0.6B v3 loaded and warm in memory on Qualcomm Hexagon HTP v73
 * (100% HTP0 graph, n_splits=1, ~160 ms mean latency / 67x real-time, 2.0% LibriSpeech WER).
 *
 * Modes:
 *   1. --worker (or Superwhisper positional: `hex-asr-daemon MODEL BACKEND`):
 *        Drop-in native SW_ASR_WORKER speaking newline-delimited JSON on stdin/stdout.
 *   2. --serve [--host 127.0.0.1] [--port 8089]:
 *        Persistent warm HTTP server exposing:
 *          GET  /health
 *          POST /v1/audio/transcriptions  (OpenAI-compatible multipart/form-data or raw audio/wav)
 *          POST /inference                (whisper-server compatible endpoint)
 *   3. --selftest <wav1> [wav2 ...]:
 *        Loads once, warms up on HTP v73, transcribes all files, prints JSON summary, and exits.
 */

#include "hexrt/core.h"
#include "parakeet.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr const char * DEFAULT_MODEL_PATH =
    "models/ggml-parakeet-tdt-0.6b-v3-q4_0.bin";
constexpr const char * DEFAULT_HEXLIB_DIR =
    "/usr/lib/dsp/cdsp";

std::atomic<bool> g_stop{false};

void handle_signal(int) {
    g_stop.store(true);
}

void quiet_parakeet_log(enum ggml_log_level level, const char * text, void * user_data) {
    const bool verbose = user_data != nullptr;
    if (verbose || level == GGML_LOG_LEVEL_ERROR) {
        fputs(text, stderr);
        fflush(stderr);
    }
}

/* -------------------------------------------------------------------------
 * Native C++ CdspBigBankGuard (dodges fragmented <min_mb CDSP SMMU slots)
 * ------------------------------------------------------------------------- */
class CdspBigBankGuard {
public:
    explicit CdspBigBankGuard(size_t min_iova_mb = 1280, int max_skip = 6) {
        for (int idx = 0; idx < max_skip; ++idx) {
            int st_pipe[2]{-1, -1};
            int hold_pipe[2]{-1, -1};
            if (pipe(st_pipe) != 0) break;
            if (pipe(hold_pipe) != 0) {
                close(st_pipe[0]);
                close(st_pipe[1]);
                break;
            }

            pid_t pid = fork();
            if (pid == 0) {
                close(st_pipe[0]);
                close(hold_pipe[1]);
                setenv("ADSP_LIBRARY_PATH",
                       "/usr/share/fastrpc_test/v68;/usr/lib/dsp/cdsp;/usr/lib/rfsa/adsp", 1);
                hexrt_cdsp_session_t sess{};
                int rc = hexrt_cdsp_open(
                    &sess,
                    "file:///libcalculator_skel.so?calculator_skel_handle_invoke&_modver=1.0&_idlver=1.2.3&_dom=cdsp",
                    true);
                char tag = 'E';
                if (rc == 0) {
                    hexrt_buf_t buf{};
                    if (hexrt_buf_alloc(&buf, min_iova_mb * 1024ull * 1024ull) == 0) {
                        bool ok = (hexrt_buf_map_cdsp(&buf, 3) == 0);
                        hexrt_buf_free(&buf);
                        tag = ok ? 'G' : 'S';
                    }
                }
                (void) write(st_pipe[1], &tag, 1);
                close(st_pipe[1]);
                if (tag != 'S') {
                    if (rc == 0) hexrt_cdsp_close(&sess);
                    close(hold_pipe[0]);
                    _exit(0);
                } else {
                    char dummy = 0;
                    (void) read(hold_pipe[0], &dummy, 1);
                    close(hold_pipe[0]);
                    if (rc == 0) hexrt_cdsp_close(&sess);
                    _exit(0);
                }
            }

            close(st_pipe[1]);
            close(hold_pipe[0]);
            char tag = 'E';
            ssize_t n = read(st_pipe[0], &tag, 1);
            close(st_pipe[0]);
            if (n == 1 && tag == 'G') {
                close(hold_pipe[1]);
                waitpid(pid, nullptr, 0);
                break;
            } else if (n == 1 && tag == 'S') {
                holders_.emplace_back(pid, hold_pipe[1]);
            } else {
                close(hold_pipe[1]);
                waitpid(pid, nullptr, 0);
                break;
            }
        }
    }

    ~CdspBigBankGuard() {
        release();
    }

    void release() {
        for (auto & h : holders_) {
            close(h.second);
        }
        for (auto & h : holders_) {
            waitpid(h.first, nullptr, 0);
        }
        holders_.clear();
    }

    size_t skipped() const { return holders_.size(); }

private:
    std::vector<std::pair<pid_t, int>> holders_;
};

/* -------------------------------------------------------------------------
 * Minimal JSON escaping & lightweight key extraction (zero external deps)
 * ------------------------------------------------------------------------- */
std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

bool json_extract_string(const std::string & js, const std::string & key, std::string & val) {
    std::string pat = "\"" + key + "\"";
    size_t pos = js.find(pat);
    if (pos == std::string::npos) return false;
    pos = js.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < js.size() && (js[pos] == ' ' || js[pos] == '\t')) ++pos;
    if (pos >= js.size() || js[pos] != '"') return false;
    ++pos;
    val.clear();
    while (pos < js.size()) {
        char c = js[pos++];
        if (c == '"') return true;
        if (c == '\\' && pos < js.size()) {
            char esc = js[pos++];
            switch (esc) {
                case '"':  val.push_back('"'); break;
                case '\\': val.push_back('\\'); break;
                case '/':  val.push_back('/'); break;
                case 'n':  val.push_back('\n'); break;
                case 'r':  val.push_back('\r'); break;
                case 't':  val.push_back('\t'); break;
                default:   val.push_back(esc); break;
            }
        } else {
            val.push_back(c);
        }
    }
    return false;
}

bool json_extract_int64(const std::string & js, const std::string & key, int64_t & val) {
    std::string pat = "\"" + key + "\"";
    size_t pos = js.find(pat);
    if (pos == std::string::npos) return false;
    pos = js.find(':', pos + pat.size());
    if (pos == std::string::npos) return false;
    ++pos;
    while (pos < js.size() && (js[pos] == ' ' || js[pos] == '\t')) ++pos;
    if (pos >= js.size()) return false;
    char * endp = nullptr;
    val = std::strtoll(js.c_str() + pos, &endp, 10);
    return endp != js.c_str() + pos;
}

/* -------------------------------------------------------------------------
 * Audio decoding: fast zero-spawn RIFF/WAVE parser + ffmpeg fallback
 * ------------------------------------------------------------------------- */
uint16_t rd_u16(const uint8_t * p) {
    return static_cast<uint16_t>(p[0] | (uint16_t(p[1]) << 8));
}

uint32_t rd_u32(const uint8_t * p) {
    return static_cast<uint32_t>(p[0] | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24));
}

bool parse_wav_memory(const uint8_t * data, size_t len, std::vector<float> & pcm16k) {
    if (len < 44) return false;
    if (std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WAVE", 4) != 0) {
        return false;
    }

    uint16_t audio_fmt = 0;
    uint16_t channels = 0;
    uint32_t sample_rate = 0;
    uint16_t bits_per_sample = 0;
    const uint8_t * pcm_ptr = nullptr;
    size_t pcm_bytes = 0;

    size_t off = 12;
    while (off + 8 <= len) {
        const uint8_t * id = data + off;
        uint32_t csize = rd_u32(data + off + 4);
        off += 8;
        if (off + csize > len) {
            if (std::memcmp(id, "data", 4) == 0) {
                csize = static_cast<uint32_t>(len - off);
            } else {
                break;
            }
        }
        if (std::memcmp(id, "fmt ", 4) == 0 && csize >= 16) {
            audio_fmt       = rd_u16(data + off);
            channels        = rd_u16(data + off + 2);
            sample_rate     = rd_u32(data + off + 4);
            bits_per_sample = rd_u16(data + off + 14);
        } else if (std::memcmp(id, "data", 4) == 0) {
            pcm_ptr = data + off;
            pcm_bytes = csize;
            break;
        }
        off += csize + (csize & 1u);
    }

    if (!pcm_ptr || pcm_bytes == 0 || channels == 0 || sample_rate == 0) return false;
    if (audio_fmt != 1 && audio_fmt != 3) return false;

    const size_t bytes_per_sample = bits_per_sample / 8;
    if (bytes_per_sample == 0) return false;
    const size_t frame_bytes = bytes_per_sample * channels;
    const size_t n_frames = pcm_bytes / frame_bytes;
    if (n_frames == 0) return false;

    std::vector<float> mono(n_frames);
    for (size_t i = 0; i < n_frames; ++i) {
        float acc = 0.0f;
        for (uint16_t ch = 0; ch < channels; ++ch) {
            const uint8_t * sp = pcm_ptr + i * frame_bytes + ch * bytes_per_sample;
            float v = 0.0f;
            if (audio_fmt == 1 && bits_per_sample == 16) {
                int16_t s = static_cast<int16_t>(rd_u16(sp));
                v = static_cast<float>(s) / 32768.0f;
            } else if (audio_fmt == 1 && bits_per_sample == 24) {
                int32_t s = static_cast<int32_t>(sp[0] | (uint32_t(sp[1]) << 8) | (uint32_t(sp[2]) << 16));
                if (s & 0x800000) s |= ~0xFFFFFF;
                v = static_cast<float>(s) / 8388608.0f;
            } else if (audio_fmt == 1 && bits_per_sample == 32) {
                int32_t s = static_cast<int32_t>(rd_u32(sp));
                v = static_cast<float>(s) / 2147483648.0f;
            } else if (audio_fmt == 3 && bits_per_sample == 32) {
                std::memcpy(&v, sp, sizeof(float));
            } else {
                return false;
            }
            acc += v;
        }
        mono[i] = acc / static_cast<float>(channels);
    }

    if (sample_rate == 16000) {
        pcm16k = std::move(mono);
        return true;
    }

    const double ratio = static_cast<double>(sample_rate) / 16000.0;
    const size_t out_n = static_cast<size_t>(std::llround(static_cast<double>(n_frames) / ratio));
    if (out_n == 0) return false;
    pcm16k.resize(out_n);
    for (size_t i = 0; i < out_n; ++i) {
        double src = static_cast<double>(i) * ratio;
        size_t i0 = static_cast<size_t>(src);
        size_t i1 = std::min(i0 + 1, n_frames - 1);
        double frac = src - static_cast<double>(i0);
        pcm16k[i] = static_cast<float>(mono[i0] * (1.0 - frac) + mono[i1] * frac);
    }
    return true;
}

bool decode_with_ffmpeg_file(const std::string & path, std::vector<float> & pcm16k) {
    int pipefd[2];
    if (pipe(pipefd) != 0) return false;
    pid_t pid = fork();
    if (pid == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDOUT_FILENO);
        close(pipefd[1]);
        execlp("ffmpeg", "ffmpeg", "-v", "error", "-i", path.c_str(),
               "-ar", "16000", "-ac", "1", "-f", "f32le", "-", nullptr);
        _exit(127);
    }
    close(pipefd[1]);
    std::vector<uint8_t> raw;
    uint8_t buf[16384];
    ssize_t n;
    while ((n = read(pipefd[0], buf, sizeof(buf))) > 0) {
        raw.insert(raw.end(), buf, buf + n);
    }
    close(pipefd[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0 || raw.size() < 4) return false;
    size_t nf = raw.size() / sizeof(float);
    pcm16k.resize(nf);
    std::memcpy(pcm16k.data(), raw.data(), nf * sizeof(float));
    return true;
}

bool load_audio_file(const std::string & path, std::vector<float> & pcm16k) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(ifs)),
                               std::istreambuf_iterator<char>());
    if (parse_wav_memory(bytes.data(), bytes.size(), pcm16k)) {
        return true;
    }
    return decode_with_ffmpeg_file(path, pcm16k);
}

bool load_audio_buffer(const std::vector<uint8_t> & bytes, std::vector<float> & pcm16k) {
    if (parse_wav_memory(bytes.data(), bytes.size(), pcm16k)) {
        return true;
    }
    char tmpl[] = "/tmp/hex_asr_buf_XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0) return false;
    size_t written = 0;
    while (written < bytes.size()) {
        ssize_t w = write(fd, bytes.data() + written, bytes.size() - written);
        if (w <= 0) break;
        written += static_cast<size_t>(w);
    }
    close(fd);
    bool ok = decode_with_ffmpeg_file(tmpl, pcm16k);
    unlink(tmpl);
    return ok;
}

double compute_rms(const std::vector<float> & pcm) {
    if (pcm.empty()) return 0.0;
    double sum = 0.0;
    for (float x : pcm) sum += static_cast<double>(x) * static_cast<double>(x);
    return std::sqrt(sum / static_cast<double>(pcm.size()));
}

std::string format_srt_ts(double sec) {
    if (sec < 0.0) sec = 0.0;
    int total_ms = static_cast<int>(std::llround(sec * 1000.0));
    int h = total_ms / 3600000;
    int m = (total_ms % 3600000) / 60000;
    int s = (total_ms % 60000) / 1000;
    int ms = total_ms % 1000;
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d,%03d", h, m, s, ms);
    return buf;
}

/* -------------------------------------------------------------------------
 * Persistent Warm Parakeet HTP v73 Engine
 * ------------------------------------------------------------------------- */
struct AsrResult {
    std::string text;
    std::string srt;
    double asr_ms = 0.0;
    double audio_seconds = 0.0;
    double rms = 0.0;
    int n_tokens = 0;
    double mean_p = -1.0;   // mean token probability (confidence), -1 if unknown
    double min_p = -1.0;    // min token probability
    std::vector<std::tuple<double, double, std::string>> segments;
};

class HexParakeetEngine {
public:
    HexParakeetEngine(const std::string & model_path, bool use_gpu, int n_threads, bool verbose)
        : model_path_(model_path), use_gpu_(use_gpu), n_threads_(n_threads) {
        const char * hexlib = std::getenv("HTP_HEXLIB");
        if (!hexlib || !*hexlib) hexlib = DEFAULT_HEXLIB_DIR;

        setenv("DSPQUEUE_QUEUE_MONITOR", "2", 0);
        setenv("GGML_HEXAGON_OPFUSION", "0", 0);
        setenv("GGML_HEXAGON_MBUF", "256M,256M", 0);
        setenv("GGML_HEXAGON_LIBHTP_DIR", hexlib, 0);
        std::string adsp = std::string(hexlib) + ";/usr/lib/dsp/cdsp;/usr/lib/rfsa/adsp";
        setenv("ADSP_LIBRARY_PATH", adsp.c_str(), 0);

        parakeet_log_set(quiet_parakeet_log, verbose ? reinterpret_cast<void *>(1) : nullptr);

        auto t0 = std::chrono::steady_clock::now();
        // CRITICAL: CdspBigBankGuard MUST fork BEFORE ggml_backend_load_all() opens /dev/fastrpc-cdsp
        // in the parent process, otherwise forked children inherit the parent's FastRPC context!
        std::unique_ptr<CdspBigBankGuard> guard;
        if (use_gpu_) {
            struct stat st{};
            size_t min_mb = (stat(model_path_.c_str(), &st) == 0 && st.st_size < 500LL * 1024 * 1024) ? 256 : 900;
            guard = std::make_unique<CdspBigBankGuard>(min_mb, 4);
            skipped_slots_ = guard->skipped();
        }

        ggml_backend_load_all();

        struct parakeet_context_params cparams = parakeet_context_default_params();
        cparams.use_gpu = use_gpu_;
        cparams.gpu_device = 0;

        // Retry briefly if CDSP firmware is still tearing down an immediately preceding HTP PD (0x8000054d)
        for (int attempt = 0; attempt < 4; ++attempt) {
            ctx_ = parakeet_init_from_file_with_params(model_path_.c_str(), cparams);
            if (ctx_) break;
            if (!use_gpu_ || attempt == 3) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(100 * (attempt + 1)));
        }
        if (guard) guard->release();
        if (!ctx_) {
            throw std::runtime_error("failed to load Parakeet model: " + model_path_);
        }

        // Pre-warm HTP0 session & kernel caches with 0.25s silence
        std::vector<float> silence(4000, 0.0f);
        struct parakeet_full_params fp = parakeet_full_default_params(PARAKEET_SAMPLING_GREEDY);
        fp.n_threads = n_threads_;
        (void) parakeet_full(ctx_, fp, silence.data(), static_cast<int>(silence.size()));

        auto t1 = std::chrono::steady_clock::now();
        warm_ms_ = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    ~HexParakeetEngine() {
        if (ctx_) {
            parakeet_free(ctx_);
            ctx_ = nullptr;
        }
    }

    AsrResult transcribe_pcm(const std::vector<float> & pcm) {
        std::lock_guard<std::mutex> lock(mu_);
        AsrResult res;
        res.audio_seconds = static_cast<double>(pcm.size()) / 16000.0;
        res.rms = compute_rms(pcm);

        auto t0 = std::chrono::steady_clock::now();
        struct parakeet_full_params fp = parakeet_full_default_params(PARAKEET_SAMPLING_GREEDY);
        fp.n_threads = n_threads_;
        int rc = parakeet_full(ctx_, fp, pcm.data(), static_cast<int>(pcm.size()));
        auto t1 = std::chrono::steady_clock::now();
        res.asr_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (rc != 0) {
            throw std::runtime_error("parakeet_full failed with rc=" + std::to_string(rc));
        }

        const int n_seg = parakeet_full_n_segments(ctx_);
        std::ostringstream full_txt;
        std::ostringstream srt_out;
        int srt_idx = 1;
        double psum = 0.0;
        double pmin = 1.0;

        for (int i = 0; i < n_seg; ++i) {
            const char * seg_txt = parakeet_full_get_segment_text(ctx_, i);
            int64_t t0_f = parakeet_full_get_segment_t0(ctx_, i);
            int64_t t1_f = parakeet_full_get_segment_t1(ctx_, i);
            const int n_tok = parakeet_full_n_tokens(ctx_, i);
            res.n_tokens += n_tok;

            for (int j = 0; j < n_tok; ++j) {
                double p = static_cast<double>(parakeet_full_get_token_data(ctx_, i, j).p);
                if (!(p > 0.0)) p = std::exp(static_cast<double>(parakeet_full_get_token_data(ctx_, i, j).plog));
                if (p < 0.0) p = 0.0;
                if (p > 1.0) p = 1.0;
                psum += p;
                if (p < pmin) pmin = p;
            }

            double s0 = static_cast<double>(t0_f) * 0.01;
            double s1 = static_cast<double>(t1_f) * 0.01;
            if (n_tok > 0) {
                auto tk0 = parakeet_full_get_token_data(ctx_, i, 0);
                auto tk1 = parakeet_full_get_token_data(ctx_, i, n_tok - 1);
                s0 = static_cast<double>(tk0.t0) * 0.01;
                s1 = std::max(s0 + 0.1, static_cast<double>(tk1.t1) * 0.01);
            }

            std::string t = seg_txt ? seg_txt : "";
            while (!t.empty() && (t.front() == ' ' || t.front() == '\n')) t.erase(t.begin());
            while (!t.empty() && (t.back() == ' ' || t.back() == '\n')) t.pop_back();
            if (!t.empty()) {
                if (full_txt.tellp() > 0) full_txt << ' ';
                full_txt << t;
                res.segments.emplace_back(s0, s1, t);
                srt_out << srt_idx++ << "\n"
                        << format_srt_ts(s0) << " --> " << format_srt_ts(s1) << "\n"
                        << t << "\n\n";
            }
        }

        res.text = full_txt.str();
        res.srt = srt_out.str();
        if (res.n_tokens > 0) {
            res.mean_p = psum / static_cast<double>(res.n_tokens);
            res.min_p = pmin;
        }

        ++req_count_;
        total_asr_ms_ += res.asr_ms;
        total_audio_s_ += res.audio_seconds;
        return res;
    }

    double warm_ms() const { return warm_ms_; }
    size_t skipped_slots() const { return skipped_slots_; }
    bool use_gpu() const { return use_gpu_; }
    int n_threads() const { return n_threads_; }
    const std::string & model_path() const { return model_path_; }
    uint64_t req_count() const { return req_count_.load(); }
    double mean_asr_ms() const {
        uint64_t c = req_count_.load();
        return c ? total_asr_ms_ / static_cast<double>(c) : 0.0;
    }

private:
    std::string model_path_;
    bool use_gpu_ = true;
    int n_threads_ = 4;
    struct parakeet_context * ctx_ = nullptr;
    double warm_ms_ = 0.0;
    size_t skipped_slots_ = 0;
    std::mutex mu_;
    std::atomic<uint64_t> req_count_{0};
    double total_asr_ms_ = 0.0;
    double total_audio_s_ = 0.0;
};

/* -------------------------------------------------------------------------
 * Mode 1: Native Superwhisper SW_ASR_WORKER (stdin/stdout NDJSON)
 * ------------------------------------------------------------------------- */
int run_worker_mode(HexParakeetEngine & engine) {
    std::cout << "{\"backend\":\"" << (engine.use_gpu() ? "HTP" : "CPU")
              << "\",\"engine\":\"parakeet-tdt-0.6b-v3\",\"ready\":true,\"threads\":"
              << engine.n_threads() << ",\"vulkan_mmvq_forced\":false,\"warm_ms\":"
              << std::fixed << std::setprecision(1) << engine.warm_ms() << "}\n"
              << std::flush;

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) continue;
        int64_t rid = 0;
        (void) json_extract_int64(line, "id", rid);
        std::string wav, lang;
        if (!json_extract_string(line, "wav", wav) || wav.empty()) {
            std::cout << "{\"error\":\"audio must be mono 16kHz, at least 0.1 seconds\",\"id\":"
                      << rid << "}\n" << std::flush;
            continue;
        }
        (void) json_extract_string(line, "language", lang);
        if (lang.empty() || lang == "auto") lang = "en";

        std::vector<float> pcm;
        if (!load_audio_file(wav, pcm) || pcm.size() < 1600) {
            std::cout << "{\"error\":\"audio must be mono 16kHz, at least 0.1 seconds\",\"id\":"
                      << rid << "}\n" << std::flush;
            continue;
        }

        try {
            AsrResult r = engine.transcribe_pcm(pcm);
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3)
                << "{\"asr_ms\":" << r.asr_ms
                << ",\"audio_seconds\":" << r.audio_seconds
                << ",\"id\":" << rid
                << ",\"language\":\"" << json_escape(lang) << "\""
                << ",\"reused_audio_seconds\":0.0"
                << ",\"rms\":" << std::setprecision(5) << r.rms
                << ",\"mean_p\":" << std::setprecision(4) << r.mean_p
                << ",\"min_p\":" << std::setprecision(4) << r.min_p
                << ",\"text\":\"" << json_escape(r.text) << "\"}\n";
            std::cout << oss.str() << std::flush;
        } catch (const std::exception & e) {
            std::cout << "{\"error\":\"" << json_escape(e.what()) << "\",\"id\":"
                      << rid << "}\n" << std::flush;
        }
    }
    return 0;
}

/* -------------------------------------------------------------------------
 * Mode 2: Persistent Warm HTTP Server (/health, /v1/audio/transcriptions, /inference)
 * ------------------------------------------------------------------------- */
void send_http(int fd, int status, const char * status_text,
               const char * content_type, const std::string & body) {
    std::ostringstream hdr;
    hdr << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n";
    std::string h = hdr.str();
    (void) send(fd, h.data(), h.size(), MSG_NOSIGNAL);
    size_t sent = 0;
    while (sent < body.size()) {
        ssize_t n = send(fd, body.data() + sent, body.size() - sent, MSG_NOSIGNAL);
        if (n <= 0) break;
        sent += static_cast<size_t>(n);
    }
}

std::string to_lower_ascii(std::string s) {
    for (char & c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

void handle_http_client(int cfd, HexParakeetEngine & engine) {
    struct timeval tv{30, 0};
    setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    std::string raw;
    raw.reserve(65536);
    char buf[8192];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos && raw.size() < 65536) {
        ssize_t n = recv(cfd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
    }
    if (hdr_end == std::string::npos) {
        close(cfd);
        return;
    }

    std::string hdrs = raw.substr(0, hdr_end);
    size_t first_eol = hdrs.find("\r\n");
    std::string req_line = hdrs.substr(0, first_eol);
    std::istringstream rl(req_line);
    std::string method, path;
    rl >> method >> path;

    size_t content_length = 0;
    std::string content_type;
    bool expect_100 = false;

    size_t pos = (first_eol == std::string::npos) ? hdrs.size() : first_eol + 2;
    while (pos < hdrs.size()) {
        size_t eol = hdrs.find("\r\n", pos);
        std::string line = hdrs.substr(pos, eol == std::string::npos ? std::string::npos : eol - pos);
        pos = (eol == std::string::npos) ? hdrs.size() : eol + 2;
        size_t col = line.find(':');
        if (col == std::string::npos) continue;
        std::string k = to_lower_ascii(line.substr(0, col));
        std::string v = line.substr(col + 1);
        while (!v.empty() && (v.front() == ' ' || v.front() == '\t')) v.erase(v.begin());
        if (k == "content-length") {
            content_length = static_cast<size_t>(std::strtoull(v.c_str(), nullptr, 10));
        } else if (k == "content-type") {
            content_type = v;
        } else if (k == "expect" && to_lower_ascii(v).find("100-continue") != std::string::npos) {
            expect_100 = true;
        }
    }

    if (method == "GET" && (path == "/health" || path == "/")) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(2)
            << "{\"status\":\"ok\",\"engine\":\"parakeet-tdt-0.6b-v3\",\"backend\":\""
            << (engine.use_gpu() ? "hexagon-htp-v73" : "oryon-cpu")
            << "\",\"model\":\"" << json_escape(engine.model_path())
            << "\",\"warm\":true,\"warm_ms\":" << engine.warm_ms()
            << ",\"skipped_cdsp_slots\":" << engine.skipped_slots()
            << ",\"requests\":" << engine.req_count()
            << ",\"mean_asr_ms\":" << engine.mean_asr_ms() << "}\n";
        send_http(cfd, 200, "OK", "application/json", oss.str());
        close(cfd);
        return;
    }

    if (method != "POST" ||
        (path.rfind("/v1/audio/transcriptions", 0) != 0 && path.rfind("/inference", 0) != 0)) {
        send_http(cfd, 404, "Not Found", "application/json", "{\"error\":\"not found\"}\n");
        close(cfd);
        return;
    }

    if (content_length > 64ull * 1024ull * 1024ull) {
        send_http(cfd, 413, "Payload Too Large", "application/json", "{\"error\":\"payload too large\"}\n");
        close(cfd);
        return;
    }

    if (expect_100) {
        const char * cont = "HTTP/1.1 100 Continue\r\n\r\n";
        (void) send(cfd, cont, std::strlen(cont), MSG_NOSIGNAL);
    }

    std::vector<uint8_t> body;
    body.reserve(content_length);
    size_t body_start = hdr_end + 4;
    if (body_start < raw.size()) {
        body.insert(body.end(),
                    reinterpret_cast<const uint8_t *>(raw.data() + body_start),
                    reinterpret_cast<const uint8_t *>(raw.data() + raw.size()));
    }
    while (body.size() < content_length) {
        size_t want = std::min(sizeof(buf), content_length - body.size());
        ssize_t n = recv(cfd, buf, want, 0);
        if (n <= 0) break;
        body.insert(body.end(),
                    reinterpret_cast<const uint8_t *>(buf),
                    reinterpret_cast<const uint8_t *>(buf) + n);
    }

    std::vector<uint8_t> audio_bytes;
    std::string response_format = "json";

    if (to_lower_ascii(content_type).find("multipart/form-data") != std::string::npos) {
        size_t bpos = content_type.find("boundary=");
        if (bpos != std::string::npos) {
            std::string bnd = content_type.substr(bpos + 9);
            size_t semi = bnd.find(';');
            if (semi != std::string::npos) bnd.resize(semi);
            while (!bnd.empty() && (bnd.front() == '"' || bnd.front() == ' ')) bnd.erase(bnd.begin());
            while (!bnd.empty() && (bnd.back() == '"' || bnd.back() == ' ')) bnd.pop_back();
            std::string delim = "--" + bnd;
            std::string bstr(reinterpret_cast<const char *>(body.data()), body.size());
            size_t cur = bstr.find(delim);
            while (cur != std::string::npos) {
                cur += delim.size();
                if (cur + 2 <= bstr.size() && bstr[cur] == '-' && bstr[cur + 1] == '-') break;
                if (cur + 2 <= bstr.size() && bstr[cur] == '\r' && bstr[cur + 1] == '\n') cur += 2;
                size_t next = bstr.find(delim, cur);
                if (next == std::string::npos) break;
                size_t phend = bstr.find("\r\n\r\n", cur);
                if (phend != std::string::npos && phend < next) {
                    std::string phdr = bstr.substr(cur, phend - cur);
                    size_t pstart = phend + 4;
                    size_t pend = next;
                    if (pend >= 2 && bstr[pend - 2] == '\r' && bstr[pend - 1] == '\n') pend -= 2;
                    if (phdr.find("name=\"file\"") != std::string::npos) {
                        audio_bytes.assign(body.begin() + static_cast<ptrdiff_t>(pstart),
                                           body.begin() + static_cast<ptrdiff_t>(pend));
                    } else if (phdr.find("name=\"response_format\"") != std::string::npos) {
                        response_format = bstr.substr(pstart, pend - pstart);
                    }
                }
                cur = next;
            }
        }
    } else {
        audio_bytes = std::move(body);
    }

    std::vector<float> pcm;
    if (audio_bytes.empty() || !load_audio_buffer(audio_bytes, pcm)) {
        send_http(cfd, 400, "Bad Request", "application/json", "{\"error\":\"invalid or empty audio\"}\n");
        close(cfd);
        return;
    }

    try {
        AsrResult r = engine.transcribe_pcm(pcm);
        if (response_format == "srt") {
            send_http(cfd, 200, "OK", "text/plain; charset=utf-8", r.srt);
        } else if (response_format == "text") {
            send_http(cfd, 200, "OK", "text/plain; charset=utf-8", r.text + "\n");
        } else {
            double rtf = (r.audio_seconds > 0.0) ? (r.asr_ms / 1000.0) / r.audio_seconds : 0.0;
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2)
                << "{\"text\":\"" << json_escape(r.text) << "\""
                << ",\"elapsed_ms\":" << r.asr_ms
                << ",\"audio_seconds\":" << std::setprecision(3) << r.audio_seconds
                << ",\"rtf\":" << std::setprecision(4) << rtf
                << ",\"mean_p\":" << std::setprecision(4) << r.mean_p
                << ",\"min_p\":" << std::setprecision(4) << r.min_p
                << ",\"backend\":\"" << (engine.use_gpu() ? "hexagon-htp-v73" : "oryon-cpu") << "\""
                << ",\"engine\":\"parakeet-tdt-0.6b-v3\""
                << ",\"srt\":\"" << json_escape(r.srt) << "\""
                << ",\"segments\":[";
            for (size_t i = 0; i < r.segments.size(); ++i) {
                if (i) oss << ',';
                oss << std::setprecision(2)
                    << "{\"start\":" << std::get<0>(r.segments[i])
                    << ",\"end\":" << std::get<1>(r.segments[i])
                    << ",\"text\":\"" << json_escape(std::get<2>(r.segments[i])) << "\"}";
            }
            oss << "]}\n";
            send_http(cfd, 200, "OK", "application/json", oss.str());
        }
    } catch (const std::exception & e) {
        send_http(cfd, 500, "Internal Server Error", "application/json",
                  "{\"error\":\"" + json_escape(e.what()) + "\"}\n");
    }
    close(cfd);
}

int run_serve_mode(HexParakeetEngine & engine, const std::string & host, int port) {
    int sfd = socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) {
        std::perror("socket");
        return 1;
    }
    int one = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "invalid host: %s\n", host.c_str());
        close(sfd);
        return 1;
    }
    if (bind(sfd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        std::perror("bind");
        close(sfd);
        return 1;
    }
    if (listen(sfd, 32) != 0) {
        std::perror("listen");
        close(sfd);
        return 1;
    }

    std::fprintf(stderr,
                 "[hex-asr-daemon] Parakeet TDT 0.6B v3 warm on %s in %.1f ms (skipped %zu CDSP slots)\n"
                 "[hex-asr-daemon] Listening on http://%s:%d (/health, /v1/audio/transcriptions, /inference)\n",
                 engine.use_gpu() ? "Hexagon HTP v73" : "Oryon CPU",
                 engine.warm_ms(), engine.skipped_slots(), host.c_str(), port);

    while (!g_stop.load()) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(sfd, &rfds);
        timeval tv{0, 250000};
        int ready = select(sfd + 1, &rfds, nullptr, nullptr, &tv);
        if (ready <= 0) continue;
        int cfd = accept(sfd, nullptr, nullptr);
        if (cfd < 0) continue;
        std::thread([cfd, &engine]() {
            handle_http_client(cfd, engine);
        }).detach();
    }

    close(sfd);
    return 0;
}

/* -------------------------------------------------------------------------
 * Mode 3: Selftest / Batch Benchmark
 * ------------------------------------------------------------------------- */
int run_selftest_mode(HexParakeetEngine & engine, const std::vector<std::string> & wavs) {
    double sum_ms = 0.0;
    double sum_audio = 0.0;
    std::cout << "{\"backend\":\"" << (engine.use_gpu() ? "hexagon-htp-v73" : "oryon-cpu")
              << "\",\"engine\":\"parakeet-tdt-0.6b-v3\",\"warm_ms\":"
              << std::fixed << std::setprecision(2) << engine.warm_ms()
              << ",\"skipped_cdsp_slots\":" << engine.skipped_slots()
              << ",\"results\":[";
    for (size_t i = 0; i < wavs.size(); ++i) {
        std::vector<float> pcm;
        if (!load_audio_file(wavs[i], pcm)) {
            std::fprintf(stderr, "failed to load audio: %s\n", wavs[i].c_str());
            return 2;
        }
        AsrResult r = engine.transcribe_pcm(pcm);
        sum_ms += r.asr_ms;
        sum_audio += r.audio_seconds;
        if (i) std::cout << ',';
        std::cout << "{\"wav\":\"" << json_escape(wavs[i])
                  << "\",\"asr_ms\":" << std::setprecision(2) << r.asr_ms
                  << ",\"audio_s\":" << std::setprecision(3) << r.audio_seconds
                  << ",\"text\":\"" << json_escape(r.text) << "\"}";
    }
    double rtf = (sum_audio > 0.0) ? (sum_ms / 1000.0) / sum_audio : 0.0;
    double mean_ms = wavs.empty() ? 0.0 : sum_ms / static_cast<double>(wavs.size());
    std::cout << "],\"total_asr_ms\":" << std::setprecision(2) << sum_ms
              << ",\"mean_asr_ms\":" << mean_ms
              << ",\"total_audio_s\":" << std::setprecision(3) << sum_audio
              << ",\"rtf\":" << std::setprecision(4) << rtf << "}\n";
    return 0;
}

void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage:\n"
        "  %s --worker [-m MODEL] [-t THREADS] [--no-gpu]\n"
        "  %s --serve [--host 127.0.0.1] [--port 8089] [-m MODEL] [-t THREADS] [--no-gpu]\n"
        "  %s --selftest <wav1> [wav2 ...] [-m MODEL] [-t THREADS] [--no-gpu]\n"
        "  %s <ignored_sw_model> <ignored_sw_backend>   (auto Superwhisper SW_ASR_WORKER mode)\n",
        prog, prog, prog, prog);
}

} // namespace

int main(int argc, char ** argv) {
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    std::signal(SIGPIPE, SIG_IGN);

    std::string mode;
    std::string model = DEFAULT_MODEL_PATH;
    if (const char * em = std::getenv("HEX_ASR_MODEL")) {
        if (*em) model = em;
    } else if (const char * em2 = std::getenv("HTP_PARAKEET_MODEL")) {
        if (*em2) model = em2;
    }
    std::string host = "127.0.0.1";
    int port = 8089;
    int threads = 4;
    if (const char * et = std::getenv("HTP_THREADS")) {
        int t = std::atoi(et);
        if (t > 0 && t <= 16) threads = t;
    }
    bool use_gpu = true;
    bool verbose = false;
    std::vector<std::string> positional;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--worker") {
            mode = "worker";
        } else if (a == "--serve") {
            mode = "serve";
        } else if (a == "--selftest") {
            mode = "selftest";
        } else if ((a == "-m" || a == "--model") && i + 1 < argc) {
            model = argv[++i];
        } else if (a == "--host" && i + 1 < argc) {
            host = argv[++i];
        } else if (a == "--port" && i + 1 < argc) {
            port = std::atoi(argv[++i]);
        } else if ((a == "-t" || a == "--threads") && i + 1 < argc) {
            threads = std::atoi(argv[++i]);
        } else if (a == "--no-gpu" || a == "-ng") {
            use_gpu = false;
        } else if (a == "-v" || a == "--verbose") {
            verbose = true;
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else if (!a.empty() && a[0] != '-') {
            positional.push_back(a);
        }
    }

    // Superwhisper invokes SW_ASR_WORKER as: <bin> <model_path> <backend>
    if (mode.empty()) {
        if (positional.size() == 2) {
            mode = "worker";
        } else {
            print_usage(argv[0]);
            return 1;
        }
    }

    try {
        HexParakeetEngine engine(model, use_gpu, threads, verbose);
        if (mode == "worker") {
            return run_worker_mode(engine);
        } else if (mode == "serve") {
            return run_serve_mode(engine, host, port);
        } else if (mode == "selftest") {
            if (positional.empty()) {
                positional.push_back("third_party/whisper.cpp/samples/jfk.wav");
            }
            return run_selftest_mode(engine, positional);
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "[hex-asr-daemon] FATAL: %s\n", e.what());
        return 1;
    }
    return 0;
}
