# hexrt — Linux ARM64 Qualcomm Hexagon HTP v73 (Snapdragon X) NPU Suite

[![CI](https://github.com/CyberZenSec/hexrt/actions/workflows/ci.yml/badge.svg)](https://github.com/CyberZenSec/hexrt/actions/workflows/ci.yml)

Open-source Linux ARM64 runtime, bare-metal Hexagon v73 custom skels, NPU profiler, deep-sleep guard, and media/voice/LLM tooling for Qualcomm Snapdragon X laptops (Hexagon HTP v73, 45 TOPS INT8, 4x 128B HVX, 1x HMX, 8 MiB VTCM).

Built and hardware-verified on **HP OmniBook 5 Laptop 14-he0xxx** (Qualcomm Snapdragon X Plus `X1P-42-100`, Hexagon HTP v73, Adreno X1-45 GPU, Qualcomm Iris V4L2 M2M codec, 32 GB LPDDR5X, Omarchy Linux ARM64). See [docs/STATUS.md](docs/STATUS.md) for current verification dates and caveats.

## Highlights & Quickstarts

### 1. `hex-llm v2` — Bare-Metal 1.58-Bit / 2-Bit / Q4_0 Hexagon (v73/v79/v81) LLM Runtime (Zero QAIRT)

A **194 KB** custom Hexagon C skel (`libhexrt_llm_skel.so`, compiled natively with open-source LLVM 22 for Hexagon `v73`, `v79`, and `v81`—no Qualcomm QAIRT/QNN SDK required) running real **1B–4B** models end-to-end on HTP v73 with bare-metal **HMX W8A8 batched prefill**, **4-thread HVX DMA-pipelined decode**, and **INT8 (`Q8_0`) KV cache up to 16K context**:

- **`BitNet-b1.58-2B-4T` (1.58-bit `I2_S` / `TQ2_0`)**: **857.9 tok/s** `--pp 64` (`74.6 ms`) / **668.5 tok/s** `--pp 256` / **504.4 tok/s** `--pp 512` HMX W8A8 prefill; **57.9–62.4 tok/s** decode; **216 ms** warm load
- **`Llama-3.2-1B-Instruct-Q4_0` (lossless block-32 Q4_0 `W4A8`)**: **826.1 tok/s** `--pp 64` (`77.5 ms`) / **583.9 tok/s** `--pp 256` / **412.0 tok/s** `--pp 512` HMX W8A8 prefill; **67.0 tok/s** decode (**`60.5 GB/s`** BW); **274 ms** warm load
- **`Llama-3.2-3B-Instruct-Q4_0` (`--kv-q8`, 16K context)**: **403.5 tok/s** `--pp 64` (`126 ms` TTFT) / **293.5 tok/s** `--pp 512`; **28.3 tok/s** decode (**`62.5 GB/s`** effective DRAM BW); **736 ms** warm load (`3.14 GiB` single CDSP session)
- **`Qwen3-4B-Q4_0` (`--kv-q8`, 8K context, QK-Norm)**: **329.0 tok/s** `--pp 64` / **289.2 tok/s** `--pp 256` HMX W8A8 (`M=64`); **22.6 tok/s** decode (**`60.0 GB/s`** BW); **715 ms** warm load; `0.27 s` TTFT with `--no-thinking`, verified live OpenAI tool calling (`1.5 s`) + multi-turn KV-cached tool reply (`0.97 s`)
- Zero-dependency **OpenAI agent HTTP/SSE server** (`hex-llm serve`) with `tools`/`tool_choice`/`tool_calls` (non-streaming + SSE `delta.tool_calls`), `<think>` `reasoning_content` streaming splitter, `--no-thinking` / `enable_thinking: false` (`voice_brains` mode), `--api-key-file` Bearer auth, multi-turn KV prefix caching (`7.8x` speedup), `--kv-q8` INT8 KV cache (`16K` ctx), automatic idle CDSP power release (`--idle-power-ms`), fast `SIGTERM` shutdown, and 100%-from-source multi-arch (`v73`/`v79`/`v81`) ARM64 containers (`omarchy-local-ai/images/hex-llm/Containerfile`)

```bash
# 1. Build host tools + bare-metal Hexagon v73 skels
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j"$(nproc)"
./skel/build_skel.sh

# 2. Pack a BitNet HF safetensors dir, or a Q4_0 GGUF losslessly into .hllm
python3 tools/hex-llm-pack.py /path/to/bitnet-b1.58-2B-4T -o bitnet-b1.58-2B-4T.hllm
python3 tools/hex-llm-pack.py /path/to/Llama-3.2-1B-Instruct-Q4_0.gguf --mode q4_0 -o llama-3.2-1b-q4_0.hllm

# 3. Benchmark, generate, or serve OpenAI-compatible HTTP/SSE on HTP v73
./build/hex-llm bench -m bitnet-b1.58-2B-4T.hllm --pp 64 --tg 64
./build/hex-llm run   -m llama-3.2-1b-q4_0.hllm --chat -p "Explain what a Hexagon DSP is in one sentence."
./build/hex-llm serve -m bitnet-b1.58-2B-4T.hllm --host 127.0.0.1 --port 8090
```

### 2. `hexstat` — Live Hexagon CDSP SysMon Profiler

Reports live NPU %, HVX %, HMX %, CDSP MHz, NSP/GPU/CPU thermals, and battery power with a slot-0-dodge FastRPC initializer and a **leader/follower shared telemetry cache** (`$XDG_RUNTIME_DIR/hexrt-sysmon.cache`) so multiple widgets and CLI tools share a single CDSP FastRPC session concurrently.

- **Omarchy (`aarch64`):** packaged in the official `omarchy` repository ([omacom/omarchy-pkgs#5646](https://github.com/omacom/omarchy-pkgs/pull/5646)):
  ```bash
  sudo pacman -S hexstat
  hexstat --once
  ```
- **Companion Omarchy bar plugins:** [CyberZenSec/omarchy-npu](https://github.com/CyberZenSec/omarchy-npu) (`cyberzensec.npu`) and [CyberZenSec/omarchy-fan](https://github.com/CyberZenSec/omarchy-fan) (`cyberzensec.fan`), plus Qualcomm Adreno/Hexagon `btop` panels ([omacom/omarchy-pkgs#5351](https://github.com/omacom/omarchy-pkgs/pull/5351)).

### 3. `hex-npu-sleep-guard` — Deep-Sleep Battery Saver for Persistent HTP Daemons

Persistent `ggml-hexagon` / HTP daemons hold CDSP `HAP_power_set` (`sleep_disable=TRUE`) votes that block SoC-wide `cxsd` / `aosd` / `ddr` collapse during Linux `deep` sleep (tracked upstream in [ggml-org/llama.cpp#35320](https://github.com/ggml-org/llama.cpp/issues/35320), with idle power-release work in [#35557](https://github.com/ggml-org/llama.cpp/pull/35557)).

Until upstream idle power release lands in every runtime, `hex-npu-sleep-guard` (`tools/hex-npu-sleep-guard.py`, zero C++ deps) holds a `systemd-logind` sleep `delay` lock, dynamically stops any user `.service` holding `/dev/fastrpc-cdsp*` right before suspend (restoring **99.45%** `cxsd`/`aosd`/`ddr` collapse), and restarts those exact services on wake:

```bash
install -Dm755 tools/hex-npu-sleep-guard.py ~/.local/bin/hex-npu-sleep-guard
install -Dm644 services/hex-npu-sleep-guard.service ~/.config/systemd/user/hex-npu-sleep-guard.service
systemctl --user daemon-reload
systemctl --user enable --now hex-npu-sleep-guard.service
hex-npu-sleep-guard --list
```

## Full Architecture & Tracks

| Phase | Component | Location | Hardware Result |
|---|---|---|---|
| **1** | `libcdsp_sysmon` + `hexstat` CLI profiler | `src/sysmon/`, `tools/hexstat.cpp` | Live NPU / HVX / HMX %, CDSP MHz, NSP temp, slot-0-dodge, leader/follower cache, ~24 mW idle; packaged in Omarchy (`pacman -S hexstat`) |
| **1** | `btop` Adreno + Hexagon NPU panels | [omacom/omarchy-pkgs#5351](https://github.com/omacom/omarchy-pkgs/pull/5351) | Live `Adreno` + `Hexagon` (`HVX`/`HMX`) side-by-side panels |
| **1** | Omarchy Bar NPU Widget | [CyberZenSec/omarchy-npu](https://github.com/CyberZenSec/omarchy-npu) (mirrored in `omarchy-plugin/cyberzensec.npu/`) | Published & verified on Omarchy Plugin Marketplace |
| **2** | `libhexrt_core` DMA-BUF + Multi-Bank Pool | `src/core/hexrt_core.cpp`, `hexrt_pool.cpp` | `58.7 GB/s` DMA-BUF, `0.53 ms` 128 MiB CDSP mmap, `121.3 us` FastRPC RTT |
| **2** | Bare-Metal Hexagon v73 Custom Skel | `skel/hexrt_skel.c`, `skel/build_skel.sh` | Compiled natively on ARM64 via LLVM 22 (`Flags: 0x73`, 20 KB), bit-exact: `0.631 ms` VTCM Conv3x3 (`14.5x` vs CPU), `0.372 ms` 2-bit `vlut16` GEMV (`42.5x` vs CPU) |
| **2** | Linux aarch64 QNN HTP v73 Runtime + Fix | `src/core/qnn_fd_fix.c`, `src/core/hexrt_qnn.py` | Fixes Qualcomm QAIRT 2.52 faster-IPC polling bug; **732 FPS** 540p->1080p QuickSR-Small |
| **3** | Zero-Copy DMA-BUF Vision & VSR Suite | `src/vision/hex_gl_post.cpp`, `tools/hex-vsr.py`, `hex-mpv-vsr`, `hex-gamescope`, `hex-gliff-upscale` | **1.254 ms** Adreno X1-45 zero-copy DMA-BUF SSAA+RCAS+Temporal+IGN; **80 FPS** end-to-end Iris decode \|\| HTP SR \|\| Adreno OLED |
| **4** | PipeWire Neural Audio, Dual-DSP & Webcam ISP | `src/audio/`, `tools/hex-pw-audio.py`, `tools/hex-pw-cam.py`, `services/60-fastrpc-adsp.rules` | **+7.76 dB** SNR at `0.187 ms` / 10 ms frame (`53x` RT); **+13.33 dB** 720p webcam denoise + bokeh at `1.89 ms` (`528 FPS`) |
| **5** | Hexagon Whisper ASR, Captions, Omacut & Diffusion | `patches/whisper-cpp-hexagon-htp.patch`, `tools/hex-asr-server.py`, `hex-captions.py`, `hex-omacut.py` | Patched `whisper.cpp` on `HTP0`: `68.9 ms` encode (`4.37x` vs CPU); `24.5–26.7 TOPS` Diffusion UNet |
| **6** | `CdspBigBankGuard` & Dev Daemons | `tools/hex-bank-run.py`, `hex-hetero-moe.py`, `hex-indexd.py`, `hex-ocr.py`, `services/hex-fim.service` | `3,299 chunks/sec` semantic code indexer; `4,327 t/s` (0.8B) / `3,104 t/s` (2B) prefill via `CdspBigBankGuard` |
| **7** | Full-Duplex Hexagon HTP v73 Voice Stack (Parakeet TDT 0.6B v3 + Kokoro-82M) | `patches/whisper-cpp-parakeet-hexagon-htp.patch`, `src/asr/hex_parakeet_daemon.cpp`, `src/asr/export_kokoro_htp.py`, `tools/hex-tts.py`, `tools/hex-voice.py` | **Parakeet TDT 0.6B v3 (`q4_0`) 100% on `HTP0`**: `122.4 ms` median across 40 LibriSpeech clips (`2.55%` WER, `5.5 core-ms/s` CPU); Kokoro HiFi-GAN vocoder on HTP v73 (`63.9 ms` / 1.6 s chunk) |
| **8** | `hex-llm v2` Bare-Metal 1.58-Bit / 2-Bit / Q4_0 HMX+HVX LLM Runtime | `skel/hexrt_llm_skel.c`, `tools/hex-llm-pack.py`, `src/llm/hex_llm_{runtime,tokenizer,server,cli}.cpp` | **BitNet-2B**: **857.9 tok/s** `--pp 64` HMX W8A8 prefill, **57.9–62.4 tok/s** decode, **216 ms** load; **Llama-3.2-1B Q4_0**: **826.1 tok/s** `--pp 64` / **583.9 tok/s** `--pp 256` HMX W8A8 prefill, **67.0 tok/s** decode (**60.5 GB/s** BW), **274 ms** load (`158 KB` skel, zero QAIRT) |

## Build & Test

```bash
# Generic Linux / CI (no Qualcomm SDK required)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DHEXRT_USE_COMPAT_FASTRPC=ON
cmake --build build -j"$(nproc)"
ctest --test-dir build -L unit --output-on-failure

# Snapdragon X host (with system fastrpc + Hexagon SDK)
./scripts/bootstrap.sh
ctest --preset dev --output-on-failure
./scripts/hexrt-doctor.sh
```

## Full Desktop Installation (Omarchy)

Run outside any sandbox to link all CLIs into `~/.local/bin/`, install the NPU bar plugin, and copy the systemd user units:

```bash
./scripts/install-desktop-integrations.sh
```

## License

Apache-2.0 (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).
