# hexrt — Linux ARM64 Qualcomm Hexagon HTP v73 (Snapdragon X) Full-Stack NPU Suite

End-to-end hardware-validated NPU runtime (see [Status](docs/STATUS.md) for
what is currently re-verified vs. historical), bare-metal Hexagon v73 custom skel, zero-copy DMA-BUF vision & super-resolution suite, PipeWire neural audio & webcam ISP, offline Whisper ASR & live captions, custom 2-bit/1.58-bit HVX `vlut16` LLM engine, heterogeneous MoE tooling, and upstream `omarchy-local-ai` Snapdragon X recipes.

Built and (previously) hardware-verified on **HP OmniBook 5 Laptop 14-he0xxx** (Qualcomm Snapdragon X Plus `X1P-42-100`, Hexagon HTP v73 45 TOPS INT8 with 4× 128B HVX, 1× HMX, 8 MiB VTCM, Adreno X1-45 GPU, Qualcomm Iris V4L2 M2M codec, 32 GB LPDDR5X, Omarchy Linux ARM64).

## Architecture & Tracks

| Phase | Component | Location | Key Hardware-Verified Result |
|---|---|---|---|
| **1** | `libcdsp_sysmon` + `hexstat` CLI profiler | `src/sysmon/`, `tools/hexstat.cpp` | Live NPU / HVX / HMX %, CDSP MHz, NSP temp, slot-0-dodge, ~24 mW idle |
| **1** | `btop` Hexagon NPU Panel | `../btop` (`feat/qualcomm-hexagon-npu`) | Live `Adreno` + `Hexagon` (`HVX`/`HMX`) side-by-side panels |
| **1** | Omarchy Bar NPU Widget | `omarchy-plugin/cyberzensec.npu/` | Validated with `omarchy plugin validate` (0 errors) |
| **2** | `libhexrt_core` DMA-BUF + Multi-Bank Pool | `src/core/hexrt_core.cpp`, `hexrt_pool.cpp` | `58.7 GB/s` DMA-BUF, `0.53 ms` 128 MiB CDSP mmap, `121.3 us` FastRPC RTT |
| **2** | Bare-Metal Hexagon v73 Custom Skel | `skel/hexrt_skel.c`, `skel/build_skel.sh` | Compiled natively on ARM64 via LLVM 22 (`Flags: 0x73`, 20 KB), 100% bit-exact: `0.631 ms` 4-pass VTCM Conv3x3 (14.5× vs CPU), `0.372 ms` multiplication-free 2-bit `vlut16` GEMV (42.5× vs CPU), `6.50×` 1-kick bytecode megakernel speedup |
| **2** | Linux aarch64 QNN HTP v73 Runtime + Fix | `src/core/qnn_fd_fix.c`, `src/core/hexrt_qnn.py` | Fixes Qualcomm QAIRT 2.52 faster-IPC polling bug; **732 FPS** 540p→1080p QuickSR-Small (beats Windows 11 `npu-play`!), `5.1 ms` warm context binary reload (`59.8×` faster) |
| **3** | Zero-Copy DMA-BUF Vision & VSR Suite | `src/vision/hex_gl_post.cpp`, `export_quicksr_sharp.py`, `tools/hex-vsr.py`, `hex-mpv-vsr`, `hex-gamescope`, `hex-gliff-upscale` | **1.254 ms** Adreno X1-45 zero-copy DMA-BUF SSAA+RCAS+Temporal+IGN; calibrated QuickSR-Sharp **+0.80 dB over Bicubic @ 729 FPS**; full 3-engine `Iris HW Decode \|\| Hexagon HTP v73 1440p SR \|\| Adreno 1920×1200 OLED` at **80 FPS end-to-end** |
| **4** | PipeWire Neural Audio, Dual-DSP & Webcam ISP | `src/audio/export_npu_audio.py`, `hex_pw_bridge.c`, `tools/hex-pw-audio.py`, `src/vision/export_npu_cam.py`, `tools/hex-pw-cam.py`, `services/60-fastrpc-adsp.rules` | **+7.76 dB SNR gain** (`r=0.800`) at **0.187 ms / 10 ms frame** (`53×` real-time, `1.87%` duty); **+13.33 dB** 720p low-light webcam denoise + portrait bokeh (`IoU=0.767`) at **1.89 ms (528 FPS)** |
| **5** | Hexagon Whisper ASR, Captions, Omacut & Diffusion | `patches/whisper-cpp-hexagon-htp.patch`, `tools/hex-asr-server.py`, `hex-captions.py`, `hex-captions-overlay.qml`, `hex-omacut.py`, `benchmarks/bench_diffusion_htp.py` | Patched `whisper.cpp` on `HTP0`: **68.9 ms** encode (`4.37×` vs CPU, `160×` real-time); `hex-omacut` auto-SRT + VAD + 2,974 FPS scene-index + 151 FPS RIFE-Lite; **24.5–26.7 TOPS** Diffusion UNet (`9.3–11.5×` vs 8-core Oryon) & **25.9×** SD VAE decode |
| **6** | Custom `hex-llm`, `CdspBigBankGuard`, Dev Daemons & `omarchy-local-ai` | `src/llm/hex_llm_engine.cpp`, `tools/hex-bank-run.py`, `hex-hetero-moe.py`, `hex-indexd.py`, `hex-ocr.py`, `services/hex-fim.service`, `omarchy-local-ai/` | **3,299 chunks/sec** semantic code indexer (`hex-indexd`); **4,327 t/s** (0.8B), **3,104 t/s** (2B, `8.23×`), **1,189 t/s** (4B, `9.84×`), **95.6 t/s** (35B-A3B Hybrid) prefill via `CdspBigBankGuard`; upstream `omarchy-local-ai` Snapdragon X package |
| **7** | `hex-sentinel` Local Neural Threat Defense, Behavioral Learning, CO-RE eBPF+DNS & Landlock `hex-sandbox` | `src/sentinel/`, `src/sentinel/ebpf/`, `tools/hex-sentinel.py`, `services/hex-sentinel*.service`, `omarchy-plugin/cyberzensec.sentinel/`, `tests/test_sentinel_redteam.py` | 5 strict INT8 Hexagon HTP v73 models (`power_saver`, 0 CPU fallback): **25/25 (100%) recall, 0/26 (0%) FP** across process, live DNS/C2, ELF/script, and clipboard/injection + machine-specific unsupervised INT8 behavioral autoencoder (`0.03 LSB` parity, 11.9× zero-day separation) + `feedback`/`retrain`/`SIGHUP` learning; live 4-hook CO-RE `BPF_LSM` + `systemd-resolved` DNS sensor; Landlock ABI v11 `hex-sandbox`; `Qwen3.5-2B` HTP0 triage (`995 t/s` prefill, `41.5 t/s` decode); validated Omarchy bar shield |
| **8** | Full-Duplex Hexagon HTP v73 Voice Stack (Parakeet TDT 0.6B v3 ASR + Kokoro-82M TTS + `hex-voice`) | `patches/whisper-cpp-parakeet-hexagon-htp.patch`, `src/asr/hex_parakeet_daemon.cpp`, `src/asr/export_kokoro_htp.py`, `src/asr/kokoro_g2p.py`, `tools/hex-tts.py`, `tools/hex-voice.py`, `services/hex-asr.service`, `services/hex-tts.service`, `tests/test_voice_stack.py` | **Parakeet TDT 0.6B v3 (`q4_0`) 100% on `HTP0` (`n_splits=1`)**: **162.7 ms** mean across 8 LibriSpeech clips (**66.3× real-time**, `RTF=0.0151`, **2.00% WER** — **2.27× faster & half the WER** of Omarchy stock CPU `voice-lite`, **7.9× faster** than warm HTP Whisper `large-v3-turbo`) via native C++20 `hex-asr-daemon` (direct `SW_ASR_WORKER` + OpenAI `/v1/audio/transcriptions`); **Kokoro-82M TTS** HiFi-GAN vocoder strictly on Hexagon HTP v73 (`0` CPU fallback, `Pow(x,2)->Mul(x,x)` fix, W8A8+A16-post): **63.9 ms** / 1.60 s chunk (**3.58× vs 8-core Oryon CPU**, `25× RT`, `corr=0.958`, 100% round-trip intelligible through HTP Parakeet); full offline `hex-voice` loop |
| **9** | `hex-llm v2` Real Bare-Metal 1.58-Bit / 2-Bit HVX LLM Runtime & OpenAI Server | `skel/hexrt_llm_skel.c`, `include/hexrt/llm_abi.h`, `include/hexrt/hllm_format.h`, `tools/hex-llm-pack.py`, `src/llm/hex_llm_{runtime,tokenizer,server,cli}.cpp`, `tests/test_hex_llm.cpp`, `tests/test_hex_llm_e2e.py` | **Zero QAIRT, pure bare-metal 76 KB Hexagon v73 skel (`libhexrt_llm_skel.so`) running real Microsoft `BitNet-b1.58-2B-4T` (2.4B, 30L, 128K vocab, 820 MiB `.hllm`)**: **37.66 tok/s** M=1 decode (**25.8 ms/tok**, **49.9–55.2 GB/s** double-buffered Hardware User-DMA VTCM `vlut16` GEMV, **47.6 GB/s** Q8_0 `vrmpy` `lm_head`), **58–63 tok/s** prefill, **220 ms** cold load across 11 `<=120 MiB` DMA-BUF banks; full HVX RMSNorm/SubLN, RoPE (NeoX & Norm), FP16 KV-cache GQA attention, ReLU²-GLU & SwiGLU, GGUF (`I2_S`/`TQ2_0`/`Q4_0`/`Q4_K`/`Q8_0`) + HF safetensors packer, native BPE tokenizer, and zero-dep OpenAI HTTP/SSE server (`/v1/chat/completions`, `/v1/completions`) |

## Quickstart

```bash
./scripts/bootstrap.sh
ctest --preset dev --output-on-failure
./scripts/hexrt-doctor.sh
```

(If you prefer the raw CMake flow: `cmake -S . -B build && cmake --build build -j8`, then `skel/build_skel.sh`, then `ctest --test-dir build --output-on-failure`.)

## Status

See [docs/STATUS.md](docs/STATUS.md) for the evidence-based status of each
component as of 2026-12-12. The "Key Hardware-Verified Result" column above
records historical measurements from earlier runs; not all of them are
currently re-verified (e.g. skel benchmarks fail until the skel libraries are
provisioned, and sysmon aborts when the CDSP is busy).

## Desktop Installation

Run outside any sandbox to link CLIs into `~/.local/bin/`, install the Omarchy bar plugins (`cyberzensec.npu`, `cyberzensec.sentinel`) into `~/.config/omarchy/plugins/`, and install systemd user services (`hex-pw-audio`, `hex-asr`, `hex-tts`, `hex-fim`, `hex-sentinel`, and `hex-npu-sleep-guard`):

```bash
./scripts/install-desktop-integrations.sh
```

### Deep Sleep Power Guard (`hex-npu-sleep-guard`)

Persistent Hexagon HTP / `ggml-hexagon` daemons hold CDSP `HAP_power_set` votes (`sleep_disable=TRUE`) that block SoC-wide `cxsd` / `aosd` / `ddr` collapse during Linux `deep` sleep. Enabling `hex-npu-sleep-guard.service` (`tools/hex-npu-sleep-guard.py`) holds a `systemd-logind` sleep `delay` lock, dynamically discovers and stops any active user `.service` holding `/dev/fastrpc-cdsp*` right before suspend (restoring **99.45%** `cxsd`/`aosd`/`ddr` collapse, verified via `/sys/kernel/debug/qcom_stats/`), and starts those exact services back up on wake:

```bash
systemctl --user daemon-reload
systemctl --user enable --now hex-npu-sleep-guard.service
hex-npu-sleep-guard --list
```
