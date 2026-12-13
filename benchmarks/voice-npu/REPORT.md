# Voice-NPU Routes — Benchmark Report

Hardware: HP OmniBook 5 14-he0xxx · Snapdragon X Plus X1P-42-100 ·
Hexagon HTP v73 (45 TOPS INT8) · Adreno X1-45 · 32 GB LPDDR5X · Omarchy Linux ARM64.

Test set: 8 clips from LibriSpeech `dev-clean` (speaker 1272), 86.3 s total,
80–400 kB each, 16 kHz mono. References = official transcripts (lower-cased,
punctuation stripped for scoring).

## The three routes

| Route | Model | Runtime / backend under test |
|---|---|---|
| **A** | Parakeet TDT 0.6B v3, `q4` GGUF | Superwhisper `asr-worker` (CPU) |
| **B** | OpenAI Whisper `tiny.en` GGUF | whisper.cpp custom build → `ggml-hexagon` **HTP v73** |
| **C** | Cohere Transcribe 2B, `q4` GGUF | Superwhisper `asr-worker` (CPU) |

## Headline numbers

| Route | WER | mean latency | RTF (mean) | NPU used? |
|---|---|---|---|---|
| A — Parakeet 0.6B | **4.00 %** | **635 ms** | **0.059** | no (CPU) |
| B — whisper tiny.en | 8.50 % | 441 ms core / 543 ms wall | 0.041 core / 0.050 wall | **yes — HTP v73** |
| C — Cohere 2B | 4.50 % | 2552 ms | 0.236 | no (CPU) |

Route B, HTP vs CPU on the same whisper tiny.en model:

| | encode | core total | process wall |
|---|---|---|---|
| HTP v73 | **75.9 ms** | **440.7 ms** | **543.2 ms** |
| CPU (`-ng`) | 386.5 ms | 735.3 ms | 809.2 ms |
| speed-up | **5.09×** | 1.67× | 1.49× |

## Larger models on the HTP (whisper.cpp)

The `ggml-hexagon` backend is not limited to tiny — the full whisper family runs
on the HTP. Single 11 s clip (`jfk.wav`), HTP v73:

| model | params | encode | total |
|---|---|---|---|
| tiny.en | 39 M | 67.7 ms | 359 ms |
| base.en | 74 M | 112.2 ms | 697 ms |
| small.en | 244 M | 266.9 ms | 1576 ms |
| medium.en | 769 M | 665.8 ms | 5159 ms |
| **large-v3-turbo** | 809 M | **922.8 ms** | **3422 ms** |

Encode cost is constant per clip (whisper always pads to a 30 s window), so
short dictations are dominated by that fixed encode. Note large-v3-turbo is
*faster end-to-end than medium* despite being bigger — turbo keeps only 4
decoder layers.

### large-v3-turbo, 8-clip set (HTP vs CPU)

| | WER | encode | core total | wall |
|---|---|---|---|---|
| HTP v73 | 7.00 % | **923.5 ms** | **2520 ms** | **2650 ms** |
| CPU (`-ng`) | 7.00 % | 17556 ms | 19210 ms | 19355 ms |
| speed-up | — | **19.0×** | **7.6×** | 7.3× |

HTP and CPU produce byte-identical transcripts; the WER is limited only by
proper-noun misses (`Layton`, `Lenille`, `up guards and adam`). On CPU the
809 M model is unusable for dictation (~19 s per call); on the HTP it is a
comfortable ~2.5 s.



| clip | dur s | Parakeet CPU | Cohere CPU | whisper-tiny HTP | whisper-tiny CPU |
|---|---|---|---|---|---|
| 1272-128104-0000 | 5.86 | 405 | 1368 | 475 | 823 |
| 1272-128104-0001 | 4.82 | 224 | 900 | 392 | 566 |
| 1272-128104-0002 | 12.48 | 1121 | 3440 | 542 | 723 |
| 1272-128104-0003 | 9.90 | 452 | 3664 | 488 | 661 |
| 1272-128104-0004 | 29.40 | 1545 | 5221 | 1158 | 1509 |
| 1272-128104-0005 | 9.01 | 583 | 1299 | 418 | 607 |
| 1272-128104-0006 | 5.64 | 260 | 2548 | 431 | 891 |
| 1272-128104-0007 | 9.24 | 492 | 1976 | 441 | 694 |

## NPU feasibility — the important finding

Only **Route B actually runs on the NPU**. Routes A and C could not be moved onto
HTP on this machine, for two independent reasons:

1. **`ggml-hexagon` only has a Whisper graph.** The HTP path is the custom
   `ggml-hexagon` backend (`libggml-htp-v73.so`) linked into the whisper.cpp
   build. It has no Parakeet/TDT and no Cohere graph runner. Superwhisper's
   `asr-worker` is a separate static ggml (CPU/Vulkan only) and cannot dlopen
   `libggml-htp`.
2. **onnxruntime's QNN EP is non-functional for HTP graph execution here.**
   The bundled `onnxruntime_qnn` 2.8.0 loads, registers as provider `QNN`, and
   creates an HTP device, but every graph fails at execute:
   `QNN_GRAPH_ERROR_INVALID_HANDLE` (code 6001). Forcing `htp_arch=73` makes
   device creation fail with `QNN_DEVICE_ERROR_INVALID_CONFIG`. A plain 5-node
   Conv+Relu+GAP+Gemm probe reproduces it, so it is a runtime/firmware-arch
   mismatch, not a model problem.

Repro scripts: `qnn_probe.py`, `qnn_conv_probe.py`, `qnn_resnet_probe.py`.

## Reading the results

- **Accuracy is confounded by model size** (tiny.en 39 M vs Parakeet 0.6 B vs
  Cohere 2 B). Parakeet's 4.00 % and Cohere's 4.50 % are close; whisper tiny's
  8.50 % reflects the 39 M model, not the HTP backend (HTP and CPU give
  near-identical text — 7/8 clips word-for-word, one differing by a single name).
- **Parakeet is the best CPU latency/accuracy trade-off**: ~4× faster than
  Cohere (635 vs 2552 ms) at equal WER, RTF 0.059.
- **Route B is the only route that gives real NPU acceleration**: 5.09× on the
  encoder, 1.67× end-to-end, and stays real-time (RTF 0.04–0.05).
- For a fair "same model, two backends" number, Route B HTP vs CPU is the clean
  comparison; the three routes are three different models.

## Verdict

- Want the NPU used **today** → Route B (whisper.cpp + `ggml-hexagon`).
- Best accuracy on the NPU at usable speed → **large-v3-turbo on HTP** (~2.5 s,
  WER 7 % on this set, identical text to CPU but 7.6× faster). `small.en` is the
  sweet spot if ~1.5 s latency matters more than the last few WER points.
- Want the best local accuracy/speed on CPU → Route A (Parakeet 0.6B).
- Route C (current Superwhisper default, Cohere 2B) is the slowest at 0.236 RTF
  on CPU and has no NPU path; getting it onto HTP needs either a Cohere graph
  port to `ggml-hexagon` or a working QNN EP.

## Files

- `route_b_whisper.py` — whisper HTP/CPU runner (auto-parses timings from JSON).
- `run_superwhisper.py` — daemon runner for Parakeet/Cohere (polls session, dumps JSON).
- `analyze.py` — WER + latency aggregation.
- `gen_table.py` — markdown/CSV table generation → `results.csv`.
- `qnn_*.py` — QNN-EP HTP probes (documented failure above).
- `route_b_results.json`, `route_b_large_turbo_results.json`,
  `parakeet_results.json`, `cohere_results.json`, `results.csv`.

Environment notes:
- Whisper HTP needs `DSPQUEUE_QUEUE_MONITOR=2` and
  `ADSP_LIBRARY_PATH=<hexlib>:/usr/lib/dsp/cdsp` or it hangs at graph execution.
- Parakeet was downloaded through Superwhisper (`models download transcription`).
- Superwhisper's `voiceModelID` is only re-read on daemon restart; the daemon
  was left on **cohere-transcribe-q4** (the original setting) after the tests.

## Live integration (Route B adopted)

Superwhisper now transcribes through whisper.cpp on the Hexagon HTP.

- `SW_ASR_WORKER` is overridden via
  `~/.config/systemd/user/superwhisper.service.d/htp-worker.conf`:
  - `SW_ASR_WORKER=$HOME/Work/hexrt/tools/htp-asr-worker.py`
  - `HTP_WHISPER_MODEL=$HOME/Work/hexrt/models/ggml-large-v3-turbo.bin`
- `tools/htp-asr-worker.py` implements Superwhisper's newline-delimited JSON
  worker protocol (`{"id","wav"}` in, `{"id","text",...}` out). `wav` must be a
  file path (base64/data-URI are rejected by the real worker and the shim).
- It keeps one warm `whisper-server` (HTP) on `127.0.0.1:8141` so the model
  loads once, not per utterance. All worker processes share it via the port.
- Warm latency measured through Superwhisper (5.86 s / 9.24 s / 12.49 s clips):
  1204 / 1209 / 1445 ms. Cold first request adds ~1.6 s server load.

Revert by deleting `htp-worker.conf` and `systemctl --user daemon-reload &&
systemctl --user restart superwhisper`.

## Stock Omarchy voice stack vs NPU whisper (aarch64-qualcomm)

Omarchy's `omarchy-local-ai` already ships a voice recipe,
`parakeet-kokoro-voice` (= runtime `voice-lite`: Parakeet TDT 0.6B INT8 STT +
Kokoro TTS + Silero VAD + Smart Turn, sherpa-onnx, **CPU**), and it is the
`best voice` pick on this machine. Set it up with `omarchy models use
parakeet-kokoro-voice`; it publishes OpenAI-compatible
`/v1/audio/transcriptions` on `127.0.0.1:11435` (key in
`~/.config/omarchy/agent-local/key`).

`voice_lite_bench.py` posts the same 8 LibriSpeech clips to it. Whisper numbers
below are the warm `whisper-server` HTP rows (`language=en`, `-nt`) from
`serve_bench.py`; WER uses the same normalized word metric for every engine.

| engine | backend | mean latency | WER |
|---|---|---|---|
| **Parakeet TDT 0.6B INT8 (voice-lite, sherpa-onnx)** | CPU (stock) | **369 ms** (HTTP wall 372) | **4.00%** |
| Parakeet TDT 0.6B q4 (Superwhisper worker) | CPU | 635 ms | 4.00% |
| whisper small.en | HTP v73 | 892 ms | 8.00% |
| whisper large-v3-turbo q8_0 | HTP v73 | 1276 ms | 6.50% |
| whisper base.en | HTP v73 | 1316 ms | 6.50% |
| whisper medium.en | HTP v73 | 2304 ms | 5.50% |
| Cohere Transcribe 2B q4 (Superwhisper) | CPU | 2552 ms | 4.50% |

Aggregate RTF for voice-lite: 2954 ms across 86.34 s of audio ≈ **0.034 (29×
real-time)**, with zero WER on 6 of 8 clips (errors are proper nouns only).

**Verdict (Whisper-only):** on this Snapdragon, Omarchy's stock CPU Parakeet stack is both
**faster and more accurate** than every whisper-on-HTP configuration tested
(and than Cohere). The NPU-whisper path is a real `ggml-hexagon` capability
demo, but it is *not* the best dictation engine here — an NPU story for Omarchy
should target accelerating **Parakeet**, not replacing it with whisper.
`voice_lite_results.json` holds the per-clip text/timings.

## Phase 8 Breakthrough: Parakeet TDT 0.6B v3 + Kokoro-82M TTS on Hexagon HTP v73

Following the verdict above, we ported **Parakeet TDT 0.6B v3** (`whisper.cpp`'s
`libparakeet.so` -> `ggml-hexagon` HTP v73) and **Kokoro-82M TTS** (`QNNExecutionProvider`
HTP v73 via `hexrt_qnn.py` + `libhexrt_qnn_fix.so`) onto the NPU and eliminated
every major HTP graph bottleneck:

### Parakeet TDT 0.6B v3 optimizations (`patches/whisper-cpp-parakeet-hexagon-htp.patch`)
1. **3×3 stride-2 pre-encoder conv (`248.1 ms -> 1.97 ms`, 126× faster):** Swapped
   `mul_mat` operands (`weight [32,256]` × `im2col [32,35264]`, `k` padded 9→32, FP16)
   to dispatch on Hexagon **HMX** instead of `hvx-flat`.
2. **1×1 pointwise convs (`20.45 ms -> 0.56 ms`, 36× faster):** Replaced `im2col`
   with direct transpose + HMX `mul_mat`.
3. **Attention `probs @ V` across all 24 layers (`65.5 ms -> ~5.8 ms`, 11× faster):**
   Zero-padded `k = n_time` to a multiple of 32 so all 24 layers dispatch on `hmx-flat`
   instead of `hvx-flat`.
4. **CPU-precomputed `pos_emb` + `sched_encode` buffer reuse (`n_splits=3 -> n_splits=1`):**
   Eliminated `SIN`/`COS` CPU graph splits (100% single-shot HTP0 graph) and per-clip
   CDSP DMA reallocations.
5. **Disabled O(N²) host fusion pass (`GGML_HEXAGON_OPFUSION=0`):** Cut ~125 ms of
   ARM64 host lowering overhead per call.

### Updated 8-clip LibriSpeech scoreboard (86.34 s total audio)

| engine | backend | mean latency | 8-clip total | RTF | WER |
|---|---|---:|---:|---:|---:|
| **Parakeet TDT 0.6B v3 `q4_0` (`hex-asr-daemon`)** | **Hexagon HTP v73 (`n_splits=1`)** | **162.7 ms** | **1,302 ms (`66.3× RT`)** | **0.0151** | **2.00%** (4/200) |
| **Parakeet TDT 0.6B v3 `q8_0` (`parakeet-cli`)** | **Hexagon HTP v73 (`n_splits=1`)** | **191.4 ms** | **1,531 ms (`56.4× RT`)** | **0.0177** | **2.50%** (5/200) |
| Parakeet TDT 0.6B INT8 (`voice-lite`, sherpa-onnx) | Oryon CPU (stock) | 369.2 ms | 2,954 ms (`29.2× RT`) | 0.0342 | 4.00% (8/200) |
| Parakeet TDT 0.6B v3 `q4_0` (`parakeet-cli -ng`) | Oryon CPU (8t) | 365.2 ms | 2,921 ms (`29.6× RT`) | 0.0338 | 2.00% (4/200) |
| Parakeet TDT 0.6B q4 (Superwhisper worker) | Oryon CPU | 635 ms | — | 0.059 | 4.00% |
| Parakeet TDT 0.6B v3 `q8_0` (`parakeet-cli -ng`) | Oryon CPU (8t) | 759.3 ms | 6,075 ms (`14.2× RT`) | 0.0704 | 2.50% (5/200) |
| whisper `large-v3-turbo` q8_0 (warm server) | Hexagon HTP v73 | 1,276 ms | — | — | 6.50% |

**New verdict:** Native C++20 `hex-asr-daemon` (Parakeet TDT 0.6B v3 `q4_0` on Hexagon
HTP v73, with built-in C++ `CdspBigBankGuard`) is **2.27× faster than Omarchy's stock
CPU `voice-lite`**, **3.9× faster than Superwhisper's CPU Parakeet**, **7.8× faster than
HTP Whisper `large-v3-turbo`**, and cuts LibriSpeech WER in half (**2.00%** vs **4.00%**)
with ~0% CPU contention. Point Superwhisper directly at it with
`SW_ASR_WORKER=$HOME/Work/hexrt/build/hex-asr-daemon`.

### Clean isolated re-measurement (all other HTP servers stopped)

Measured with the resident `qwen-npu` (Qwen3.5-2B on HTP0) and `superwhisper`
(whisper-server) services **stopped**, so the full Hexagon IOVA was free. Same
8-clip LibriSpeech set, `hex-asr-daemon --selftest`, threads 4 (HTP) / 8 (CPU).

| model | backend | mean latency | 8-clip total | RTF | WER | warm-up |
|---|---|---:|---:|---:|---:|---:|
| **Parakeet `q4_0`** | **HTP v73** | **160.9 ms** | **1,287 ms** | **0.0149** | **2.00%** (4/200) | 376 ms |
| Parakeet `q4_0` | CPU 8t (`-ng`) | 352.6 ms | 2,821 ms | 0.0327 | 2.00% (4/200) | 197 ms |
| Parakeet `q8_0` | HTP v73 | 186.2 ms | 1,489 ms | 0.0172 | 2.50% (5/200) | 490 ms |
| Parakeet `q8_0` | CPU 8t (`-ng`) | 356.2 ms | 2,850 ms | 0.0330 | 2.50% (5/200) | 645 ms |
| Parakeet `f16` | HTP v73 | 177.5 ms | 1,420 ms | 0.0164 | 2.50% (5/200) | 762 ms |
| Parakeet `f16` | CPU 8t (`-ng`) | 916.8 ms | 7,335 ms | 0.0849 | 2.50% (5/200) | 966 ms |

HTP speed-up over the same daemon on CPU: `q4_0` **2.19×**, `q8_0` **1.91×**,
`f16` **5.17×**. All errors are confined to the proper nouns in clip 0004
(Linnell / Adam / …); every other clip is 0 %. `q4_0` is both the fastest and the
lowest-WER variant, so it stays the recommended model.

**Shared-IOVA caveat (why q8_0/f16 can fail live):** when the always-on
`qwen-npu` server and `whisper-server` are resident, they pin HTP IOVA. A fresh
`fastrpc_mmap` of a ≥640 MB model buffer (`q8_0` 638 MB, `f16` 1.2 GB) then fails
with *"out of IOVA space"*, while `q4_0` (340 MB) still fits. `hex-asr-daemon`'s
`CdspBigBankGuard` (`skipped_cdsp_slots`) is what lets it grab a workable bank
alongside `qwen-npu`; direct `parakeet-cli` has no such guard.

### Quantization quality evaluation (80 clips, 8 speakers)

Purpose: settle "is f16 actually better than q4_0/q8_0, or is the 8-clip result
noise?" Same `hex-asr-daemon --worker` path used live, run on 80 LibriSpeech
`dev-clean` utterances from 8 speakers (1272, 1462, 1673, 1988, 2035, 5338,
6241, 8842), 724 s of audio, **1,995 reference words**. Ran with the always-on
HTP services stopped so every model (incl. 1.2 GB f16) could map its IOVA.

| model | WER | errors / words | mean latency | size |
|---|---:|---:|---:|---:|
| Parakeet `q4_0` | 2.406 % | 48 / 1995 | **144.2 ms** | 340 MB |
| Parakeet `q8_0` | **2.055 %** | 41 / 1995 | 165.0 ms | 638 MB |
| Parakeet `f16`  | 2.105 % | 42 / 1995 | 189.4 ms | 1.20 GB |

Paired bootstrap over utterances (5,000 resamples):

- `q8_0` − `q4_0` WER = **+0.357 pp** (q8_0 better), 95 % CI **[+0.000, +0.788]** →
  *not* significant at 95 % (CI touches 0).
- `q8_0` − `f16` WER = **−0.052 pp**, 95 % CI **[−0.233, +0.102]** → **tied**;
  f16 gives no measurable quality gain over q8_0, for 15 % more latency and 1.9× the size.

Per-speaker WER (%, q4_0 / q8_0 / f16) shows speaker acoustics dominate the
quantization choice far more than the weights do:

| speaker | q4_0 | q8_0 | f16 |
|---|---:|---:|---:|
| 1272 | 2.76 | 3.15 | 3.15 |
| 1462 | 3.87 | 3.31 | 3.31 |
| 1673 | 0.25 | 0.25 | 0.25 |
| 1988 | 4.08 | 4.08 | 4.59 |
| 2035 | 4.76 | 1.79 | 2.38 |
| 5338 | 2.17 | 2.44 | 2.17 |
| 6241 | 2.08 | 2.08 | 2.08 |
| 8842 | 2.07 | 1.03 | 1.03 |

**Verdict.** All three are within ~2.0–2.4 % WER and the gaps are not
statistically significant on 2k words; the differences are almost all proper
nouns and contractions (`Mainhall`, `Rossetti`, `Antonia`, `I am` vs `I'm`). The
earlier 8-clip "q4_0 wins" was noise. **q8_0 is the sweet spot** (best WER, tied
with f16 in practice, smaller and faster than f16). **f16 is *not* worth it** — no
quality gain over q8_0. The live dictation default stays **q4_0** for one concrete
reason: at 340 MB it still maps alongside the resident `qwen-npu` server, whereas
q8_0 (638 MB) and f16 (1.2 GB) hit the shared-IOVA limit and fail to map while
other HTP workloads are pinned. If you free the NPU, switch to q8_0 for the small
accuracy edge.

Harness: `benchmarks/voice-npu/quality_eval.py` (spawns `--worker`, speaks the
Superwhisper NDJSON protocol, word-levenshtein WER). Raw: `quality_eval/*.json`.

### Kokoro-82M TTS on Hexagon HTP v73 (`src/asr/export_kokoro_htp.py`, `tools/hex-tts.py`)
- Split into pruned CPU frontend (`~50 ms`, preserving BiLSTMs + duration `/Loop`) +
  **strict 100% Hexagon HTP v73 HiFi-GAN vocoder** (`0` CPU fallback, `48× Pow(x,2)->Mul(x,x)`
  fix resolving QNN FP16/QDQ overflow, W8A8 with A16 `conv_post`, cached QNN context binary)
  + `0.43 ms` FP32 9-node iSTFT synthesis tail.
- **HiFi-GAN vocoder (T=128, 1.60 s @ 24 kHz):** **63.9 ms** on HTP v73 (**3.58× faster**
  than 8-core Oryon CPU's 229 ms, **25× real-time**, `corr=0.958`), verified end-to-end
  by transcribing HTP-synthesized speech right back through HTP Parakeet ASR (`tests/test_voice_stack.py`).
