# hexrt Status

Evidence-based status of each component. Every row reflects what was actually
measured on hardware or in CI. Latest verification pass: **2026-12-27** on
HP OmniBook 5 Laptop 14-he0xxx (Qualcomm Snapdragon X Plus `X1P-42-100`,
Hexagon HTP v73, Omarchy Linux ARM64).

| Component | State | Hardware / Environment | Last verified | Notes / Known limitations |
|---|---|---|---|---|
| CMake native + compat builds (`-DHEXRT_USE_COMPAT_FASTRPC=ON/OFF`) | verified | HP OmniBook 5 (`aarch64`) + GitHub Actions (`ubuntu-24.04` / `ubuntu-24.04-arm`) | 2026-12-26 | Builds cleanly with `-Wall -Wextra -Wpedantic`; hardware tests skip cleanly (exit 77) when skels, models, or CDSP are absent |
| `libcdsp_sysmon` + `hexstat` CLI | verified | HP OmniBook 5 (HTP v73, `hp-omnibook-5-firmware 20261102-4`, `fastrpc 1.0.10-2`) | 2026-12-26 | Leader/follower shared cache (`$XDG_RUNTIME_DIR/hexrt-sysmon.{lock,cache}`, 6 s TTL, 3 s backoff) + bounded slot-0-dodge `poll()`/`waitpid`; runs concurrently alongside active `llama-server` / ASR daemons. `test_sysmon_cache` runs in CI without hardware |
| `hex-npu-sleep-guard` | verified | HP OmniBook 5 (HTP v73) + CI (`test_sleep_guard`) | 2026-12-26 | Dynamically pauses user services holding `/dev/fastrpc-cdsp*` across `deep` sleep so `cxsd`/`aosd`/`ddr` collapse cleanly (99.45%), and restarts them on wake |
| `hex-llm v2` (bare-metal 194 KB Hexagon `v73`/`v79`/`v81` HMX+HVX skel: BitNet-2B + Llama-3.2-1B/3B + Qwen3-4B Q4_0, Q8 KV 16K, OpenAI tools) | verified | HP OmniBook 5 (HTP v73, zero QAIRT) | 2026-12-28 | **BitNet-2B**: `857.9 tok/s` `--pp 64` / `668.5 tok/s` `--pp 256` / `504.4 tok/s` `--pp 512` HMX W8A8 prefill, `57.9–62.4 tok/s` decode, `216 ms` load. **Llama-3.2-1B Q4_0**: `826.1 tok/s` `--pp 64` / `583.9 tok/s` `--pp 256`, `67.0 tok/s` decode (`60.5 GB/s` BW), `274 ms` load. **Llama-3.2-3B Q4_0 (`--kv-q8`, 16K ctx)**: `403.5 tok/s` `--pp 64` / `293.5 tok/s` `--pp 512`, `28.3 tok/s` decode (`62.5 GB/s` BW, `1.84x` faster attn vs FP16 KV), `736 ms` load. **Qwen3-4B Q4_0 (`--kv-q8`, 8K ctx, QK-Norm)**: `329.0 tok/s` `--pp 64` / `289.2 tok/s` `--pp 256` (`M=64` HMX), `22.6 tok/s` decode (`60.0 GB/s` BW), `715 ms` load, `0.27 s` TTFT with `--no-thinking`, live OpenAI `tool_calls` (`1.5 s`) + multi-turn cached tool reply (`0.97 s`). Also verified: `test_hex_llm` `[7b]`/`[7c]` Q8_0 GQA attention (`cos=0.999991`/`0.999992`), multi-arch `v73`/`v79`/`v81` skel builds (`Flags: 0x73/0x79/0x81`), `<think>` `reasoning_content` streaming, KV prefix cache (`7.8x`), idle CDSP power release, Bearer auth, `31.6 ms` `SIGTERM`, hardened Podman container |
| `core_bench` / `skel_bench` | verified | HP OmniBook 5 (HTP v73) | 2026-12-12 | Both pass with locally built `libhexrt_skel.so` (`HEXRT_METHOD_HWINFO` round-trip) |
| Parakeet TDT 0.6B v3 HTP ASR (`q4_0` / `q8_0`) | verified | HP OmniBook 5 (HTP v73) | 2026-12-26 | Pinned `whisper.cpp` `45acbba` + HTP patch; `122.4 ms` median (`2.55%` WER on 40 LibriSpeech clips, `0.00%` WER on 46.97 s split, `5.47 core-ms/s` CPU) |
| QNN HTP v73 runtime | verified | HP OmniBook 5 (HTP v73) | 2026-12-12 | Requires `LD_PRELOAD=build/libhexrt_qnn_fix.so` and semicolon-separated `ADSP_LIBRARY_PATH`. Pinned `onnxruntime-qnn` executes on HTP but cannot reload its own saved context binary (`QNN_COMMON_ERROR_SYSTEM_COMMUNICATION`) |
| `models/manifest.json` | beta | HP OmniBook 5 | 2026-12-26 | Records SHA-256 sums for 28 runtime model artifacts; model binaries are not committed |
| Repo hygiene & GitHub Actions CI | verified | `.github/workflows/ci.yml` (`ubuntu-24.04`, `ubuntu-24.04-arm`) | 2026-12-26 | Apache-2.0 LICENSE/NOTICE, `scripts/check-paths.sh`, compat CMake build, `ctest -L unit --no-tests=error`, and Python syntax checks on every push/PR |
| Historical Phase 3–6 benchmarks (VSR, PipeWire audio/cam, Diffusion, `hex-indexd`) | historical | Snapdragon X Plus (HTP v73) | 2026-12-12 | Measured in earlier passes; not re-run in the 2026-12-26 pass |

## Test Exit-Code Contract

- `0` = PASS, `77` = SKIP (with reason on stderr), `1` = FAIL.
- `HEXRT_HIL_STRICT=1` turns every hardware SKIP into a hard FAIL.
- Unit tests (`ctest -L unit --output-on-failure --no-tests=error`) require no Qualcomm SDK or CDSP hardware and run in GitHub Actions CI.
- Strict HIL run (with competing FastRPC clients stopped):
  `HEXRT_HIL_STRICT=1 ctest --test-dir build -L hil --output-on-failure`.
- `test_qnn_runtime` re-execs itself with `LD_PRELOAD` for the QAIRT faster-IPC fix; run via `ctest`, not directly under `pytest`.
