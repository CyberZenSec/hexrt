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
| `hex-llm v2` (bare-metal 158 KB Hexagon v73 HMX+HVX skel: `BitNet-b1.58-2B-4T` + native block-32 `Q4_0` W4A8) | verified | HP OmniBook 5 (HTP v73, zero QAIRT) | 2026-12-27 | **BitNet-2B**: `857.9 tok/s` `--pp 64` / `668.5 tok/s` `--pp 256` / `504.4 tok/s` `--pp 512` HMX W8A8 prefill (`M=64`), `57.9–62.4 tok/s` decode (`16.6 ms/tok` DSP, `51.5 GB/s` BW; `53.6 tok/s` at seq 256–384), `216 ms` warm load. **Llama-3.2-1B-Instruct-Q4_0** (`--mode q4_0` lossless GGUF Q4_0, `HLLM_DTYPE_Q4_0_HVX128`): `826.1 tok/s` `--pp 64` / `583.9 tok/s` `--pp 256` / `412.0 tok/s` `--pp 512` bare-metal HMX W8A8 prefill (`M=64`, `0.48 ms/tok` GEMM, zero-shuffle HVX unpack, automatic HVX fallback for small deltas `<8` tok), `67.0 tok/s` decode (`14.4 ms/tok` DSP, `60.5 GB/s` effective BW; `56.1 tok/s` at seq 256), `274 ms` warm load, 64/64 greedy tokens identical to HVX, verified in `test_hex_llm` `[6b]` & `[9a]`/`[9b]`/`[9c]`. Also verified: `4096` native context, KV prefix reuse (`7.8x` multi-turn prefill speedup, bit-exact parity), automatic idle CDSP DCVS/`sleep_disable` release (`--idle-power-ms`), `--api-key-file` Bearer auth, SSE `usage` chunks, `31.6 ms` `SIGTERM` exit, and 194 MB hardened rootless Podman container (`11.8 s` networkless `hex-llm-prepare` / `0.37 s` reuse, `0.35 s` `podman stop`) |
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
