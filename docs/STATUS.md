# hexrt Status

Honest, evidence-based status of each component. Every row reflects what was
actually measured; nothing is marked verified without a measurement behind it.
Last measurement pass: **2026-12-12** on HP OmniBook 5 (Qualcomm Snapdragon X
Plus `X1P-42-100`, Hexagon HTP v73, Omarchy Linux ARM64).

| Component | State | Hardware | Last verified | Known limitation |
|---|---|---|---|---|
| CMake build (clean tree, `cmake -S . -B build && cmake --build`) | verified | HP OmniBook 5, Snapdragon X Plus (HTP v73) | 2026-12-12 | Clean build succeeds; skel libraries are built separately with `skel/build_skel.sh`, so hardware tests skip (exit 77) until they are staged |
| `libcdsp_sysmon` (sysmon tests) | beta | HP OmniBook 5, Snapdragon X Plus (HTP v73) | 2026-12-12 | Passes when the CDSP is free; skips with exit 77 while other FastRPC clients hold `/dev/fastrpc-cdsp` |
| `core_bench` / `skel_bench` | verified | HP OmniBook 5, Snapdragon X Plus (HTP v73) | 2026-12-12 | Both pass with the locally built `libhexrt_skel.so`. `core_bench` now measures an RPC round trip to `HEXRT_METHOD_HWINFO`; the old external `libcalculator_skel.so` dependency was removed |
| `ctest` green-build suite | verified (device free) | HP OmniBook 5, Snapdragon X Plus (HTP v73) | 2026-12-12 | Strict HIL run: 10/10 hardware tests passed (`HEXRT_HIL_STRICT=1 ctest -L hil`). `test_sandbox` and `test_gl_post` pass without hardware. Hardware tests skip with exit 77 when the CDSP is busy or skels/models are absent |
| QNN HTP v73 runtime | verified | HP OmniBook 5, Snapdragon X Plus (HTP v73) | 2026-12-12 | Requires `LD_PRELOAD=build/libhexrt_qnn_fix.so` and semicolon-separated `ADSP_LIBRARY_PATH` (QNN skel directory first). The pinned onnxruntime-qnn can compile an HTP context binary but cannot reload its own saved context binary on this platform (`QNN_COMMON_ERROR_SYSTEM_COMMUNICATION`); the test exercises real HTP execution without context-cache reload |
| `hexstat` CLI | beta | HP OmniBook 5, Snapdragon X Plus (HTP v73) | 2026-12-12 | Reported `sysmon_active=false`, NPU 0%, clock 0 MHz, NSP 36.9 C, battery 8.53 W while competing FastRPC clients held the CDSP |
| CDSP device occupancy (`/dev/fastrpc-cdsp`) | — | HP OmniBook 5, Snapdragon X Plus (HTP v73) | 2026-12-12 | `hex-asr-daemon`, `hex-tts`, `qwen-npu`/`llama-server`, and `hexstat` all use the CDSP. Tests pass when those services are stopped; otherwise hardware tests skip |
| `hex-sentinel` | experimental | HP OmniBook 5, Snapdragon X Plus (HTP v73) | 2026-12-12 | Status at measurement: `avg_npu_ms` 115.0, `duty_pct` 100, `events_total` 1505; Tier-2 server failed to become ready |
| ASR (Parakeet TDT 0.6B v3 + HTP patch) | beta | HP OmniBook 5, Snapdragon X Plus (HTP v73) | 2026-12-12 | Hermetic recipe now pinning whisper.cpp `45acbba` plus `patches/whisper-cpp-parakeet-hexagon-htp.patch`; `scripts/build-whisper-htp.sh` builds `libparakeet.so` against a local llama.cpp Hexagon install. The prebuilt daemon starts and warms on HTP v73 (1373 ms) |
| `models/` artifacts | beta | HP OmniBook 5, Snapdragon X Plus (HTP v73) | 2026-12-12 | 9.7 GB on disk. `models/manifest.json` now records 40 files with SHA-256, and `models/sentinel/*_meta.json` is tracked. Artifacts themselves are not committed |
| Generic Linux (x86_64) build | verified | CI container (no Qualcomm SDK) | 2026-12-12 | CMake falls back to `compat/fastrpc` + an error-returning `cdsprpc_stub` when the SDK headers are absent; EGL/GLES/GBM targets are optional. The resulting suite passes with hardware tests skipped |
| Repo hygiene (LICENSE / CI / pyproject) | verified | GitLab shared runner `docker-lab` | 2026-12-12 | Apache-2.0 LICENSE/NOTICE, `pyproject.toml`/`uv.lock`, bootstrap, doctor and path ratchet added. Pipeline 368 (`main`, `e97244a`) passed lint, generic build, and unit test on the shared Docker runner; the tagged HIL job remains manual. A duplicate runner registration on the NAS intermittently grabs jobs and hangs pulling its helper image; the `docker-lab` runner is the known-good executor |
| README Phase 1–9 performance figures | — | Snapdragon X Plus (HTP v73) | pre-2026-12-12 (historical) | Not re-verified in the 2026-12-12 pass; treat as results of earlier runs until re-measured |

## Notes

- "verified" means a clean build or test run was observed on the stated
  hardware on the stated date. "beta" means it runs and reports, but with
  known gaps. "experimental" means it currently fails or aborts in the
  measured configuration.
- Tests follow a single contract: exit `0` = pass, exit `77` = skip with a
  reason on stderr, exit `1` = fail. `HEXRT_HIL_STRICT=1` turns every skip
  into a failure, so a hardware runner can demand real execution.
- The strict HIL baseline was taken with all competing FastRPC clients stopped
  and `build/hexstat` temporarily moved aside (Quickshell respawns it). It is
  reproducible with:
  `HEXRT_HIL_STRICT=1 ctest --test-dir build -L hil --output-on-failure`.
- `test_qnn_runtime` re-execs itself with `LD_PRELOAD` so the QAIRT faster-IPC
  fix is active. Running it through `pytest` intentionally skips that path and
  reports a skip; the ctest runner is the supported execution path.
- Sentinel's Tier-2 server readiness failure means the detection stack is
  only partially operational; the `avg_npu_ms`/`duty_pct`/`events_total`
  figures above are from the degraded state.
