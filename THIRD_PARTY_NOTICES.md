# Third-Party Notices

hexrt incorporates or depends on the following third-party software and
tooling. License texts are named or linked, not reproduced in full.

## Dependencies and referenced components

| Component | Copyright / Owner | License | In this repository? |
|---|---|---|---|
| QAIRT / QNN (Qualcomm AI Runtime / Qualcomm Neural Network SDK) | Qualcomm Technologies, Inc. | Proprietary — Qualcomm Software Development Kit license terms | **No** — not redistributed |
| libcdsprpc (Hexagon remote DSP RPC library, incl. libcdsprpc.so) | Qualcomm Technologies, Inc. | Proprietary — distributed with the Qualcomm SDK | **No** — not redistributed |
| Hexagon LLVM toolchain (compiler used to build Hexagon HTP binaries) | Qualcomm Technologies, Inc. | Proprietary — Qualcomm SDK terms | **No** — not redistributed |
| llama.cpp | GitHub Inc. and llama.cpp contributors | MIT License | Referenced / vendored upstream; see `third_party/` |
| whisper.cpp | Georg Gerasimov and whisper.cpp contributors | MIT License | Vendored under `third_party/whisper.cpp` |
| PipeWire (and WirePlumber) | PipeWire authors | MIT License | System dependency, not vendored |
| ONNX Runtime | Microsoft Corporation | MIT License | Python dependency (PyPI wheel) |
| btop | aristocratos | Apache License 2.0 | System/monitoring tool, not vendored |

## Components NOT redistributed

The following are **not** included in, or redistributed with, this
repository, and must be obtained by the user directly from Qualcomm under
Qualcomm's own license terms:

- **QAIRT / QNN SDK** — Qualcomm AI Engine Direct runtime and the QNN SDK,
  including the Hexagon backend libraries. Download from Qualcomm
  (developer.qualcomm.com) under the applicable Qualcomm license.
- **libcdsprpc.so** — the FastRPC shared library used to talk to the
  Hexagon DSP. Shipped as part of the Qualcomm SDK / QNN; not redistributable
  by this project.
- **Hexagon LLVM toolchain** — the Qualcomm SDK compiler used to build
  HTP-ready binaries. Not redistributable.
- **Provisioned model artifacts** — quantized/context-binary model files
  (e.g. `.bin` context binaries, ONNX/LLM weights obtained from third
  parties) are user-supplied and are not redistributed here.

Users must independently acquire the Qualcomm SDK components above. hexrt
contains only the wrapper/runtime code, tooling, and application code.

## License texts

- Apache License 2.0: https://www.apache.org/licenses/LICENSE-2.0
- MIT License: https://opensource.org/license/MIT
  (llama.cpp: https://github.com/ggml-org/llama.cpp/blob/master/LICENSE,
   whisper.cpp: https://github.com/ggml-org/whisper.cpp/blob/master/LICENSE,
   PipeWire: https://gitlab.freedesktop.org/pipewire/pipewire/-/blob/master/COPYING,
   ONNX Runtime: https://github.com/microsoft/onnxruntime/blob/main/LICENSE,
   btop: https://github.com/aristocratos/btop/blob/main/LICENSE)
- Qualcomm SDK terms: as provided with the QAIRT/QNN SDK download from
  Qualcomm Technologies, Inc.
