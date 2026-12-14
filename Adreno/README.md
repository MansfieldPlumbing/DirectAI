# Adreno inference research

Research checkpoint: 2026-10-01. This directory contains source-backed findings
and a proposed Android GPU experiment. It does not contain a working Android
backend, converted model, or performance result.

See [the research checkpoint](RESEARCH-20261001.md) and
[the source ledger](sources.json).

## Candidate paths

| Target | Candidate | Established boundary |
| --- | --- | --- |
| Windows on Arm | Native DirectML / ONNX Runtime DirectML provider | Windows and Direct3D 12 runtime; ARM64 DirectML packaging is documented by Microsoft. |
| Android | ONNX Runtime native WebGPU provider, using Dawn's Vulkan backend | Documented platform route; build, operator coverage, actual placement, and model compatibility need verification. |
| Android | LiteRT CompiledModel GPU API | Documented Android OpenCL/OpenGL route; requires a compatible TFLite model and GPU runtime components. |
| Android | Authored HLSL compiled by DXC to SPIR-V | Valid shader compilation route; execution, tensor contracts, operator implementation, and graph scheduling remain application responsibilities. |

The first executable experiment should be one bounded matrix multiplication
with independently checked outputs and explicit GPU placement. Model-region
execution follows only after that gate passes. Preserve existing DirectAI
inference and its benchmark evidence during this work.

No dependency acquisition, build, inference, shader translation, or model
conversion has been performed for these candidates in this directory.
