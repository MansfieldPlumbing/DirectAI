# Implementation leads from primary sources

Reviewed 2026-10-01. These are rolling documentation/source leads, not pinned
dependencies or local execution results. Pin revisions and digests before reuse.

## Assessment

Android GPU inference and HLSL-to-SPIR-V are established engineering routes.
They support pursuing the experiment. They do not establish that translating
DirectML reproduces its graph compiler, driver meta commands, or performance.
The practical first milestone remains checked arithmetic and actual placement.

## Useful precedents

- [ncnn Vulkan FAQ](https://github.com/Tencent/ncnn/wiki/FAQ-ncnn-vulkan)
  lists Qualcomm Android as known working. Its
  [Vulkan implementation notes](https://github.com/Tencent/ncnn/wiki/vulkan-notes)
  explain weight upload, pipeline creation, command recording, and precision
  controls. This is a concrete graph-runtime reference; operator and INT8
  coverage still need individual verification.
- [llama.cpp OpenCL backend](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/OPENCL.md)
  is explicitly Adreno-oriented, includes Android build instructions and
  Adreno-optimized kernels, and lists Q8_0 among supported formats. Q8_0 support
  does not prove arbitrary INT8-activation GEMM. Inspect this route alongside
  Vulkan before committing to a custom backend; do not infer portable latency.
- [ORT native WebGPU provider](https://onnxruntime.ai/docs/execution-providers/WebGPU-ExecutionProvider.html)
  documents Dawn/Vulkan on Android and graph capture for static shapes running
  entirely on WebGPU. Android package availability and quantized operator
  coverage must be checked against the selected revision.
- [DXC documentation](https://github.com/microsoft/DirectXShaderCompiler/blob/main/docs/SPIR-V.rst)
  establishes HLSL-to-SPIR-V and describes ordinary integer vector dot as
  integer multiply/add lowering. The
  [Shader Model 6.4 documentation](https://github.com/microsoft/DirectXShaderCompiler/wiki/Shader-Model-6.4)
  describes packed 8-bit dot-product intrinsics. Verify the exact compiled
  SPIR-V and enabled target features; ordinary HLSL dot does not itself prove
  use of accelerated packed integer-dot instructions.

## Recommendation for the feasibility pass

Compare actual deployment and operator coverage of ORT WebGPU, existing
Adreno OpenCL kernels, and a bounded custom Vulkan shader. Use the smallest
supported route that passes the same numerical and placement gates. Keep this
comparison bounded; it should produce a runnable experiment rather than a new
general inference framework.
