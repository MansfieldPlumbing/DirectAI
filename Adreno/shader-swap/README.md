# One-shader substitution experiment

The target is llama.cpp's FP32 `scale_f32` shader at immutable upstream commit
`dcd387a412ca54e172a8d60eb71ef6753850c8ca` (release b11338).

`Scale.hlsl` re-authors the shader's `output = input * scale + bias` operation
for DXC-to-SPIR-V. This first experiment verifies shader interchange and the
existing backend contract before attempting quantized matrix multiplication.
FP32 here is the substitution test's precision, not a model precision policy.

Source contracts:

- [scale.comp](https://github.com/ggml-org/llama.cpp/blob/dcd387a412ca54e172a8d60eb71ef6753850c8ca/ggml/src/ggml-vulkan/vulkan-shaders/scale.comp)
- [generic_unary_head.glsl](https://github.com/ggml-org/llama.cpp/blob/dcd387a412ca54e172a8d60eb71ef6753850c8ca/ggml/src/ggml-vulkan/vulkan-shaders/generic_unary_head.glsl)
- [shader embedding](https://github.com/ggml-org/llama.cpp/blob/dcd387a412ca54e172a8d60eb71ef6753850c8ca/ggml/src/ggml-vulkan/vulkan-shaders/vulkan-shaders-gen.cpp)

The replacement retains set 0 bindings 0/1, the unary push-constant layout,
packed input/output offsets, 128 threads per workgroup, four elements per
thread, the upstream flattened dispatch indexing, and the `main` entry point.
It requests precise arithmetic rather than introducing a precision change.

Validation requires SPIR-V validation and interface inspection, an unmodified
source-built baseline, then CPU-reference `SCALE` checks through the same
backend with only the shader bytes replaced. Keep stock and replacement DLLs,
hashes, compiler identities, and raw results outside versioned files. Compare
performance only after correctness passes. A SCALE result does not establish
INT8 matmul, whole-model performance, Android compatibility, or speech.
