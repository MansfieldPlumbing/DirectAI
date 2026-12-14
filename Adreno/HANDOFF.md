# Android Adreno backend work package

## Objective

Establish an executable Android Adreno compute path in DirectAI, then advance
to a complete, numerically verified model region. Prefer INT8 where the selected
backend supports the required arithmetic. Preserve the existing Windows
DirectML inference path and its evidence.

This is a DirectAI experiment. It does not change Kokoro-Hexagon's product
contract or establish end-to-end speech.

## Read first

1. The machine and DirectAI `AGENTS.md` instructions.
2. `Adreno/README.md`, `Adreno/RESEARCH-20261001.md`, and `Adreno/sources.json`.
3. `docs/GRAPH-BUILDER-PLAN.md` and existing DirectAI compute/plugin contracts.

Inspect Git status before editing. Preserve existing changes. Keep new work
under `Adreno/` until integration is justified by a passing experiment.
Generated files belong under ignored `output/Adreno/`; verify ignore coverage
before generating them. Do not commit native binaries, models, device logs,
credentials, or identifying validator information. Ask before pushing,
deleting, or rewriting history.

## First deliverable: checked GPU matrix multiplication

Produce a reproducible PowerShell entry point that acquires verified inputs,
builds the selected experiment, runs it on an available validator, and saves
a compact result. Use approved Verb-Noun names. Keep orchestration separate
from backend implementation and validate shapes and storage bounds before
dispatch.

Start with direct Vulkan compute and a small matrix-multiplication shader.
ONNX Runtime is optional and is not a prerequisite. Inspect the source leads
in `Adreno/ONLINE-LEADS-20261001.md` for reusable, licensed kernels. Acquire
any reused source at an immutable revision and verify its digest. Existing
GLSL shaders can retain their supported compiler; use DXC-to-SPIR-V for
authored HLSL where appropriate. HLSL is not a prerequisite either.

Own the minimal buffer, descriptor, pipeline, dispatch, synchronization, and
result-validation path. Keep weights and intermediates resident across
dispatches when advancing beyond the first arithmetic test. Query
integer-dot-product features and acceleration properties before choosing a
kernel. Cooperative matrices are optional and must be queried separately.
Use a verified supported packed-dot path where available; otherwise report
the actual arithmetic implementation. Inspect the emitted SPIR-V rather than
assuming an integer dot expression selected the accelerated instruction.

ORT WebGPU and LiteRT CompiledModel remain optional comparison candidates
only if they simplify a later milestone. LiteRT-LM bindings do not establish
a general tensor-model interface. Do not spend the first milestone extracting
DirectML binaries or attempting to recreate its complete API.

### Required evidence

- Exact source revisions, dependency hashes, compiler/build options, native
  ABI, licenses, and capability-query method.
- Explicit matrix layouts, dimensions, signedness, INT8 scales/zero points,
  INT32 accumulation, rounding, saturation, and accumulator overflow bounds.
- An independent reference and comparison of every output. Include mixed
  signs, extreme values, non-tile-aligned shapes, tails, and invalid lengths.
- GPU execution placement. Disable fallback where possible; otherwise list
  each fallback. A successful load is insufficient evidence.
- Resource lifetime, cancellation/teardown behavior, and buffer bounds checks.
- Initialization, upload, execution, synchronization, and readback timing,
  plus total time, warmup, repetitions, shapes, and precision. Retain private
  raw evidence outside versioned files; publish only reviewed summaries.

CPU reference and readback are permitted in this isolated validation harness.
They do not satisfy the proposed multi-device graph hot-path contract.

If no validator is available, finish the reproducible host build, arithmetic
checks, dependency ledger, and exact device-run command. Mark physical
placement, latency, and device correctness unverified rather than inventing
results.

## Second deliverable: one complete graph region

After matrix correctness and placement pass, inspect one whole representative
graph. Choose a legal region and record every live input/output, shape, layout,
precision, dependency, and supported operator. Keep preprocessing inside the
graph where supported and numerically verified. Compile the region rather
than introducing per-operator PowerShell scheduling.

Select a small representative region before attempting a full speech model.
Any model-specific implementation must derive from pinned original source and
weights. Compare identical inputs and weights against its declared baseline;
quantization requires its own numerical and model-quality gate.

## Checkout boundaries

Do not modify, build in, restore packages in, or use another project's local
checkout as an input. Acquire reusable external source from its published
repository at an immutable commit, verify its digest, and keep it within this
project's ignored output/cache area. The research checkpoint's Subsystem
observations are leads only; they are not reproducible dependency inputs.

## Completion report

Report the runnable command, implemented backend, arithmetic/placement results,
timing boundaries, remaining unsupported operations, and the next concrete
gate. Distinguish host verification from physical execution. Keep existing
working paths intact until the replacement has equivalent evidence.
