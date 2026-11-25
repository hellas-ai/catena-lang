# Nvidia MMA compiler primitive

## Goal and scope

Add a native Nvidia tensor-core primitive to catena-lang for Ampere and later
(`sm_80+`), using BF16 inputs and F32 accumulation:

```text
mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
```

This document covers the compiler primitive only. Model kernel porting is separate.
The instruction has no cross-vendor bitwise reproducibility guarantee; portable
Qwen 3.5 numerics are covered by `QWEN35_PORTABLE_NUMERICS_PLAN.md`.

The local catena-lang dependency already supports CUDA compilation, BF16 storage
and conversion, shared memory, synchronization, and kernel launches. Its CUDA
artifact compilation already targets `sm_80`. Existing AMD WMMA lowering and its
software emulator remain unchanged.

## Interface

Expose distinct device fragment types:

```text
mma.m16n8k16.bf16.a
mma.m16n8k16.bf16.b
mma.m16n8k16.f32.acc
```

Add these operations, with each argument/result wrapped in the usual Hex `val`:

| Operation | Inputs | Result |
| --- | --- | --- |
| `mma.m16n8k16.bf16.a.pack` | Four `bf16x2` values | A fragment |
| `mma.m16n8k16.bf16.b.pack` | Two `bf16x2` values | B fragment |
| `mma.m16n8k16.f32.acc.pack` | Four F32 values | Accumulator fragment |
| `mma.m16n8k16.f32.acc.zero` | Unit | Accumulator fragment |
| `mma.m16n8k16.f32.acc.get` | Accumulator fragment, U32 index | F32 |
| `mma.m16n8k16.bf16-f32` | A fragment, B fragment, accumulator | Accumulator fragment |

Check accumulator indices against the range 0..4. A and B fragments must be
distinct types so incompatible register layouts cannot be mixed accidentally.

Register ordering follows Nvidia's documented
[m16n8k16 floating-point fragment layout](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-fragment-mma-16816-float).
Packing preserves the order of the PTX operand register lists, with the first
BF16 element in the low 16 bits of each packed register.

For lane `l`, let `g = l / 4` and `t = l % 4`:

- A registers 0..3 contain pairs at `(row, first K)` equal to `(g, 2*t)`,
  `(g+8, 2*t)`, `(g, 2*t+8)`, `(g+8, 2*t+8)`.
- B registers 0..1 contain pairs at `(first K, column)` equal to `(2*t, g)` and
  `(2*t+8, g)`.
- Accumulator element `i` represents row `g + 8*(i/2)`, column `2*t + i%2`.

All 32 lanes must participate convergently in each instruction. The instruction
does not replace barriers protecting shared-memory staging. Structural compiler
validation does not establish convergence; document this caller obligation.

## Implementation

1. Add declarations alongside the existing BF16/WMMA standard-library interface.
2. Add runtime type mappings and C++ fragment structs with four packed U32 A
   registers, two packed U32 B registers, and four F32 accumulators per lane.
3. Add lowering for pack/zero/get operations and a typed MMA IR instruction.
   Validate operand/result types, device placement, and required module support.
4. Add CUDA rendering through a small inline PTX helper. Use integer register
   constraints for packed BF16 and float register constraints for accumulators.
   Preserve the explicit instruction's arithmetic behavior regardless of the
   surrounding no-FMA compiler option.
5. Reject host execution and HIP lowering during compilation. Guard native device
   emission for `__CUDA_ARCH__ >= 800`, with a clear diagnostic for unsupported
   targets. Do not provide an implicit software fallback.
6. Include the new helper in generated support only when reachable operations
   require it. Ensure compiler source/cache fingerprinting covers the addition.

Follow the existing WMMA implementation layers in catena-lang: standard-library
declarations, runtime type lowering, operation lowering, typed IR, validation, and
GPU source rendering. Avoid introducing a generic matrix compiler or shape system
for this single instruction.

## Validation

No Nvidia GPU is available on the development machine. Keep tests requiring CUDA
tools or hardware separate from locally runnable checks.

Locally runnable checks:

- Declaration, type mapping, packing, and accumulator access tests.
- Rejection of invalid operands, host execution, and HIP lowering.
- Generated-source checks for the exact PTX instruction, operand order, and
  register constraints.
- Existing AMD WMMA compiler checks to protect current support.

Optional checks with a CUDA toolkit, without requiring a GPU:

- Compile generated CUDA for `sm_80` and inspect emitted PTX.
- Verify unsupported-target diagnostics.

Execution checks on an external Nvidia GPU:

- One-hot inputs identifying every A/B register and output coordinate.
- Zero and nonzero initial accumulators.
- Repeated K steps and multiple warps to detect fragment or warp mixing.
- BF16 matrix products compared with an appropriate numerical reference, using
  tolerances rather than AMD bitwise equality.
- PTX/SASS inspection confirming tensor-core execution, plus register/spill
  measurements for a representative kernel.

Tests requiring unavailable tools or hardware must state that requirement
explicitly. Compiler/source tests alone do not establish hardware correctness.

## Non-goals

- Model kernel integration or AMD-layout compatibility shuffles.
- `ldmatrix`, asynchronous copies, warp-group MMA, or newer tensor-core families.
- FP16, TF32, integer, or additional tile shapes.
- Bitwise equivalence with AMD WMMA or ordered IEEE scalar accumulation.
