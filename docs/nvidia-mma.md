# NVIDIA warp MMA

The default stdlib exposes native NVIDIA warp MMA for CUDA `sm_80+`:
`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`. The three fragment types
are distinct device values, each wrapped in `val` at the Hex interface.

| Operation | Inputs | Result |
| --- | --- | --- |
| `mma.m16n8k16.bf16.a.pack` | Four `bf16x2` | `mma.m16n8k16.bf16.a` |
| `mma.m16n8k16.bf16.b.pack` | Two `bf16x2` | `mma.m16n8k16.bf16.b` |
| `mma.m16n8k16.f32.acc.pack` | Four `f32` | `mma.m16n8k16.f32.acc` |
| `mma.m16n8k16.f32.acc.zero` | Unit | `mma.m16n8k16.f32.acc` |
| `mma.m16n8k16.f32.acc.get` | Accumulator, `u32` index | `f32` |
| `mma.m16n8k16.bf16-f32` | A, B, accumulator | Accumulator |

Accumulator access checks `index < 4`, including dynamic indices. Host execution
is rejected. CUDA device compilation below `sm_80` reports an error. Native CUDA
uses explicit PTX, preserving MMA arithmetic with `--fmad=false`. A portable
integer emulator is available on CUDA and HIP through `CATENA_MMA_EMULATE`.
The existing AMD WMMA and its emulator are separate primitives;
`CATENA_WMMA_EMULATE` does not affect this API.

Packing preserves PTX operand register order. `bf16x2.pack` places its first
argument in the low 16 bits. For lane `l`, define `g=l/4` and `t=l%4`:

| Fragment/register | Matrix coordinate of low BF16 element |
| --- | --- |
| A/0 | `(g, 2*t)` |
| A/1 | `(g+8, 2*t)` |
| A/2 | `(g, 2*t+8)` |
| A/3 | `(g+8, 2*t+8)` |
| B/0 | `(2*t, g)` |
| B/1 | `(2*t+8, g)` |

The high BF16 element advances K by one. Accumulator element `i` corresponds to
row `g+8*(i/2)` and column `2*t+i%2`. See NVIDIA's
[fragment layout documentation](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-fragment-mma-16816-float).

Callers must ensure all 32 lanes participate convergently in each MMA. Compiler
structural validation does not prove convergence. Shared-memory staging requires
the caller's usual synchronization barriers. Select the same emulation profile
on each backend for reproducible MMA results; other operations in a model retain
their own numerical behavior.

## BF16 MMA emulation

Set `CATENA_MMA_EMULATE` when **running** a compiled model:

| Value | BF16 MMA implementation |
| --- | --- |
| Unset, `0`, empty, unrecognized values | Existing native CUDA instruction |
| `1` | Emulation matching the current CUDA device; Hopper/Blackwell on HIP |
| `ampere-ada` or `ada` | Emulation with two 8-product groups, F=24, zero exponent −132 |
| `hopper-blackwell` | Emulation with one 16-product group, F=25, zero exponent −133 |

For example, `CATENA_MMA_EMULATE=1` enables the fallback on a CUDA model.
Use `CATENA_MMA_EMULATE=hopper-blackwell` on both HIP and CUDA to select the
same arithmetic explicitly. `1` queries the current CUDA device at each affected
launch: compute capability 8.x selects Ampere/Ada; 9.x and newer select
Hopper/Blackwell. This uses the execution device, not `__CUDA_ARCH__`, so an
sm_80 PTX module JIT-compiled on Blackwell selects Blackwell arithmetic.
On HIP, the native NVIDIA instruction is unavailable; enable emulation or the
native path traps. The same variable also selects FP8 E4M3 MMA emulation below.
NVFP4 MMA remains native CUDA-only and is unaffected.

Like WMMA, host dispatch reads the environment at each launch and selects a
kernel specialization. Native kernels cannot reach the simulator or inherit its
call ABI/spill requirements. Kernels containing both WMMA and BF16 MMA specialize
both choices independently; BF16 and FP8 MMA share the chosen NVIDIA profile,
while fragment-only and NVFP4-only kernels do not gain an emulation switch. Cached/loaded modules can switch modes without rebuilding;
coordinate process environment changes when launching from multiple threads.
Public Hex types, PTX fragment layout, and runtime ABI are unchanged.

The implementation in `catena-lang/src/codegen/default/mma_sim/` is derived from
`sim/rdna35_wmma/mma_bf16.hpp`, including the measured correction that underflowed
zero results are +0. BF16 and FP32 input/output subnormals are retained; negative
nonzero subnormals retain their sign. Each group forms exact products, aligns
unnormalized significands, truncates each aligned term toward zero, sums in signed
64-bit integers, and truncates the group result to FP32. Zero terms participate
in the maximum alignment exponent. NaNs and invalid infinity operations produce
canonical FP32 `0x7fffffff`; overflow produces signed infinity. The path uses no
floating-point arithmetic, tensor instruction, native dot intrinsic, or CPU round
trip. Width-32 shuffles gather A/B vectors for each lane's four output elements;
multiple subgroups and multidimensional thread blocks are supported.

These are empirical architecture profiles, not an ISA-wide numerical guarantee.
Strict native parity has been measured on the RTX 5050 Laptop GPU (sm_120).
Other NVIDIA devices need their own hardware comparison, and HIP execution needs
validation on an AMD machine. No throughput guarantee is made for the fallback.

## FP8 E4M3 MMA emulation

The existing `mma.m16n8k32.e4m3-f32` primitive now has a portable integer fallback
for `mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`. No new Hex operation or
runtime ABI is required. Native CUDA remains the default; set the **existing**
`CATENA_MMA_EMULATE` when running a model:

| Value | FP8 MMA implementation |
| --- | --- |
| Unset, `0`, empty, unrecognized values | Native CUDA FP8 instruction |
| `1` | Emulate the current CUDA device's profile; Hopper/Blackwell on HIP |
| `ada` or `ampere-ada` | Ada: two 16-product groups, F=13, E8M13 output, zero exponent −132 |
| `hopper-blackwell` | One 32-product group, F=25, FP32 output, zero exponent −133 |

The `ampere-ada` value retains compatibility with BF16's existing selector;
FP8's mode 1 models Ada, not native Ampere FP8 hardware. The `ada` alias selects
mode 1 for both data types. Mixed BF16/FP8 kernels use one compile-time profile
choice, with each format applying its own arithmetic. `CATENA_WMMA_EMULATE`
remains independent. The setting is read per launch, so cached or loaded modules
can switch modes without rebuilding. Native specializations cannot reach the
simulator; no runtime branch is added inside the kernel.

As for BF16, `1` uses the current CUDA execution device rather than the PTX build
target. On Blackwell, use `1` or `hopper-blackwell` to reproduce native FP8
arithmetic. Explicit Ada emulation on Blackwell produces Ada arithmetic and is
not expected to equal the Blackwell instruction. On HIP, enable emulation;
selecting the unavailable native NVIDIA instruction traps. The existing sm_89+
minimum for CUDA modules using FP8 MMA is retained. NVFP4 remains CUDA-only.

`mma_sim/fp8_arithmetic.h` ports the validated standalone
`sim/rdna35_wmma/mma_fp8.hpp` model. Inputs use E4M3FN: subnormals are retained,
`0x78..0x7e` are finite 256..448, only `0x7f`/`0xff` are NaNs, and there are no
infinity encodings. Each group aligns exact products using unnormalized input
exponent sums, truncates aligned terms toward zero, sums signed integers, then
truncates to the profile's output precision. Ada emits FP32 with 13 fraction
bits after each group; Hopper/Blackwell uses 23 fraction bits. Zero terms
participate in exponent selection. Output zero is +0; nonzero subnormals keep
their sign. Operand/accumulator NaNs produce `0x7fffffff`; an infinity accumulator
otherwise keeps its sign.

Width-32 shuffles gather each lane's two A rows and two B columns, unpacking
four FP8 bytes per register in PTX order. Its four accumulator elements use the
existing layout. Complete converged subgroups are still required; multidimensional
blocks, multiple subgroups, and partial final blocks are supported. The emulator
uses integer arithmetic without tensor/dot instructions or CPU round trips.

E4M3 storage, F32/BF16 conversion, and four-byte packing now also render on HIP.
CUDA retains its SDK implementation. HIP uses a byte representation and portable
round-to-nearest-even / saturate-finite conversions matching CUDA, including
signed zeros, NaN canonicalization, infinities, finite exponent-15 values, and
subnormals. This is E4M3FN, not AMD FNUZ. Conversion helpers are separate from
MMA arithmetic and do not depend on the emulation environment variable.

### Strict FP8 validation

```sh
cargo test --offline --locked -p catena-lang --lib nvidia_mma::fp8_sim::cpu_stress -- --nocapture
CATENA_MMA_FP8_TEST_ARCH=sm_120a CATENA_MMA_FP8_TEST_DIR=/tmp/catena-fp8-cuda \
cargo test --offline --locked -p catena-lang --lib \
  nvidia_mma::fp8_sim::cuda_stress -- --ignored --nocapture
```

The CPU test checks both profiles against an independent FP64 reference. GPU
tests execute the production gather and actual generated environment dispatch;
CUDA additionally checks an independent inline-PTX native oracle for the matching
device profile. The other profile is compared with CPU references, with no
claim of native equivalence. Comparisons are strict FP32 bits including NaNs
and signed zeros. Tests cover known mapping/precision/grouping cases, all byte
pairs at group boundaries, every input encoding in both roles at all k positions,
special values, exponent boundaries, random tiles, and 3/17 dependent steps.
Within the same module they toggle unset/`1`/`0`/invalid/empty/`01`/`true`/explicit
profiles, using 1D/2D/3D blocks and multiple warps with a partial final block.

`CATENA_MMA_FP8_TEST_TRIALS` (1000), `_SEED` (20261210), `_BATCH` (128),
`_ARCH` (sm_89 for CUDA, gfx1151 for HIP), `_DIR`, `_REPLAY`, and `_BUILD_ONLY`
configure these tests. Replay preserves the model, raw inputs, and iteration
count. Reports include source hash, corpus/output hashes, architecture, and
unique counts for CPU/reference/GPU/native comparisons. Use the same command
with `sm_89` to check older PTX JIT-running on Blackwell. For AMD, select
`nvidia_mma::fp8_sim::hip_stress` with a HIP architecture and compiler.

Toolkit-only checks inspect all three FP8 kernel specializations with
`--fmad=true/false`, confirming that native kernels have no simulator call and
emulated kernels contain no MMA instruction:

```sh
cargo test --offline --locked -p catena-lang --lib \
  nvidia_mma::fp8_sim::cuda_toolkit -- --ignored --nocapture
cargo test --offline --locked -p catena-lang --lib \
  portable_conversion_matches_cuda_sdk -- --ignored --nocapture
```

The conversion test compares the portable codec against CUDA's SDK on the host:
all 256 FP8 bytes, all 65,536 BF16 encodings, every adjacent-value midpoint and
its neighboring FP32 encodings with both signs, and one million random FP32
encodings, including 250,000 four-byte packing comparisons. HIP compilation/execution and native Ada/Hopper/datacenter Blackwell
parity remain unverified here. Native strict FP8 comparisons on the RTX 5050
passed 14,695,552 output positions with 1000 random tiles per family; both software
profiles matched CPU references. Native sm_120a and sm_89 PTX JIT builds passed
the same comparisons with identical corpus/output fingerprints. BF16 hardware
regression checks also passed. No fallback throughput guarantee is made.

## NVIDIA NVFP4 MMA

On CUDA `sm_120a`, the default stdlib exposes block-scaled `m16n8k64` warp
MMA. The A and B operands contain E2M1 data with one UE4M3 scale per 16
elements. The addend and result use the existing four-element F32 accumulator.

- `nvfp4.e2m1x8.from-bits` takes a `u32` with the first element in the low nibble.
- `nvfp4.ue4m3x4.from-bits` takes four scale bytes in increasing K order.
- `mma.m16n8k64.nvfp4.a.pack` takes four E2M1 words and one scale word.
- `mma.m16n8k64.nvfp4.b.pack` takes two E2M1 words and one scale word.
- `mma.m16n8k64.nvfp4-f32` performs the warp MMA.

For lane `l`, let `g = l / 4` and `t = l % 4`. A words begin at
`(g, 8*t)`, `(g+8, 8*t)`, `(g, 8*t+32)`, and `(g+8, 8*t+32)`.
B words begin at `(8*t, g)` and `(8*t+32, g)`. A's scale word comes from
row `g+8*(t%2)` and B's scale word comes from column `g`. Each accumulator
element uses the same row and column layout as the BF16 operation above.
Any outer F32 scale multipliers apply after MMA. All 32 warp lanes must
participate.

`nvfp4.group16.quantize` accepts a positive outer scale followed by 16 BF16
values. It returns two E2M1 words and one UE4M3 scale byte through the
`.low`, `.high`, and `.scale` accessors. Use `nvfp4.pack-scales` to combine
four scale bytes, low byte first.

Modules using these operations compile for `sm_120a` with a CUDA toolkit
that supports the instruction.

## BF16 validation

Local checks (Rust and a C++ compiler, without CUDA or a GPU):

```sh
cargo test --offline --locked -p catena-lang --lib nvidia_mma
cargo test --offline --locked -p catena-lang --test nvidia_mma
```

These cover declarations through a real launch, type mapping, pack order,
accumulator bounds, structural validation, HIP emulation emission, PTX source and
conditional support emission. The CPU fragment check only executes packing and
access, not MMA arithmetic. `build.rs` fingerprints the new helpers automatically
because it hashes every source file under `src` and `stdlib`.

CUDA toolkit checks, without a GPU:

```sh
cargo test --offline --locked -p catena-lang --lib nvidia_mma::tests::cuda_toolkit -- --ignored --nocapture
CATENA_MMA_BUILD_ONLY=1 cargo test --offline --locked -p catena-lang --lib nvidia_mma::tests::cuda_hardware -- --ignored --nocapture
```

The first checks generated CUDA for `sm_80` with `--fmad=true/false`, inspects PTX,
and verifies the `sm_75` diagnostic. The second compiles the numerical harness,
checks SASS for `HMMA` using `cuobjdump`, and prints ptxas register/spill usage.
Build-only success does not establish hardware correctness or performance.

External NVIDIA `sm_80+` GPU execution (also requires `nvcc` and `cuobjdump`):

```sh
cargo test --offline --locked -p catena-lang --lib nvidia_mma::tests::cuda_hardware -- --ignored --nocapture
```

Unset `CATENA_MMA_BUILD_ONLY` for execution. The harness uses production helpers
with all 2,048 directed one-hot row/K/column combinations, dense BF16 matrices,
zero/nonzero initial accumulators, one/three K steps, four warps per block and a
partial final block. Results use a double reference and absolute/relative
tolerances. These compiler and harness checks do not measure model performance;
representative model kernels still require their own profiling.

## Strict emulation validation

CPU validation of both arithmetic profiles (C++17 compiler, no GPU SDK needed):

```sh
cargo test --offline --locked -p catena-lang --lib nvidia_mma::mma_sim::cpu_stress -- --nocapture
```

CUDA validation through the generated primitive and actual host environment
dispatch, including an independent inline-PTX hardware oracle:

```sh
CATENA_MMA_TEST_ARCH=sm_120a CATENA_MMA_TEST_DIR=/tmp/catena-mma-cuda \
cargo test --offline --locked -p catena-lang --lib \
  nvidia_mma::mma_sim::cuda_stress -- --ignored --nocapture
```

Use the actual GPU architecture. The same test with `CATENA_MMA_TEST_ARCH=sm_80`
checks execution-device profile selection through PTX JIT on newer GPUs.
For HIP, use `nvidia_mma::mma_sim::hip_stress` with e.g.
`CATENA_MMA_TEST_ARCH=gfx1151`; it compares both profiles with CPU results and
reports no native NVIDIA hardware verification.

Tests run the production fragment gather and generated launch dispatch, comparing
raw FP32 bits (including NaN payload/sign and zero signs) against CPU integer
arithmetic and an independent FP64 alignment reference. CUDA additionally checks
native hardware against the matching arithmetic profile; the other profile is
checked against CPU references, without claiming native equivalence. Coverage:

- Fixed underflow zero-sign, negative subnormal, NaN, overflow, alignment-bit,
  grouping, and independently known lane-mapping goldens.
- All 485,537 representative special-value combinations, all BF16 encodings in
  both multiplicand roles with eight partner values, and alignment boundaries.
- Seeded bounded, raw-bit, cancellation, and exponent-boundary random tiles.
- Three/seventeen dependent updates, multiple warps, and a partial final block.
- In one loaded module, repeated unset/`1`/`0`/invalid/empty/`01`/`true`/explicit
  profile changes, checked with 1D, 2D, and 3D block shapes.

`CXX`, `NVCC`, and `HIPCC` choose compiler executables. `CATENA_MMA_TEST_TRIALS`
(default 1000 tiles/family), `CATENA_MMA_TEST_SEED` (20261210),
`CATENA_MMA_TEST_BATCH` (128), and `CATENA_MMA_TEST_DIR` configure the corpus and
artifacts. `CATENA_MMA_TEST_BUILD_ONLY=1` compiles without GPU execution;
`CATENA_MMA_TEST_REPLAY=/absolute/path/to/tile.txt` replays the saved model/tile
and recurrence count. Failures save all raw A/B/C bits. Reports record the full
production-source fingerprint, seeds, device, unique comparison counts, and
native hardware coverage. Mode/geometry reruns are not counted as new positions.

The RTX 5050 sm_120a run passed 25,202,304 strict native output comparisons with
1000 random tiles per family. Both profiles passed GPU/CPU reference comparisons;
only Hopper/Blackwell was checked against native hardware on this device. The
sm_80 build JIT-running on the same GPU passed the same checks, including `1`
selecting Blackwell arithmetic; corpus/output fingerprints match between builds.
HIP compilation/execution remains unverified on this host because hipcc is absent.
The PTX compiler test also checks that native kernels have no simulator call and
emulated kernels contain no MMA instruction with `--fmad=true` and `false`.
