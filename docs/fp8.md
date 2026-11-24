# CUDA E4M3 storage and conversions

`fp8.e4m3` represents one encoded CUDA E4M3 value. Generated CUDA uses
`__nv_fp8_e4m3`, with one-byte size and alignment. This format has signed zero,
subnormals, a maximum finite magnitude of 448, and NaN encodings `0x7f` and
`0xff`; it has no infinity encoding.

The following operations work in generated CUDA host and device code:

| Operation | Input | Output |
| --- | --- | --- |
| `f32.to-fp8.e4m3` | `f32 val` | `fp8.e4m3 val` |
| `fp8.e4m3.to-f32` | `fp8.e4m3 val` | `f32 val` |
| `bf16.to-fp8.e4m3` | `bf16 val` | `fp8.e4m3 val` |
| `fp8.e4m3.to-bf16` | `fp8.e4m3 val` | `bf16 val` |

Narrowing follows CUDA's round-to-nearest-even, finite-saturating conversion:
out-of-range values, including infinities, become signed maximum finite values;
NaNs remain NaNs. Widening is exact for finite E4M3 values. Memory copies preserve
encoded bytes, including NaN encodings, without numerical conversion.

E4M3 has no `Numeric`, `Signed`, or `Floating` instance. Convert to BF16 or F32
before arithmetic, and explicitly convert back when an FP8 output is wanted.
The kernel data flow is:

```text
E4M3 load → fp8.e4m3.to-bf16 → BF16 arithmetic
          → bf16.to-fp8.e4m3 → E4M3 store
```

The arithmetic uses existing generic BF16 operations. A complete global-memory
kernel example, including its geometry and ownership evidence,
is in [the FP8 test fixture](../catena-lang/tests/runtime/fixtures/fp8.hex).

## Buffers and shared memory

Use `Runtime::mem_u8` or `MemOwn::from_u8_slice` to upload encoded bytes, and
`MemOwn::try_to_u8_vec` / `to_u8_vec` to read them back. These byte APIs work with
either runtime dialect. The public memory ABI is unchanged; exported functions
exchange FP8 buffers through `MemOwn` and `MemRef`, rather than scalar FP8 values.

E4M3 supports the existing memory interface through these declarations:

- `stdlib.gpu.memory.memoryelement.fp8.e4m3`
- `stdlib.gpu.memory.mem_cast_own_fp8.e4m3` and `mem_cast_ref_fp8.e4m3`
- `stdlib.gpu.memory.global_own_fp8.e4m3` and `global_ref_fp8.e4m3`
- `stdlib.gpu.memory.global_fp8.e4m3_to_mem`

Global views use byte counts as element counts. Generic global/shared reads,
writes, allocation, and freeing follow existing ownership and bounds rules.
`fp8.e4m3.size` takes unit and returns named `size_of` evidence for a U32 value
of one, allowing shared-slot layouts without a numeric-trait instance.

The compiler includes FP8 support only when needed and rejects reachable E4M3
usage on HIP. The existing CUDA `sm_80` target supports this storage/conversion
path. Native FP8 MMA, packed FP8 types, scale handling, and model quantization
policy are separate work.

## Verification

```sh
cargo test -p catena-lang --test fp8
cargo test -p catena-lang --test fp8 cuda_host -- --ignored
cargo test -p catena-lang --test fp8 cuda_toolkit -- --ignored
cargo test -p catena-lang --lib fp8_support::tests::cuda_toolkit -- --ignored
```

The last three commands require nvcc but do not require a GPU. The host checks
cover every E4M3 and BF16 encoding and F32 rounding boundaries using an independent
reference. To execute byte-buffer and kernel tests on NVIDIA hardware:

```sh
cargo test -p catena-lang --test fp8 cuda_byte_buffers -- --ignored
```
