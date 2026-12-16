# Catena runtime

`catena-runtime` compiles and executes schema-v1 CUDA/HIP runtime modules. It has
no dependency on Lean, codegen, the canonical machine, or the CLI. It needs no
GPU SDK to build; execution requires `nvcc` or `hipcc` and a compatible GPU.

`Runtime::new(module, options)` accepts the `catena_core::GeneratedModule`
returned by `CoreBackend::codegen`. The shared schema lives in `catena_core::codegen`. `run_with(entry, inputs, runner)` validates argument kinds and ownership,
builds a typed C++ host adapter, and invokes compilation and execution through the
runner callback. The callback receives a `std::process::Command` and `Stage`; it
must wait, report failures, and clean up children on cancellation. The CLI waits for each process, reports failures, and sends diagnostics to stderr.
It does not currently impose timeouts or provide process-group cancellation. Each call compiles a
private executable; compilation caching and persistent GPU allocations are not
implemented.

The adapter passes arguments in ABI order, allocates/uploads memory regions,
synchronizes execution, reads back every input region, serializes
results, and frees result storage and allocations. Temporary files are owned by
the call. Native failures occur in the child process. This is not a security
sandbox: module source and compiler flags are executable inputs and must be trusted.
Execution does not verify a certificate or prove native lowering correct.

## CLI

```sh
catena codegen program.ndjson --program Example.program --allow-unverified --target cuda --output-dir build/example
# Or --target hip
catena runtime run build/example --inputs inputs.json --output result.json
```

Folder output contains `meta.json` and `source.cu` (or `source.hip`). The metadata
references the source with `source_file`; move the folder as one artifact.
Existing destinations are not replaced. The CLI reconstructs the runtime module
when loading the folder; the library API remains unchanged.

Single-file JSON from `codegen --json` is also accepted, as is the legacy codegen
response envelope. Plain source output without metadata cannot be run directly.
`--entry NAME` selects the source name; omit it for a single
entry. Inputs default to `[]`. Use `--compiler /path/to/nvcc`, repeatable
`--compiler-arg=-arch=sm_80`, `--device 0` as needed. Output publication refuses
to overwrite existing paths. Runtime commands do not use `--core` or `--memory-mib`.

Generated modules use schema version 2. Inputs are a JSON array in parameter order, using these forms:

```json
[
  {"kind":"bool","value":true},
  {"kind":"u16","value":65535},
  {"kind":"u32","value":4294967295},
  {"kind":"u64","value":18446744073709551615},
  {"kind":"f32","bits":1065353216},
  {"kind":"mem","identity":1,"bytes":[0,0,0,0]}
]
```

Float fields preserve bits. Each `mem` input supplies bytes for a distinct runtime-owned allocation.
The runtime allocates, uploads, downloads, and disposes it; identity-only inputs
are not supported. Use the module's `memory_identities` tokens for
named literal allocations, and distinct unreserved tokens for other buffers.
Hosts construct grids internally; generated launch checks enforce hardware limits.
Byte, BF16, grid, and shared-handle values are not public ABI types.

The response contains `status`, `entry`, `dialect`, and `execution`.
`execution.returned` distinguishes explicit returns from fallthrough;
`execution.values` contains tagged results. Memory results have `identity` and
`byte_length`, never raw pointers. `execution.buffers` contains the final bytes of
all caller allocations ordered by identity, including buffers not returned by the
program. Literal memory descriptors in results do not imply an allocated buffer.

## Tests

```sh
cargo test -p catena-runtime
cargo test -p catena-cli --test native
CATENA_TEST_GPU_DIALECT=cuda CATENA_TEST_GPU_COMPILER=nvcc \
  cargo test -p catena-runtime native_gpu_roundtrip -- --ignored
# Or CATENA_TEST_GPU_DIALECT=hip CATENA_TEST_GPU_COMPILER=hipcc
```

The ordinary tests compile the actual adapter with g++ and CPU GPU-API stubs;
the opt-in test compiles and launches a real device kernel.
