# Catena runtime

`catena-runtime` loads schema-v7 CUDA/HIP modules on Linux. It has no Lean or GPU
SDK build dependency; loading requires `nvcc` or `hipcc` and a compatible GPU.

```rust
let runtime = Runtime::new(module.dialect, options)?;
let memory = runtime.upload(&bytes)?;
// Native source, metadata, compiler, GPU API and cache must be trusted.
let loaded: LoadedModule = unsafe { runtime.load(module)? };
let outputs = loaded.call("forward", vec![Value::Mem(memory), Value::U64(n)])?;
// Memory can be downloaded or passed to another call only if returned.
for value in &outputs {
    if let Value::Mem(memory) = value {
        let bytes = memory.download()?;
    }
}
```

Loading prepares typed `libffi` calls once. `load_with` accepts a compiler-supervision
callback that waits and reports failures; cache hits do not invoke it. Generated
entrypoints receive typed inputs and output pointers directly. Native code stays
mapped until process exit because GPU registrations can outlive module handles.

`Runtime::allocate(size)` creates zeroed device memory; `upload` creates
and fills it. Neither needs a loaded program. `Options.gpu_library` overrides
CUDA/HIP library discovery. The runtime assigns identities unique among live allocations, including empty ones.
An allocation keeps its identity when passed between calls or returned.
`Mem` and `Value` are not cloneable. Calls consume `Vec<Value>`. After argument
validation and libffi preparation, Rust relinquishes input ownership to native
code, which must free or return every allocation. Memory outputs become new Rust
owners and may describe fresh native allocations. Rust owns inputs until invocation
and guards returned allocations before checking errors or decoding scalars.
A program's ordinary error status follows its declared output signature and can
return memory for reuse.

Memory retains its device API, so it remains valid after `Runtime` and
`LoadedModule` are dropped. Dropping its owner frees it on the original device.
Empty regions own no device allocation. Failed initialization or upload cleans up
any allocation already created. Cleanup failures are reported to stderr.

Calls perform no automatic uploads or downloads. They check input kinds, provenance,
and output identity conflicts. Trusted native code must return exclusive initialized
allocation bases releasable by this runtime's GPU API; descriptor checks cannot
prove pointer validity. Empty memory has a null pointer and zero length.

Codegen emits frees for unreturned inputs and allocations at every normal return,
including program error/status returns. `Stmt.memAlloc` allocates zeroed memory
directly through CUDA/HIP; `memFree` synchronizes and releases it. Rust guards
returned memory before output decoding. `Runtime` also exposes allocation
independently of modules.

Generated GPU failures and violated native preconditions print a diagnostic and
abort. Process teardown releases allocations. Runtime-side GPU operations return
`Error::Gpu` with operation and numeric status. Other `Error` variants distinguish
module, compiler, argument, memory, and output failures. Execution assumes upstream
verification and trusted native lowering; native code must initialize every output
on a normal return and must not unwind across the ABI.

Modules that allocate export `catena_set_next_identity`. Before a synchronous call,
the runtime seeds new identities above all live allocations; zero signals identity
exhaustion. Entry signatures remain value inputs followed by typed output pointers.

## Compilation cache

The default cache is `$XDG_CACHE_HOME/catena/native` (or
`$HOME/.cache/catena/native`). Set `Options.cache_dir` to choose a directory, or
`None` to disable it. `CATENA_NATIVE_CACHE_DIR` overrides the default;
`CATENA_NATIVE_CACHE=0` disables the default cache.

Keys include source, ABI metadata, compiler path/content/version, flags, platform,
working directory and environment. Unidentifiable compilers bypass caching.
Entries are checksummed and published atomically; failed compilations are not
cached. Every load uses a private shared-library copy. The cache directory must be
trusted, like native source. Clear it after changing external headers or libraries
in place; their contents are not tracked.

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
`--compiler-arg=-arch=sm_80`, `--device 0`, `--gpu-library PATH`,
`--cache-dir PATH`, or `--no-cache` as needed. Output publication refuses
to overwrite existing paths. Runtime commands do not use `--core` or `--memory-mib`.

Generated modules use schema version 7. Inputs are a JSON array in parameter order, using these forms:

```json
[
  {"kind":"bool","value":true},
  {"kind":"u8","value":255},
  {"kind":"bf16","bits":16256},
  {"kind":"u16","value":65535},
  {"kind":"u32","value":4294967295},
  {"kind":"u64","value":18446744073709551615},
  {"kind":"f32","bits":1065353216},
  {"kind":"mem","bytes":[0,0,0,0]}
]
```

Float fields preserve bits. Each `mem` input supplies bytes for a distinct runtime-owned allocation.
The runtime assigns an identity, allocates, uploads, downloads, and disposes it.
Inputs do not accept caller-selected identities.
Hosts construct grids internally; generated launch checks enforce hardware limits.
Grid and shared-handle values are internal types.

The response contains `status`, `entry`, `dialect`, and `execution`.
`execution.values` contains tagged results. Memory results have `identity` and
`byte_length`, never raw pointers. `execution.buffers` contains the final bytes of
returned allocations ordered by identity. Inputs not returned have been freed.
The CLI explicitly downloads returned buffers; library calls do not.

## Tiled-matmul example

[Program.lean](examples/tiled-matmul/Program.lean) multiplies row-major `u8`
matrices modulo 256. Its ABI inputs are `(mem a, mem b, mem c, u64 m, u64 n,
u64 k, u64 tile)`, with byte lengths `m*k`, `k*n`, and `m*n`. Shapes cannot be
uniquely recovered from buffer lengths, so callers provide the dimensions.

The host checks `0 < m,n,k,tile < 2³¹` and the three byte lengths before launching.
This range keeps rounded dimensions and all index products within `u64`.
It creates `ceil(m/tile) * ceil(n/tile)` blocks of `tile²` threads with two shared
tiles per block. The same predicated kernel handles perfect tiling and partial
row, column, or reduction tiles; no divisibility constraint is required.
The device must support the requested threads and shared memory per block.

The program returns `(status, c)`: status 0 on success or 1 for invalid dimensions
or lengths. Both paths return ownership of `c` and free `a` and `b`.

The certificate proves safety, termination, and restored memory resources;
numerical correctness is tested separately. From the repository root:

```sh
mkdir -p build
catena lean export Certificate --project crates/catena-runtime/examples/tiled-matmul \
  --program CatenaLean.RuntimeExamples.TiledMatmul.program \
  --certificate CatenaLean.RuntimeExamples.TiledMatmul.certificate \
  -o build/tiled-matmul.ndjson
catena codegen build/tiled-matmul.ndjson \
  --program CatenaLean.RuntimeExamples.TiledMatmul.program \
  --certificate CatenaLean.RuntimeExamples.TiledMatmul.certificate \
  --target cuda --output-dir build/tiled-matmul
```

Export builds the example; codegen verifies the certificate. Neither needs a GPU.
With a CUDA toolkit and GPU, run the supplied [inputs](examples/tiled-matmul/inputs.json):

```sh
catena runtime run build/tiled-matmul \
  --inputs crates/catena-runtime/examples/tiled-matmul/inputs.json \
  -o build/tiled-matmul.result.json
```

The supplied inputs use `m=n=k=3`, `tile=2`. The returned buffer contains `[30,24,18,84,69,54,138,114,90]`.
To check generated CUDA/HIP arithmetic, shared-memory synchronization, and error
paths with the CPU GPU simulator instead:

```sh
CATENA_TEST_EXPORT="$PWD/build/tiled-matmul.ndjson" \
  cargo test -p catena-lean-core --test codegen \
  tiled_matmul_runtime_example_matches_reference -- --ignored
```

## Naive-matmul examples

[Program.lean](examples/naive-matmul/Program.lean) launches
`Stdlib.NaiveMatmul.kernelBody`. Each thread computes one `u8` output cell modulo
256, reading directly from global memory without shared scratch or barriers.
The ABI is `(a, b, c, m, n, k, tile) → (status, c)`, with the same positive
`< 2³¹` dimension checks and exact matrix byte lengths as tiled matmul.

Perfect and predicated coverage depend on the launched domain relative to the
matrix extents, not a mode parameter. The host rounds the grid up to square
blocks of `tile²` threads; the kernel checks `row < m` and `col < n` before access.

| Inputs | Matrix output extent | Launched extent | Coverage |
| --- | --- | --- | --- |
| [perfect.json](examples/naive-matmul/perfect.json) | 2×4 | 2×4 | Every thread is in bounds. |
| [predicated.json](examples/naive-matmul/predicated.json) | 3×5 | 4×6 | Out-of-bounds threads do no work. |

Both inputs run the same program and certificate with `k=3`, `tile=2`.
There is no divisibility requirement. Invalid dimensions or byte lengths return
status 1 and preserve `c`; both paths return `c` and free `a` and `b`.
The certificate proves safety, termination, and restored permissions, not
numerical correctness. Supporting proofs are in `Proofs/`.

Export and verify without a GPU:

```sh
catena lean export Certificate --project crates/catena-runtime/examples/naive-matmul \
  --program CatenaLean.RuntimeExamples.NaiveMatmul.program \
  --certificate CatenaLean.RuntimeExamples.NaiveMatmul.certificate \
  -o build/naive-matmul.ndjson
catena codegen build/naive-matmul.ndjson \
  --program CatenaLean.RuntimeExamples.NaiveMatmul.program \
  --certificate CatenaLean.RuntimeExamples.NaiveMatmul.certificate \
  --target cuda --output-dir build/naive-matmul
```

With a CUDA GPU, run both input sets against that same module:

```sh
for inputs in predicated perfect; do
  catena runtime run build/naive-matmul \
    --inputs "crates/catena-runtime/examples/naive-matmul/${inputs}.json" \
    -o "build/naive-matmul-${inputs}.result.json"
done
```

Check numerical results, invalid inputs, and ownership using the CPU simulator:

```sh
CATENA_TEST_NAIVE_EXPORT="$PWD/build/naive-matmul.ndjson" \
  cargo test -p catena-lean-core --test codegen \
  naive_matmul_runtime_examples_match_reference -- --ignored
```

## Tests

```sh
cargo test -p catena-runtime
cargo test -p catena-cli --test native
CATENA_TEST_GPU_DIALECT=cuda CATENA_TEST_GPU_COMPILER=nvcc \
  cargo test -p catena-runtime native_gpu_roundtrip -- --ignored
# Or CATENA_TEST_GPU_DIALECT=hip CATENA_TEST_GPU_COMPILER=hipcc
```

The ordinary tests exercise libffi with g++ entrypoints and a separate CPU GPU-API stub;
the opt-in test compiles and launches a real device kernel.
