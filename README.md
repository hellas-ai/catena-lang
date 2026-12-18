# Catena: portable deterministic array programming

Catena is a **deterministic array programming language**:

- **Deterministic**: Programs produce bitwise identical results on all platforms
- **Secure**: It is safe to execute programs from third parties

<h3> ⚠️ NOTE: Catena is alpha quality software⚠️</h3>

If you find that these promises don't hold,
[open an issue!](https://github.com/hellas-ai/catena-lang/issues)

Catena is a key technical component enabling the
[Hellas Network](https://hellas.ai/), a
decentralised platform for trustless AI compute:

- **Determinism** enables **verifiability**: users can check code was faithfully executed
- **Secure** means that **arbitrary user programs** can be run by compute providers

# Usage

    cargo install catena-lang

Catena is intended to be called as a **library**.
here's how to run a program that returns a `u64` value:

```rust
use catena_lang::{
    codegen::CodegenKind,
    compile::compile,
    report::CompileReport,
    runtime::{GpuDialect, Runtime, Value},
    stdlib,
};
use metacat::theory::RawTheorySet;

fn main() -> anyhow::Result<()> {
    // programs in hexpr notation: https://github.com/hellas-ai/hexpr
    let source = r#"
        (def program identity : (u64 val) -> (u64 val) = [value])
    "#;

    let mut report = CompileReport::new(RawTheorySet::from_texts(
        stdlib::sources().chain([source]),
    )?);
    let module = compile(&mut report, CodegenKind::Default, GpuDialect::Hip)?;
    let mut runtime = Runtime::new(GpuDialect::Hip)?;
    let artifact = runtime.load(module)?;
    let [result] = artifact.exec("identity", [4_u64.into()])?;
    let Value::U64(result) = result else {
        anyhow::bail!("identity returned non-u64 value: {result:?}");
    };

    println!("Result: {result}");
    assert_eq!(result, 4);
    Ok(())
}
```

The default code generator and its standard library are used by default.
See [CLI usage](docs/cli.md) and [BF16 support and precision rules](BF16.md).

GPU runtime tests require an installed GPU toolkit and a compatible GPU:

```sh
cargo test --all-features --test runtime
CATENA_GPU_DIALECT=cuda cargo test --all-features --test runtime
```

The tests default to HIP; `CATENA_GPU_DIALECT` selects `hip` or `cuda`.
The HIP runtime loader checks the system library path, then `ROCM_PATH` and
`HIP_PATH` (both `lib` and `lib64`), then `/opt/rocm/lib` and `/opt/rocm/lib64`.
For a nonstandard ROCm installation, set `ROCM_PATH` to its toolkit root.

The runtime caches compiled GPU shared libraries to speed up repeated development
runs. Entries live in `$CATENA_GPU_CACHE_DIR/native`, or
`${XDG_CACHE_HOME:-$HOME/.cache}/catena/gpu/native` by default. Set
`CATENA_NATIVE_CACHE=0` to disable this cache, or `CATENA_GPU_CACHE=0` to disable
both native and Hex module caching. `CATENA_HEX_CACHE=0` disables only Hex caching.
Set `CATENA_COMPILE_TIMINGS=1` to report cache hits, misses, and I/O failures.

HIP modules are compiled for the current device's architecture
(`--offload-arch`, from the HIP runtime), so `hipcc` never needs to detect a GPU.
CUDA uses the current device's compute capability (for example, `sm_89`).
Native cache keys cover generated source, GPU dialect, target architecture, and
a build-version tag. After changing your compiler/toolkit or compilation
environment, delete the `native` directory above to rebuild. This development
cache does not track toolchain files or headers automatically.

### Precompiled native modules

Call `RuntimeModule::precompile(arch, directory)` on the result of `compile`
to build `<directory>/<native_key>.so` with hipcc or nvcc without opening a GPU.
Use the same Catena revision and target architecture on the worker. Install
the directory read-only and set `CATENA_NATIVE_STORE` to its path. Multiple
directories are searched in order (colon-separated on Unix). Treat these
paths as trusted executable code.

The runtime loads a store hit directly. On a miss it normally uses the
development cache and compiler. Set `CATENA_NATIVE_COMPILE=0` to refuse a miss
with `ArtifactError::NotPrecompiled` even when a writable cache entry exists.
`Runtime` and `SafeRuntime` also accept an explicit policy via `load_with_native`.
