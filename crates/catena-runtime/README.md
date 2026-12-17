# Catena runtime

- [API](src/lib.rs): `Runtime`, `LoadedModule`, and device memory handles.
- [Usage](usage.md): runtime workflow, input format, and testing.
- [ABI](src/abi.rs): typed storage and prepared libffi calls.
- [GPU API](src/gpu.rs): independent device allocation and transfers.
- [Errors](src/error.rs): structured loading and execution failures.
- [Compilation cache](src/cache.rs): cached native libraries.
- [Memory-copy program](examples/memory-copy/Program.lean): ABI arguments and parallel byte copy.
- [Memory-copy certificate](examples/memory-copy/Certificate.lean): checked certificate, with helpers in [Proofs](examples/memory-copy/Proofs).
- [Check example](examples/memory-copy/check.sh): build dependencies and check the Lean program and certificate.
- [Memory lifecycle program](examples/memory-lifecycle/Program.lean): explicit allocation/free and returned memory.
- [Memory lifecycle certificate](examples/memory-lifecycle/Certificate.lean): lifetime and full-byte ownership proof. Build with `lake build` in that example directory.
- [Tiled-matmul program](examples/tiled-matmul/Program.lean): byte matrices with ABI-supplied dimensions and tile size.
- [Tiled-matmul certificate](examples/tiled-matmul/Certificate.lean): safety and termination, with helpers in [Proofs](examples/tiled-matmul/Proofs). See the [example workflow](usage.md#tiled-matmul-example).
- [Naive-matmul kernel](../catena-lean-core/lean/CatenaLean/Stdlib/NaiveMatmul/Program.lean): direct global-memory matmul with bounds checks.
- [Naive-matmul program](examples/naive-matmul/Program.lean): one program for perfect and partial launch coverage.
- [Naive-matmul certificate](examples/naive-matmul/Certificate.lean): safety and termination, with [proofs](examples/naive-matmul/Proofs) and an [example workflow](usage.md#naive-matmul-examples).
