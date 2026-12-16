# Crates

- [Core API](catena-core/src/lib.rs): Rust interfaces and data model.
- [Lean backend](catena-lean-core/src/lib.rs): implementation of Core API in Lean. [Documentation](catena-lean-core/README.md).
- [Runtime](catena-runtime/src/lib.rs): native CUDA/HIP compilation and execution. [Documentation](catena-runtime/README.md).
- [CLI](catena-cli/src/main.rs): command-line entry point. [Design](../design/cli.md).
