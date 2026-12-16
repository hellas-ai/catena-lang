# Catena runtime

- [API](src/lib.rs): native module compilation, execution, inputs, and results.
- [Usage](usage.md): runtime workflow, input format, and testing.
- [Adapter](src/adapter.rs): native ABI validation and host adapter generation.
- [Memory-copy program](examples/memory-copy/Program.lean): ABI arguments and parallel byte copy.
- [Memory-copy certificate](examples/memory-copy/Certificate.lean): checked certificate, with helpers in [Proofs](examples/memory-copy/Proofs).
- [ABI shim](examples/memory-copy/ABIShim.lean): entry signature and byte address interpretation.
- [Check example](examples/memory-copy/check.sh): build dependencies and check the Lean program and certificate.
