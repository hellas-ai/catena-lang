# catena-lean-core

Embeds CatenaLean in Rust for verification, program loading, execution, and CUDA/HIP
code generation. Use `LeanCore::bundled()`.

## Build and runtime

```text
lean/CatenaLean/ -- Lean/Lake --> generated C --> static archive
       |                                              |
       +-- leanexport --> trusted environment        |
                              |                       |
native/shim.c --> C shim ------+-----------------------+
                              +-- Lean kernel/runtime libraries
                              +-- build identity manifest
                              |
                         Rust application
```

Cargo's `build.rs` builds and links the bundle in `OUT_DIR`. Edit the Lean sources
and rebuild the consuming application to pick up changes. The trusted environment
fixes the meanings of Catena's types, proof rules, standard library, and ABI.

[lean/trusted-environment.json](lean/trusted-environment.json) owns export selection:

- `verification_contract_declarations`: Catena definitions that fix the meaning of
  programs and certificates: types, proof rules, standard library, and ABI.
- `always_exported_declarations`: Lean declarations explicitly added to both the
  trusted-environment export and every producer export, independently of the
  dependencies reached from the selected program and certificate.

These are starting declarations; `leanexport` includes their transitive dependencies.
The configuration does not select or configure the Lean kernel implementation.

```sh
cargo build -p catena-lean-core
# Optional: set CATENA_LEAN_TOOLCHAIN to the toolchain directory.
```

| Operation                       | Lean toolchain needed?                                                                |
| ------------------------------- | ------------------------------------------------------------------------------------- |
| Build this crate                | Yes: pinned `lean/lean-toolchain`, `leanexport`, static libraries; also `cc` and `ar` |
| Run the bundled core            | No: kernel, runtime, and trusted environment are embedded                             |
| CLI `catena lean build program` | Yes: builds and exports a producer project                                            |

Native Linux builds are supported. Registry publication is not configured yet.

## C FFI

```text
Rust API <--> C shim <--> compiled Lean
          bytes + opaque handles
```

[native/core.h](native/core.h) exposes initialization, requests, handle release,
and buffer release. The [C shim](native/shim.c) handles conversion and memory
ownership; [Api/FFI.lean](lean/CatenaLean/Api/FFI.lean) dispatches operations.
Export parsing, proof checking, and admission live in Lean. Rust enforces transport
limits and uses one Lean runtime thread. The private Rust modules implement
`catena-core` interfaces; there is no separate low-level public core API.

## Verification

Input: an untrusted NDJSON export containing the program, certificate, and their
dependencies, plus the two declaration names.

```text
Rust verify(export, program, certificate)
                   |
                   v
Lean: check proofs -> check admissibility -> program + receipt
                           ^
                           |
                 cached bundled trusted environment
```

| Stage                 | What is checked                                                                                                              | Code                                                         |
| --------------------- | ---------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| Proofs                | Kernel replay checks declaration bodies against their types, including program proof fields and the certificate's derivation | [checkProofs](lean/CatenaLean/Verify.lean)                   |
| Trusted meanings      | Shared declarations match the bundled trusted environment                                                                    | [checkTrustedEnvironment](lean/CatenaLean/Verify.lean)       |
| Program admission     | Closed `Stdlib.Program`, supported DSL constructs and calls                                                                  | [checkProgramAdmissibility](lean/CatenaLean/Verify.lean)     |
| Certificate admission | Closed `ProgramCertificate` for the selected program, trusted function environment, and ABI precondition                     | [checkCertificateAdmissibility](lean/CatenaLean/Verify.lean) |

[LeanCore::verify](src/backend.rs) runs both stages inside Lean and returns the admitted
program with its receipt. The trusted environment is embedded in the native bundle and
checked once on first use; callers cannot replace it. Receipts bind the export,
declarations, trusted environment, and core identity.

`load_program(export, program_name)` checks proofs, trusted definitions, and
program admission without a certificate claim. Verification already returns a
usable program; no second loading step is needed.

## Threat model

The producer controls every byte of the export.

| Threat                                                    | Verification behavior                                                               |
| --------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Invalid program or certificate proof                      | Rejected by the Lean kernel                                                         |
| `sorry` or fabricated axioms                              | Rejected; only `propext`, `Quot.sound`, and `Classical.choice` are permitted axioms |
| Unsafe or partial declarations                            | Rejected                                                                            |
| Altered trusted definitions                               | Rejected by trusted environment comparison                                          |
| Valid certificate for a different program or precondition | Rejected by admission checks                                                        |
| Producer tactics, initializers, or native code            | Not executed; exported expressions are checked as data                              |

| Boundary                        | Assumption or limit                                                                                           |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| Checker and implementation bugs | Kernel, Catena definitions, parser, admission code, Rust/C boundary, and build toolchain are trusted          |
| Resource exhaustion             | Verification is not a sandbox; callers supply process/resource limits                                         |
| Claimed property                | The producer chooses the postcondition; even `True` can be accepted                                           |
| Execution correctness           | Generated GPU code, executable canonical machine, and hardware behavior are outside the certificate guarantee |
| Decode and receipts             | Decode does not certify a pair; JSON receipts are not authentication tokens                                   |
| Producer project builds         | CLI Lean/Lake builds execute producer build code, outside the verification boundary                           |

Nanoda is an independent Lean proof checker. This crate uses the embedded Lean
kernel and does not depend on or invoke Nanoda.
