# Command-line interface

The CLI follows the [system workflow](system.md): Alice supplies a program and
certificate, Bob checks them before lowering and execution, and Sue judges a
reference transition if the result is disputed. Commands expose these stages
through artifacts that the parties can exchange. The core owns their semantics;
the CLI coordinates the workflow.

Commands under `catena lean` require an installed Lean toolchain to prepare
artifacts. Consumer commands use the bundled core, so Bob can check Alice's
submission without building her Lean project.

## SmolLM2 workflow

Alice prepares the [SmolLM2 program and certificate](../models/SmolLM2/README.md).
From the repository root, she exports them into one artifact under `build/`:

```sh
mkdir -p build
catena lean export SmolLM2.Certificate \
  --program CatenaLean.Models.SmolLM2.program \
  --certificate CatenaLean.Models.SmolLM2.certificate \
  -o build/smollm2.ndjson
```

Alice sends the artifact to Bob, together with the intended computation inputs.
Bob checks the named program and certificate:

```sh
catena verify build/smollm2.ndjson \
  --program CatenaLean.Models.SmolLM2.program \
  --certificate CatenaLean.Models.SmolLM2.certificate
```

Bob then generates GPU source. Code generation checks the certificate again in
that invocation, ensuring it uses the verified program rather than trusting a
previous command's receipt:

```sh
catena codegen build/smollm2.ndjson \
  --program CatenaLean.Models.SmolLM2.program \
  --certificate CatenaLean.Models.SmolLM2.certificate \
  --target cuda -o build/smollm2.cu
```

A rejected certificate stops this path before code generation. An explicit
`--allow-unverified` path supports development outside the certified workflow.
SmolLM2's certificate establishes safety and termination under its precondition;
it does not establish numerical correctness or correctness of generated GPU code.

## Completing the system workflow

The intended next stage is for Bob to check the actual inputs against the
precondition, compile and run the generated code, and return a result. If Alice
challenges it, the parties narrow their disagreement through reference execution
until Sue can judge one transition.

The initial CLI covers export, verification, and code generation. GPU execution,
input admission, and dispute commands need separate designs before extending
this interface. Command options are documented by `catena --help` and each
subcommand's help.
