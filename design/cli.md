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

Bob then generates a GPU module containing source and the metadata needed to run it. Code generation checks the certificate again in
that invocation, ensuring it uses the verified program rather than trusting a
previous command's receipt:

```sh
catena codegen build/smollm2.ndjson \
  --program CatenaLean.Models.SmolLM2.program \
  --certificate CatenaLean.Models.SmolLM2.certificate \
  --target cuda --output-dir build/smollm2
```

The generated folder contains `meta.json` and `source.cu`, so Bob can read the
GPU source directly while keeping the metadata needed to execute it.

A rejected certificate stops this path before code generation. An explicit
`--allow-unverified` path supports development outside the certified workflow.
SmolLM2's certificate establishes safety and termination under its precondition;
it does not establish numerical correctness or correctness of generated GPU code.

Bob supplies the computation's [native inputs](../crates/catena-runtime/usage.md)
and compiles and runs the module on a compatible GPU:

```sh
catena runtime run build/smollm2 \
  --inputs build/smollm2.inputs.json \
  -o build/smollm2.result.json
```

The input file supplies the model's parameters and buffer contents; exporting the
program does not create it. Runtime validates native argument shapes and memory
bindings, but does not reverify a certificate or establish its full precondition.
Bob must ensure the actual inputs satisfy that precondition before execution.

## Completing the system workflow

Bob returns the result to Alice. If Alice
challenges it, the parties narrow their disagreement through reference execution
until Sue can judge one transition.

The CLI covers export, verification, code generation, and native execution.
Full input admission and dispute commands need separate designs before extending
this interface. Command options are documented by `catena --help` and each
subcommand's help.
