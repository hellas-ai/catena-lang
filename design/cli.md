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

Bob can check native execution with a small input that exercises the program's
configuration check. Arguments are the arena bytes followed by the prompt length;
the runtime assigns memory identities automatically:

```sh
cat > build/smollm2.inputs.json <<'JSON'
[
  {"kind":"mem","bytes":[]},
  {"kind":"u64","value":0}
]
JSON

catena runtime run build/smollm2 \
  --inputs build/smollm2.inputs.json \
  -o build/smollm2.result.json
```

This requires `nvcc` and a compatible CUDA GPU. The result has
`status: "native_executed"` and `execution.values: [{"kind":"u64","value":1}]`:
the call completed, but the program rejected `n = 0` before launching kernels.

## Completing the system workflow

Bob returns the result to Alice. If Alice
challenges it, the parties narrow their disagreement through reference execution
until Sue can judge one transition.

The CLI covers export, verification, code generation, and native execution.
Full input admission and dispute commands need separate designs before extending
this interface. Command options are documented by `catena --help` and each
subcommand's help.
