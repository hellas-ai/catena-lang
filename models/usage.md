# Running models

These tools are for debugging and testing, not production. See the
[implementation overview](../scripts/implementation.md) for script responsibilities
and RunPod contents.

Use [scripts/models.sh](../scripts/models.sh) for model operations. It is Bash
orchestration: deployment builds/verifies locally and publishes artifacts;
execution uses a named deployment already on the selected host.
The Python [runner](../apps/model-runner/README.md) only prepares weights and
executes existing CUDA/HIP modules. It has no Lean or RunPod management code.

## Setup

Locally install Bash, jq, flock, coreutils, and uv. Deployment additionally needs
Rust and the repository's pinned Lean toolchain. `CATENA_BIN` may select an existing
Catena binary instead of building it. Local execution uses that override or
`target/debug/catena` and requires CUDA/nvcc (or HIP/hipcc).

For RunPod, configure and start the selected pod as described in
[RunPod setup](../runpod/usage.md). Publish an updated image first: it contains
Catena, CUDA tooling, Python, the runner and adapters, locked execution dependencies,
and jq for host-side Bash orchestration. The image contains no checkpoint weights.
The runner's uv project and lockfile manage Python dependencies; no manual pip or
virtualenv setup is needed. Remote execution requires no local Python execution
libraries. Deployment uses the small base package to compare runner identities.

## Deploy once, execute repeatedly

```sh
./scripts/models.sh deploy Qwen3 --name qwen3 --backend runpod
./scripts/models.sh generate qwen3 --backend runpod \
  --prompt 'Explain gravity briefly.' --max-new-tokens 16
./scripts/models.sh forward qwen3 --backend runpod --prompt 'Hello'
./scripts/models.sh list --backend runpod
./scripts/models.sh info qwen3 --backend runpod
```

`deploy` exports the program and certificate, verifies the certificate during CUDA
code generation, then uploads the module, manifest, and build metadata. Any build
or verification failure stops publication. Local build artifacts are cached by
source, manifest, compiler binary, target, and build script content, and module
checksums are checked on reuse. `build MODEL --target cuda` performs only the
local build and prints its artifact directory.

`generate` and `forward` resolve the named deployment on the selected host. They
never build or upload model files. Bash calls the installed runner through
`runpod.sh exec` internally, then retrieves results and logs automatically.
The runner downloads/caches weights on that host, tokenizes the prompt, compiles
and loads the existing native module, executes, and decodes the output.
Native compilation is cached separately from local code generation.

A deployment name defaults to the model name when `--name` is omitted. Existing
names require `deploy ... --replace` to replace them. Replacing a deployment resets
its prepared-weight selection. Deployment publication and executions are serialized
per name on the host. Runner identity is checked before deployment and execution;
a changed runner requires an updated image and redeployment.

`--backend` is explicit (`local` or `runpod`) and defaults to `local`. There is no
automatic fallback between hosts: a deployment belongs to the host where it was
created. Local usage is otherwise identical:

```sh
./scripts/models.sh deploy Qwen3 --name qwen3 --backend local
./scripts/models.sh generate qwen3 --backend local --prompt 'Hello'
```

Use `--target hip` during local deployment for HIP. Execution uses the deployed
module's target. Model commands do not create or stop pods; stopping the pod retains
its volume and caches, while deleting the pod removes them.

To remove a deployment:

```sh
./scripts/models.sh undeploy qwen3 --backend runpod
```

This removes only its descriptor, retaining cached modules, weights, and run
results. It waits for any active operation on that deployment to finish. Use
`--backend local` for a local deployment. Removing an absent deployment reports
an error.

## Deployment paths and weights

RunPod paths are relative to this checkout's remote workspace:

- `models/deployments/<name>.json`: deployment descriptor.
- `models/artifacts/<build-key>/`: `module/`, `model.json`, and `build.json`.
- `models/cache/`: Hub downloads, prepared bundles, and native compilation cache.
- `models/runs/<run-id>/`: execution artifacts.

Local deployments use `build/models/host/` instead of remote `models/`.
`info NAME --backend ...` prints the descriptor, including module and manifest
paths, build metadata location, runner identity, configured weight source, and
(after the first successful preparation/run) the prepared bundle path, resolved
checkpoint revision, and weight key. This descriptor lives on the execution host;
it is not inferred from a local copy.

Weights are prepared automatically on first execution, or explicitly:

```sh
./scripts/models.sh weights prepare qwen3 --backend runpod
./scripts/models.sh weights prepare qwen3 --backend runpod --revision CHECKPOINT_COMMIT
```

A successful operation pins its prepared bundle in the deployment. Later runs use
that bundle even if the original Hub branch moves. An explicit source on
`weights prepare` replaces the selection. To select a revision at deployment:

```sh
./scripts/models.sh deploy Qwen3 --name qwen3 --backend runpod --revision CHECKPOINT_COMMIT
```

`--checkpoint` and `--prepared` refer to paths on the execution host. For example,
to use an existing remote checkpoint without uploading it:

```sh
./scripts/models.sh weights prepare qwen3 --backend runpod --checkpoint /workspace/checkpoint
```

To transfer a custom bundle from the local machine:

```sh
./scripts/models.sh weights prepare qwen3 --backend local --checkpoint /local/checkpoint
./scripts/models.sh info qwen3 --backend local
# Use the prepared path from the local descriptor:
./scripts/models.sh weights upload qwen3 --backend runpod --prepared /local/prepared/bundle
```

The local and remote deployments must already exist and have compatible manifests
and runner versions. Upload checks file hashes, transfers explicit files, publishes
the bundle manifest last, and validates/prepares it remotely before changing the
remote deployment. Interrupted uploads do not change the active weight selection.
Normal Hub-backed runs never download weights locally or upload them to the pod.

## Generation and results

```sh
./scripts/models.sh generate qwen3 --backend runpod --prompt 'Write a short story.' \
  --max-new-tokens 64 --temperature 0.7 --top-p 0.9 --seed 42
./scripts/models.sh generate qwen3 --backend runpod --prompt 'Solve this puzzle.' \
  --model-options '{"thinking":true}'
```

Temperature zero is greedy; positive temperature enables sampling. `--raw` bypasses
chat formatting; `--device` selects the GPU. Qwen thinking mode is disabled by
default. Generation stops on EOS or the token limit. It currently recomputes the
full prefix each step, retaining GPU weights; no KV cache or live text streaming.
`forward` saves the last prompt position's F32 logits and selects one next token.
Tokenization, sampling, and decoding are outside the forward certificate.
Full-checkpoint GPU numerical validation remains pending.

Results are collected under `build/models/<deployment>/<run-id>/`: `runtime.log`,
`execution/` (including `runner.log`, `result.json`, and any logits/error files),
and an outer `result.json` with backend and run/retrieval timing. Runner results
include checkpoint identity, prepared path, file hashes, and weight-preparation,
compilation/loading, transfer, and per-step timings. Original export and verified
code-generation timings live in the deployment's `build.json`. Failures return
nonzero, retain logs, and attempt to retrieve remote error artifacts.

## Runner and small checks

The installed runner also accepts explicit files, without deployment orchestration:

```sh
catena-model-runner generate --module /path/to/module --manifest /path/to/model.json \
  --prompt 'Hello' --cache /path/to/cache --output /path/to/results
```

The standard user interface remains `models.sh`. Adapter implementations under
`apps/model-runner/src/catena_model_runner/adapters/` own weight packing, ABI,
tokenization, and decoding. Add a model manifest and installed adapter to support
another model; runner/adapter changes require a new image.

Runner tests use fixtures and mocks, with no full checkpoint or GPU:

```sh
uv run --locked --project apps/model-runner --extra execution --group test \
  python -m unittest discover -s apps/model-runner/tests -v
```
