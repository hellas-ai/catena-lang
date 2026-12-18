# Remote GPU development

Generate code locally and run it on a RunPod GPU. The image contains the normal
`catena` CLI and CUDA compilation tools. Only explicitly selected modules and
input/request files are uploaded; no repository source is synchronized to the pod.

## Setup

Install Bash, Git, curl, jq, rsync, OpenSSH and flock locally (Linux).
Add your SSH public key to your RunPod account. Set `RUNPOD_SSH_KEY` to the
matching private key path and keep that file owned by you with mode `600`:

```sh
install -m 600 runpod/.env.runpod.example runpod/.env
# Edit runpod/.env: RUNPOD_API_KEY, RUNPOD_SSH_KEY, RUNPOD_REGISTRY_AUTH_ID.
```

`RUNPOD_REGISTRY_AUTH_ID` is required: set it to your private registry credential
ID from RunPod. `up` applies it when creating a pod or resuming a stopped pod.

SSH asks for confirmation before saving a new pod host key in this checkout's
`known_hosts` file. Previously trusted keys are checked automatically; changed
keys are rejected. An unattended connection to an unknown host fails unless its
key has already been trusted interactively.

The [pod specification](pod.catena-dev.example.json) selects the development
image and GPU constraints. With `gpu.id` omitted, `up` tries available NVIDIA
GPUs from cheapest to most expensive using current catalog prices, keeping the
configured cloud and resource constraints. It advances only on a capacity
rejection. Set `gpu.id` to pin a GPU. Automatic selection needs `catalog:read`
API access; storage costs are additional. Review the GPU
and disk configuration before `up`, which creates a billable pod. To use a custom
specification, use the RunPod API v2 format and pass its path to `up` on first creation.

## Build and select an image

Pushes to `catena2` temporarily build and publish the image. Remove this push
trigger once the workflow is available on the default branch.

In GitHub Actions, open **RunPod Image → Run workflow** and select the branch to
build. The workflow must be present on the default branch to appear in the manual
workflow menu, and the selected branch must contain the Dockerfile and workflow.
See [GitHub's manual workflow instructions](https://docs.github.com/en/actions/how-tos/manage-workflow-runs/manually-run-a-workflow).

The action publishes to `ghcr.io/hellas-ai/catena-lang/runpod-dev` with:

- `branch-<branch>`: the latest build of that branch; `/` becomes `-`.
- `sha-<full-commit-sha>`: the build tagged with its source commit.
- `latest`: updated only by builds of the repository's default branch.

Copy the image reference from the action's summary. It also provides a command
using the image digest, which selects an exact build even if a tag is republished.
For example, after building branch `feature/my-runtime`:

```sh
./scripts/runpod.sh up --image ghcr.io/hellas-ai/catena-lang/runpod-dev:branch-feature-my-runtime
```

You can also set `RUNPOD_IMAGE` in `runpod/.env`; `--image` takes precedence.
With neither set, a new pod uses the image in the pod specification (`latest` by
default). `up` without an image override resumes the selected pod with its existing
image. Requesting a different image for that pod fails: download needed results,
run `delete --yes`, then create a pod with the new image. Rebuilding a tag does not
update an existing pod.

Runtime, Python runner, and model adapter changes require committing/pushing the branch and triggering the action.
Program changes only require local generation and upload. Generate with the same
commit as the selected image when changing codegen or ABI conventions.

## Workflow

Run the complete [end-to-end suite](../tests/e2e/usage.md) against the selected pod:

```sh
./scripts/e2e-tests.sh --runpod
```

This builds and generates locally, uploads modules and inputs, runs them, and
compares the downloaded results. The pod must already be running.

For individual programs, the manual steps are below.

Generate the module locally using the full CLI. For development, export the
example and skip certificate verification during code generation:

```sh
cargo build -p catena-cli
mkdir -p build
target/debug/catena lean export Certificate \
  --project tests/e2e/naive-matmul \
  --program CatenaLean.E2E.NaiveMatmul.program \
  --certificate CatenaLean.E2E.NaiveMatmul.certificate \
  -o build/naive-matmul.ndjson
target/debug/catena codegen build/naive-matmul.ndjson \
  --program CatenaLean.E2E.NaiveMatmul.program \
  --allow-unverified --target cuda --output-dir build/naive-matmul
```

Lean is needed locally for export and building the full CLI. `--allow-unverified`
skips certificate admission at codegen, even though this example exports one.
Output paths must be new; choose fresh paths when repeating export and codegen.

After selecting the image, upload the generated module and inputs, then execute:

```sh
./scripts/runpod.sh push build/naive-matmul/ build/naive-matmul/
./scripts/runpod.sh push tests/e2e/naive-matmul/inputs/perfect.json build/inputs.json
./scripts/runpod.sh exec -- catena runtime run build/naive-matmul \
  --inputs build/inputs.json \
  --output build/result.json
./scripts/runpod.sh pull build/result.json build/result.json
./scripts/runpod.sh stop
```

The pod compiles the uploaded CUDA source with `nvcc` and executes it through
`catena runtime`. It needs neither a Rust nor a Lean toolchain.
See [runtime usage](../crates/catena-runtime/usage.md) for other examples.

`up` reuses this checkout's pod, resumes it if stopped, discovers the SSH endpoint,
and waits for SSH readiness. A timeout preserves the pod selection so you can
inspect or stop it. `exec` and `shell` require a running pod; they never create one.
Use `exec -- bash -lc 'command1 && command2'` when you need shell operators.
`status` shows the selected pod; `shell` opens an interactive session.

`push` accepts a generated module directory (only `meta.json` and the referenced
`source.cu` or `source.hip` are sent) or a single JSON file containing an input
array. Extra files inside module directories are never uploaded. Symlinks,
including symlinked parent directories, are rejected. Remote paths are relative
to the workspace. The examples store modules, inputs, and results under `build/`.
`pull` downloads the explicitly selected result path.

## Pod state

Each checkout/worktree has its own pod selection and unique `/workspace/catena-*`
directory. Local state lives in Git's private directory. `exec` and `shell` run in
that remote workspace without uploading files. Commands from the same checkout
are serialized by a lock; exit `shell` before issuing another command there.

`stop` releases the GPU and retains the pod volume; storage remains billable.
Restarting depends on GPU availability on that machine. `delete --yes` deletes the
pod and its volume and clears the saved pod ID. Download needed results first.
See [RunPod's restart documentation](https://docs.runpod.io/pods/troubleshooting/zero-gpus).

## Image contents

The [image workflow](../.github/workflows/docker.yml) builds and publishes the
[Dockerfile](dev-image/Dockerfile) when manually triggered or on pushes to `catena2`. The build stage
uses Rust and the pinned Lean toolchain to compile the full Catena CLI. The
execution stage contains that binary, CUDA with a host C++ compiler, SSH, rsync,
Python, uv, and the installed model runner with locked execution dependencies.
It checks that the CLI and runner start without the build stage's toolchains.

Check shell syntax locally:

```sh
bash -n scripts/runpod.sh runpod/dev-image/entrypoint.sh
```

## Model artifacts

The repository orchestration in `scripts/models.sh` builds verified modules,
selects the backend, transfers artifacts, and invokes the installed runner.
The [model runner](../models/usage.md) accepts existing modules, prepares checkpoints
on the selected pod, then tokenizes, executes, and decodes there. The image includes the
runner and adapters from `apps/model-runner`, installed with `uv sync --locked`.
Deployment uploads the generated module, manifest, and build metadata.
Generation resolves the named deployment on the pod and uploads no files. Runner/adapter
changes require a new image; no Python worker is uploaded per run.

For model weights, use the same interface:

```sh
./scripts/models.sh weights upload qwen3 --backend runpod --prepared /local/bundle
```

Internally, `push-file` uploads explicit regular files, skips matching SHA-256
content, verifies temporary transfers, and publishes them by rename. The bundle
manifest is published last. No directories or repository source trees are
implicitly synchronized.
