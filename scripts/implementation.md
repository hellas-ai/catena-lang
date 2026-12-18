# Model scripts and RunPod

These scripts are intended for debugging and testing models, **not for production**. For commands, see [model usage](../models/usage.md) and [RunPod setup](../runpod/usage.md).

## Responsibilities

- [models.sh](models.sh): Bash interface for deployment, execution, weights, and results.
- [model-build.sh](model-build.sh): builds Catena locally, exports Lean programs and certificates, and verifies certificates while generating CUDA/HIP source.
- [models-host.sh](models-host.sh): resolves deployment descriptors, invokes the runner, and records prepared weights. Runs locally or as a Bash command over SSH.
- [runpod.sh](runpod.sh): manages the selected pod, SSH connections, and file transfers.
- [Python runner](../apps/model-runner/README.md): downloads/prepares weights, tokenizes prompts, executes existing modules through Catena, and decodes results.

## Flow

1. `runpod.sh up` starts or resumes the pod using the selected image.
2. `models.sh deploy` builds and verifies locally, uploads the generated module, manifest, and build metadata, then publishes a named deployment on the pod.
3. `models.sh generate` or `forward` resolves that deployment and invokes the installed runner. No model build or upload occurs at this stage.
4. The runner prepares weights on the pod if needed. Catena compiles the supplied CUDA source and executes it. Weight and native compilation caches are reused.
5. The script retrieves results and logs into `build/models/<name>/<run-id>/`.

Local execution uses the same runner, selected with `--backend local`.

## What lives on RunPod

The [image](../runpod/dev-image/Dockerfile) contains Catena, CUDA tools, a C++ compiler, Python, uv, the runner and adapters, their locked dependencies, SSH, rsync, and jq. It contains no checkpoint weights and needs no Lean/Rust toolchain at runtime. Runner changes require rebuilding the image; Lean model changes require redeployment of the generated module.

Each local working copy of the repository (for example, your `catena-lang/` folder) remembers which pod it uses and has its own `/workspace/catena-*` directory on that pod. A separate Git clone or worktree keeps its own pod selection and remote directory.

Inside that remote directory:

- `models/deployments/<name>.json`: module/manifest paths, runner identity, configured weight source, and resolved prepared-weight location.
- `models/artifacts/<build-key>/`: generated source, ABI metadata, model manifest, and build timings.
- `models/cache/`: downloaded checkpoints, prepared weights, and compiled modules.
- `models/runs/<run-id>/`: runner logs, outputs, timings, and error artifacts.

`models.sh info NAME --backend runpod` shows the deployment's paths.
Pod selection, SSH trust, and workspace identity are stored locally in Git's private directory. The repository itself is not synchronized to the pod.

`undeploy` removes only the named descriptor. `runpod.sh stop` retains the pod volume and caches; storage remains billable. `runpod.sh delete --yes` removes the pod and its volume.
