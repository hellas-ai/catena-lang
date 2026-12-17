# End-to-end tests

Run from the repository root:

```sh
./scripts/e2e-tests.sh                     # Local CUDA GPU
./scripts/e2e-tests.sh --runpod            # Selected, running RunPod pod
./scripts/e2e-tests.sh --prepare-only      # Export and verified codegen only
./scripts/e2e-tests.sh --case tiled-matmul # One program, all its inputs
./scripts/e2e-tests.sh --target hip        # Local HIP toolkit and GPU
```

Rust, the pinned Lean toolchain, and jq are required locally. GPU execution also
requires the selected toolkit and compatible hardware on the execution host.
For remote execution, first configure and start a pod using the
[RunPod workflow](../../runpod/usage.md). The runner neither creates nor stops pods.
The current RunPod image provides CUDA; HIP needs an image with the HIP toolkit.

Each run builds the local CLI, exports each program and certificate, and performs
verified codegen. It then executes each input through `catena runtime run` and
compares the returned values and memory bytes with the expected fixture. Runtime
memory identities are used to locate buffers, but their numeric values are not
part of the expected result. Failures produce a nonzero exit code.

The two programs multiply row-major u8 matrices modulo 256, with ABI arguments
`(a, b, c, m, n, k, tile)` and outputs `(status, c)`. Status 0 means success.
The perfect cases use `m=n=k=4`, tile 2. Predicated cases cover partial tiles:
naive uses `m=3,n=5,k=3`, and tiled uses `m=n=k=3`, both with tile 2.

Each test folder contains `Program.lean`, `Certificate.lean`, `Proofs/`, its Lake
project, and `test.json` naming the export module, program, and certificate.
Files under `inputs/` pair by filename with `expected/`. Expected files are arrays
of ABI values; memory values contain `kind: "mem"` and `bytes`.

Artifacts, input snapshots, expected results, and logs remain under a fresh
`build/e2e/<run>/` folder. Rust, Lean, and native compilation caches are reused.
Preparation-only runs are reported separately from successful GPU tests.

With RunPod, only generated modules and inputs are uploaded. Execution uses the
runtime installed in the pod image; testing runtime changes requires building
and selecting a new branch image. Each run records the local revision and the
selected pod's image reference alongside its results.
