# Model runner

- [Usage](../../models/usage.md): local and RunPod workflows.
- [Package](pyproject.toml): uv project and execution dependencies.
- [CLI](src/catena_model_runner/cli.py): execute an existing module on this host.
- [Orchestration](../../scripts/models.sh): Bash deployment and execution interface.
- [Adapter contract](src/catena_model_runner/registry.py): installed adapters and supported operations.
- [Worker](src/catena_model_runner/worker.py): host-local preparation and execution.
- [Weights](src/catena_model_runner/weights.py): checkpoint downloads and prepared bundles.
- [Qwen adapter](src/catena_model_runner/adapters/qwen3.py): packing, ABI, and decoding.
- [Tests](tests/): small runner and adapter checks.

```sh
uv run --locked --project apps/model-runner catena-model-runner --help
```
