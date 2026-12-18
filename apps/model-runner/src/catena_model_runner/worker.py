"""The same complete model operation runs locally or inside the pod image."""
from pathlib import Path
import json
import time
from . import PROTOCOL_VERSION
from .common import write_json
from .registry import adapter, runner_identity
from .session import Session
from .weights import prepare


def execute(request, catena="catena", session_factory=Session):
    if request.get("protocol") != PROTOCOL_VERSION or request.get("runner") != runner_identity():
        raise ValueError("runner/image mismatch; use the runner version that created the request")
    manifest = request["model"]
    implementation = adapter(manifest)
    operation = request["operation"]
    if operation != "prepare" and operation not in manifest["operations"]:
        raise ValueError(f"model does not support {operation!r}")
    if operation != "prepare":
        module = Path(request["module"]).resolve()
        metadata = json.loads((module / "meta.json").read_text())
        request = dict(request, module=str(module),
                       entries=[entry["source_name"] for entry in metadata["functions"]])
    started = time.perf_counter()
    output = Path(request["output"])
    output.mkdir(parents=True, exist_ok=True)
    cache = Path(request["cache"]).resolve()
    prepared, metadata = prepare(manifest, request["source"], cache)
    prepare_seconds = time.perf_counter() - started
    if operation == "prepare":
        result = {"status": "prepared", "prepared": str(prepared), "timings": {}}
    else:
        result = implementation.execute(request, prepared, catena, session_factory, cache)
    result.update(prepared=str(prepared), checkpoint=metadata["origin"], weights_key=metadata["key"],
                  weights_files=metadata["files"], runner=request["runner"])
    result.setdefault("timings", {}).update(weight_prepare_seconds=prepare_seconds,
                                            worker_seconds=time.perf_counter()-started)
    write_json(output / "result.json", result)
    return result
