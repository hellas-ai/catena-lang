"""Host-local checkpoint download and content-addressed prepared artifact cache."""
import hashlib
import json
from pathlib import Path
import tempfile
from .common import digest, lock, write_json
from .registry import adapter, runner_identity


def checked_file(root, name):
    path = root / name
    if Path(name).is_absolute() or ".." in Path(name).parts or path.is_symlink() or not path.is_file():
        raise ValueError(f"invalid prepared artifact path: {name}")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"prepared artifact escapes bundle: {name}")
    return path


def validate_bundle(path, manifest):
    metadata = json.loads((path / "prepared.json").read_text())
    if metadata["manifest"] != manifest or metadata["runner"] != runner_identity():
        raise ValueError("prepared weights belong to a different model layout or runner; prepare again")
    if not metadata["files"]:
        raise ValueError("empty prepared artifact")
    for name, info in metadata["files"].items():
        file = checked_file(path, name)
        if file.stat().st_size != info["bytes"] or digest(file) != info["sha256"]:
            raise ValueError(f"corrupt prepared artifact: {file}")
    return metadata


def prepare(manifest, source_spec, cache):
    implementation = adapter(manifest)
    if "prepared" in source_spec:
        path = Path(source_spec["prepared"]).resolve()
        return path, validate_bundle(path, manifest)
    if "checkpoint" in source_spec:
        source = Path(source_spec["checkpoint"]).resolve()
        if not source.is_dir():
            raise ValueError(f"checkpoint directory not found on execution host: {source}")
        origin = {"source": str(source), "revision": None}
    else:
        from huggingface_hub import snapshot_download
        source = Path(snapshot_download(manifest["checkpoint"], revision=source_spec.get("revision", "main"),
            cache_dir=cache / "hub", allow_patterns=list(implementation.CHECKPOINT_PATTERNS)))
        origin = {"source": manifest["checkpoint"], "revision": source.name}
    source_files = {str(f.relative_to(source)): digest(f) for f in sorted(source.rglob("*")) if f.is_file()}
    if not source_files:
        raise ValueError("empty checkpoint")
    identity = {"source": origin, "manifest": manifest, "runner": runner_identity(), "files": source_files}
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    destination = cache / "weights" / key
    with lock(cache / "locks" / (key + ".lock")):
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
                temp = Path(temp)
                details = implementation.prepare(source, temp, manifest)
                files = {str(f.relative_to(temp)): {"sha256": digest(f), "bytes": f.stat().st_size}
                         for f in sorted(temp.rglob("*")) if f.is_file()}
                if "prepared.json" in files:
                    raise ValueError("adapter must not write reserved prepared.json")
                metadata = dict(manifest=manifest, runner=runner_identity(), origin=origin,
                                files=files, details=details, key=key)
                write_json(temp / "prepared.json", metadata)
                temp.rename(destination)
        metadata = validate_bundle(destination, manifest)
    return destination, metadata
