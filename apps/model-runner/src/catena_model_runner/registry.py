"""Manifest adapters and the installed adapter interface."""
import hashlib
import importlib
from pathlib import Path
import re
from typing import Protocol


class Adapter(Protocol):
    OPERATIONS: frozenset[str]
    CHECKPOINT_PATTERNS: tuple[str, ...]

    def prepare(self, source: Path, destination: Path, manifest: dict) -> dict:
        """Write portable prepared files into destination; return adapter metadata."""

    def estimate_memory(self, manifest: dict, request: dict) -> int:
        """Estimate device bytes before downloading checkpoint assets."""

    def execute(self, request: dict, prepared: Path, catena: str, session_factory, cache: Path) -> dict:
        """Encode inputs, own execution/generation state, and decode outputs."""


def adapter(manifest):
    name = manifest.get("adapter", "")
    if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
        raise ValueError("invalid model adapter name")
    try:
        module = importlib.import_module(f"catena_model_runner.adapters.{name}")
    except ModuleNotFoundError as error:
        if error.name == f"catena_model_runner.adapters.{name}":
            raise ValueError(f"adapter {name!r} is not installed in this runner") from error
        raise
    if not set(manifest["operations"]) <= module.OPERATIONS:
        raise ValueError("manifest advertises operations not supported by its adapter")
    return module


def runner_identity():
    """Identify the installed runner implementation."""
    result = hashlib.sha256()
    root = Path(__file__).parent
    for file in sorted(root.rglob("*.py")):
        result.update(str(file.relative_to(root)).encode())
        result.update(file.read_bytes())
    return result.hexdigest()
