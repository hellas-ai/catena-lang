"""Execute existing native modules on this host, independently of a checkout."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
from . import PROTOCOL_VERSION
from .common import write_json
from .registry import runner_identity
from .worker import execute


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run an existing CUDA/HIP model module on this host.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("info", help="runner protocol and content identity")
    worker = commands.add_parser("worker", help="execute a JSON request on this host")
    worker.add_argument("request", type=Path)
    worker.add_argument("--catena", default="catena")
    for command in ("prepare", "forward", "generate"):
        p = commands.add_parser(command, help="prepare weights" if command == "prepare" else None)
        p.add_argument("--manifest", required=True, type=Path)
        p.add_argument("--output", required=True, type=Path)
        p.add_argument("--cache", type=Path, default=Path.home() / ".cache/catena-model-runner")
        p.add_argument("--catena", default="catena")
        source = p.add_mutually_exclusive_group()
        source.add_argument("--checkpoint", help="checkpoint directory on this host")
        source.add_argument("--prepared", help="prepared bundle directory on this host")
        source.add_argument("--revision", default="main")
        if command == "prepare":
            continue
        p.add_argument("--module", required=True, type=Path, help="generated module directory containing meta.json and CUDA/HIP source")
        p.add_argument("--prompt", required=True)
        p.add_argument("--device", type=int, default=0)
        p.add_argument("--raw", action="store_true")
        p.add_argument("--model-options", type=json.loads, default={}, metavar="JSON")
        p.add_argument("--temperature", type=float, default=0.0)
        p.add_argument("--top-p", type=float, default=1.0)
        p.add_argument("--seed", type=int, default=0)
        if command == "generate":
            p.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args(argv)
    if args.command in ("forward", "generate"):
        if args.device < 0 or args.seed < 0:
            parser.error("--device and --seed must be nonnegative")
        if not 0 <= args.temperature < float("inf") or not 0 < args.top_p <= 1:
            parser.error("temperature must be finite and nonnegative; top-p must be in (0, 1]")
        if not isinstance(args.model_options, dict):
            parser.error("--model-options must be a JSON object")
        if args.command == "generate" and args.max_new_tokens < 1:
            parser.error("--max-new-tokens must be positive")
    return args


def run_cli(args):
    if args.command == "info":
        print(json.dumps({"protocol": PROTOCOL_VERSION, "runner": runner_identity()}))
        return
    if args.command == "worker":
        request = json.loads(args.request.read_text())
    else:
        source = ({"checkpoint": args.checkpoint} if args.checkpoint else
                  {"prepared": args.prepared} if args.prepared else {"revision": args.revision})
        request = dict(protocol=PROTOCOL_VERSION, runner=runner_identity(),
                       model=json.loads(args.manifest.read_text()), operation=args.command,
                       source=source, output=str(args.output.resolve()), cache=str(args.cache.resolve()))
        if args.command != "prepare":
            request["module"] = str(args.module.resolve())
            for key, default in (("prompt", ""), ("raw", False), ("device", 0), ("model_options", {}),
                                 ("temperature", 0), ("top_p", 1), ("seed", 0), ("max_new_tokens", 1)):
                request[key] = getattr(args, key, default)
    try:
        result = execute(request, args.catena)
    except Exception as error:
        output = Path(request["output"])
        output.mkdir(parents=True, exist_ok=True)
        write_json(output / "error.json", {"error": str(error)})
        raise
    print(result.get("text", result.get("prepared", json.dumps(result))))


def main():
    try:
        run_cli(parse_args())
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError, ImportError) as error:
        print(f"catena-model-runner: {error}", file=sys.stderr)
        sys.exit(1)
