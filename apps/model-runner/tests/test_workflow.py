"""Exercise the shared workflow with a second, non-language-model adapter."""
import json
from pathlib import Path
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

from catena_model_runner import PROTOCOL_VERSION
from catena_model_runner import cli, registry, worker


class WorkflowTests(unittest.TestCase):
    def test_generic_adapter_has_its_own_outputs_and_no_qwen_abi(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "data.bin").write_bytes(b"abc")
            model = {"adapter": "fixture", "operations": ["forward"], "layout_version": 7}
            module = ModuleType("catena_model_runner.adapters.fixture")
            module.OPERATIONS = frozenset({"forward"})
            module.CHECKPOINT_PATTERNS = ("*.bin",)
            def prepare(source, destination, manifest):
                (destination / "matrix.dat").write_bytes((source / "data.bin").read_bytes())
                return {"layout": "fixture"}
            def execute(request, prepared, catena, factory, cache):
                self.assertEqual(request["entries"], ["fixture"])
                # No tokenizer, vocabulary, logits, five-argument ABI, or generation.
                return {"status": "completed", "matrix_bytes": len((prepared / "matrix.dat").read_bytes()), "timings": {}}
            module.prepare = prepare
            module.execute = execute
            module.estimate_memory = lambda manifest, request: 1024
            native = root / "module"
            native.mkdir()
            (native / "meta.json").write_text(json.dumps({"functions": [{"source_name": "fixture"}]}))
            request = dict(module=str(native), protocol=PROTOCOL_VERSION, runner=registry.runner_identity(),
                           model=model, operation="forward", source={"checkpoint": str(checkpoint)},
                           cache=str(root / "cache"), output=str(root / "output"))
            with patch.dict("sys.modules", {module.__name__: module}):
                result = worker.execute(request)
                self.assertEqual(result["matrix_bytes"], 3)
                self.assertEqual(result["checkpoint"]["source"], str(checkpoint))
                self.assertTrue((root / "output/result.json").exists())
                # Run through the public CLI with explicit artifacts and no repository.
                manifest_file = root / "model.json"
                manifest_file.write_text(json.dumps(model))
                args = cli.parse_args(["forward", "--manifest", str(manifest_file),
                                       "--module", str(native), "--checkpoint", str(checkpoint),
                                       "--prompt", "input", "--cache", str(root / "cache"),
                                       "--output", str(root / "cli-output")])
                cli.run_cli(args)
                self.assertEqual(json.loads((root / "cli-output/result.json").read_text())["matrix_bytes"], 3)
                request["operation"] = "generate"
                with self.assertRaisesRegex(ValueError, "does not support"):
                    worker.execute(request)

    def test_missing_module_fails_before_weights(self):
        request = dict(protocol=PROTOCOL_VERSION, runner=registry.runner_identity(),
                       model={"operations": ["forward"]}, operation="forward",
                       module="/nonexistent/catena-module")
        with patch.object(worker, "adapter"), patch.object(worker, "prepare") as prepare:
            with self.assertRaises(FileNotFoundError):
                worker.execute(request)
            prepare.assert_not_called()

    def test_stale_image_fails_before_download(self):
        request = {"protocol": PROTOCOL_VERSION, "runner": "old"}
        with patch.object(worker, "prepare") as prepare:
            with self.assertRaisesRegex(ValueError, "runner/image mismatch"):
                worker.execute(request)
            prepare.assert_not_called()



if __name__ == "__main__":
    unittest.main()
