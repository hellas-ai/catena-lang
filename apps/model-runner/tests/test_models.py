"""Small adapter tests; no checkpoint download, real GPU, or model inference."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from catena_model_runner.adapters import qwen3
from catena_model_runner import sampling, weights


class FakeSession:
    last = None

    def __init__(self, *args):
        FakeSession.last = self
        self.ready = {"compile_load_seconds": 0.01}
        self.calls = []
        self.uploads = []
        self.closed = False

    def request(self, **request):
        op = request["op"]
        if op == "upload":
            self.uploads.append(request["id"])
        if op == "call":
            self.calls.append(request["inputs"][-1]["u64"])
            result = {"values": [{"u64": 0}]}
        else:
            result = {}
        if op == "download":
            np.array([0, 1, 4], dtype="<f4").tofile(request["file"])
        return {"seconds": 0.01, "result": result}

    def close(self):
        self.closed = True
        return 0


class ModelTests(unittest.TestCase):
    def test_packed_abi_size(self):
        self.assertEqual(sum(int(np.prod(shape))*4 for _, shape in qwen3.tensors()), 2384199680)
        self.assertEqual(len(set(name for name, _ in qwen3.tensors())), 310)

    def test_weight_cache_detects_corruption_and_tokenizer_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            source = path / "checkpoint"
            source.mkdir()
            (source / "config.json").write_text("{}")
            (source / "tokenizer.json").write_text("v1")
            (source / "model.safetensors").write_bytes(b"source")
            source_spec = {"checkpoint": str(source)}
            def prepare(source, output, manifest):
                (output / "weights.f32").write_bytes(b"packed")
                return {}
            manifest = {"adapter": "qwen3", "operations": ["forward"], "layout_version": 1}
            with patch.object(qwen3, "prepare", side_effect=prepare) as converter:
                first, _ = weights.prepare(manifest, source_spec, path / "cache")
                cached, _ = weights.prepare(manifest, source_spec, path / "cache")
                self.assertEqual(first, cached)
                self.assertEqual(converter.call_count, 1)
                (source / "tokenizer.json").write_text("v2")
                changed, _ = weights.prepare(manifest, source_spec, path / "cache")
                self.assertNotEqual(first, changed)
                (changed / "weights.f32").write_bytes(b"broken")
                with self.assertRaises(ValueError):
                    weights.prepare(manifest, source_spec, path / "cache")

    def test_sampling(self):
        logits = np.array([1., 9., 2.])
        self.assertEqual(sampling.sample(logits, 0, 1, None), 1)
        self.assertEqual(sampling.sample(logits, 1, 0.1, np.random.default_rng(4)), 1)
        a, b = np.random.default_rng(42), np.random.default_rng(42)
        self.assertEqual([sampling.sample(logits, 4, 1, a) for _ in range(20)],
                         [sampling.sample(logits, 4, 1, b) for _ in range(20)])
        with self.assertRaises(ValueError):
            sampling.sample(np.array([float('nan')]), 0, 1, a)

    def test_generation_retains_weights_and_stops_at_eos(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "weights").write_bytes(b"1234")
            request = dict(model=dict(vocabulary_size=3, workspace_words_per_token=2,
                           weight_bytes=4, max_positions=10), tokens=[0], operation="generate",
                           max_new_tokens=3, temperature=0, top_p=1, seed=0, eos_token_ids=[],
                           weights=str(path / "weights"), output=str(path / "output"), module="fake",
                           device=0, entry="forward")
            result = qwen3.execute_tokens(request, "catena", FakeSession, path)
            self.assertEqual(result["generated_token_ids"], [2, 2, 2])
            self.assertEqual(FakeSession.last.calls, [1, 2, 3])
            self.assertEqual(FakeSession.last.uploads.count("weights"), 1)
            self.assertTrue(FakeSession.last.closed)
            request["output"] = str(path / "eos-output")
            request["eos_token_ids"] = [2]
            result = qwen3.execute_tokens(request, "catena", FakeSession, path)
            self.assertEqual(result["stop_reason"], "eos")
            self.assertEqual(len(FakeSession.last.calls), 1)
            request["tokens"] = [3]
            with self.assertRaises(ValueError):
                qwen3.execute_tokens(request, "catena", FakeSession, path)


if __name__ == "__main__":
    unittest.main()
