"""Small real safetensors fixtures; no model checkpoint download."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from catena_model_runner.adapters import qwen3


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
                     "requires the execution extra")
class ConversionTests(unittest.TestCase):
    def test_bfloat16_float16_and_float32_pack_in_declared_order(self):
        import torch
        from safetensors.torch import save_file
        config = dict(model_type="qwen3", hidden_size=1024, intermediate_size=3072,
                      num_hidden_layers=28, num_attention_heads=16, num_key_value_heads=8,
                      head_dim=128, vocab_size=151936, tie_word_embeddings=True,
                      rms_norm_eps=1e-6, rope_theta=1000000, hidden_act="silu",
                      max_position_embeddings=40960)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config.json").write_text(json.dumps(config))
            tensors = {"a": torch.tensor([[1., -2., 0.5], [4., 8., 16.]], dtype=torch.bfloat16),
                       "b": torch.tensor([3., 7.], dtype=torch.float16),
                       "c": torch.tensor([11.], dtype=torch.float32)}
            save_file(tensors, root / "model.safetensors")
            order = [("b", (2,)), ("a", (2, 3)), ("c", (1,))]
            with patch.object(qwen3, "tensors", return_value=iter(order)):
                offsets = qwen3.convert(root, root / "packed")
            np.testing.assert_array_equal(np.fromfile(root / "packed", dtype="<f4"),
                                          [3., 7., 1., -2., 0.5, 4., 8., 16., 11.])
            self.assertEqual([x["byte_offset"] for x in offsets], [0, 8, 32])
            with patch.object(qwen3, "tensors", return_value=iter([("a", (6,))])):
                with self.assertRaisesRegex(ValueError, "unexpected shape"):
                    qwen3.convert(root, root / "bad-shape")
            with patch.object(qwen3, "tensors", return_value=iter([("missing", (1,))])):
                with self.assertRaisesRegex(ValueError, "missing tensor"):
                    qwen3.convert(root, root / "missing")
