"""Regression checks for orientation, checkpoint compatibility and probe coverage."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from transformers import GPTNeoXConfig

from offline_activations import analyze
from residual_model import build_decoder


class RoutingProbeTest(unittest.TestCase):
    def test_probe_edges_and_legacy_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "data").mkdir()
            np.arange(32, dtype="<u2").tofile(work / "data" / "validation.bin")
            for mode in ("full", "gated", "hybrid"):
                with self.subTest(mode=mode):
                    c = GPTNeoXConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                                      num_attention_heads=4, num_key_value_heads=2,
                                      num_hidden_layers=2, max_position_embeddings=8)
                    if mode != "full":
                        c.residual_mode = mode
                    root = work / "runs" / mode
                    root.mkdir(parents=True)
                    (root / "protocol.json").write_text(json.dumps(
                        {"model": c.to_dict(), "recipe": {"context": 8}}))
                    torch.save({"model": build_decoder(c).state_dict(), "metrics": {"step": 0}},
                               root / "step-00000000.pt")
                    analyze(root, threads=1)
                    with (root / "routing_records" / "step-00000000.csv").open() as f:
                        rows = list(csv.DictReader(f))
                    stats = json.loads((root / "activation_records" / "step-00000000.json").read_text())
                    self.assertIn("layers.0.attention", stats["activations"])
                    depth = [r for r in rows if r["kind"] == "depth"]
                    self.assertEqual(bool(depth), mode in ("full", "hybrid"))
                    if depth:
                        edge = next(r for r in depth if r["source"] == "block_0.attn"
                                    and r["destination"] == "block_1.attn")
                        self.assertAlmostEqual(float(edge["mean"]), 1 / 3)
                        self.assertEqual(int(edge["n_values"]), 32)
                        self.assertAlmostEqual(
                            stats["activations"]["layers.1.attn_mix"]["depth_attention_mean"][1],
                            float(edge["mean"]))
                    if mode in ("gated", "hybrid"):
                        read = next(r for r in rows if r["kind"] == "read"
                                    and r["source"] == "stream_0"
                                    and r["destination"] == "block_0.attn")
                        write = next(r for r in rows if r["kind"] == "write"
                                     and r["source"] == "block_0.attn"
                                     and r["destination"] == "stream_0")
                        self.assertEqual(int(read["n_values"]), 32 * c.hidden_size)
                        self.assertEqual(int(write["n_values"]), 32)
                        self.assertEqual(write["uniform_weight"], "")


if __name__ == "__main__":
    unittest.main()
