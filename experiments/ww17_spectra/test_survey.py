"""Offline integration checks. Run with python -m unittest discover -s survey."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

if __package__:
    from . import fit, roles, weights
else:
    import fit
    import roles
    import weights


class CheckpointTests(unittest.TestCase):
    def test_neox_interleaved_heads(self):
        matrix = torch.arange(3072, dtype=torch.int16)[:, None].expand(-1, 1024)
        name = "gpt_neox.layers.0.attention.query_key_value.weight"
        parts = list(roles.projections("EleutherAI/pythia-410m", name, matrix))
        self.assertEqual(len({p[0] for p in parts}), 3)
        self.assertEqual([p[1] for p in parts], ["Q", "K", "V"])
        for i, (_, _, block) in enumerate(parts):
            self.assertEqual(tuple(block.shape), (1024, 1024))
            expected = torch.arange(3072).view(16, 3, 64)[:, i].flatten()
            self.assertTrue(torch.equal(block[:, 0].long(), expected))

    def test_standalone_and_latent_roles(self):
        for key, expected in [
            ("attn.k_proj", "K"), ("attention.attention.query", "Q"),
            ("attn1.to_q", "Q"), ("self_attn.kv_b_proj", "KV_B"),
            ("mlp.experts.1.up_proj", "expert"), ("mlp.fc1", "MLP"),
        ]:
            name = "model.layers.0." + key + ".weight"
            value = torch.eye(4)
            (out_name, role, matrix), = roles.projections("toy/model", name, value)
            self.assertEqual((out_name, role), (name, expected))
            self.assertIs(matrix, value)

    def test_shard_selection(self):
        shards = [f"model-{i}-of-12.safetensors" for i in range(1, 13)]
        names = ["pytorch_model.bin", *reversed(shards)]
        self.assertEqual(weights._weights("toy/model", names), shards)
        with self.assertRaises(ValueError):
            weights._weights("toy/model", shards[:-1])
        dit = "transformer/diffusion_pytorch_model.bin"
        self.assertEqual(weights._weights("facebook/DiT-XL-2-256",
                                         ["vae/diffusion_pytorch_model.bin", dit]), [dit])

    def test_real_weight_readers(self):
        state = {"a.weight": torch.eye(8), "a.bias": torch.zeros(8)}
        with tempfile.TemporaryDirectory() as td:
            safe = Path(td) / "model.safetensors"
            binary = Path(td) / "diffusion_pytorch_model.bin"
            save_file(state, str(safe))
            torch.save({"state_dict": state}, binary)
            for path in [safe, binary]:
                (key, matrix), = weights._matrices(path)
                self.assertEqual(key, "a.weight")
                self.assertTrue(torch.equal(matrix, state[key]))

    def test_reject_changed_revision_before_download(self):
        with patch.object(weights, "_download") as download:
            with self.assertRaises(ValueError):
                list(weights.tensors("toy/model", "a" * 40, ["model.safetensors"],
                                     metadata={"sha": "b" * 40}))
            download.assert_not_called()


class FitTests(unittest.TestCase):
    def test_real_estimators(self):
        rng = np.random.default_rng(42)
        w = rng.normal(size=(128, 128)) / np.sqrt(128)
        values = np.linalg.eigvalsh(w @ w.T)
        values[::4] = 1.0 + rng.pareto(1.25, 32)
        values.sort()
        original = values.copy()
        out = fit.fit(values, w.shape)
        np.testing.assert_array_equal(values, original)
        self.assertEqual(out["ww_status"], "ok", out)
        self.assertIn(out["slope_status"], ("ok", "nonconverged"), out)
        for method in ("ww", "slope"):
            self.assertTrue(np.isfinite(out[method + "_alpha"]))
            self.assertGreater(out[method + "_alpha"], 1)
        self.assertEqual(out["slope_cutoff"], max(out["slope_onset"], out["slope_edge"]))
        self.assertEqual(out["slope_h"], int((values >= out["slope_cutoff"]).sum()))
        self.assertEqual(out["ww_k"], int((values >= out["ww_cutoff"]).sum()))

    def test_rank_loss_and_invalid_input(self):
        out = fit.fit(np.array([0., 0., 1e-18, 1., 2.]), (8, 5))
        self.assertEqual((out["exact_zeros"], out["near_zeros"], out["numerical_rank"]),
                         (2, 1, 2))
        self.assertFalse(out["paired"])
        self.assertIsNone(out["slope_alpha"])
        with self.assertRaises(ValueError):
            fit.fit(np.array([-1., 1.]), (2, 2))




class SpectraTests(unittest.TestCase):
    def test_both_orientations_and_chunk_boundaries(self):
        from run import spectrum
        from diagnostics import common
        w = torch.randn((16, 4120), dtype=torch.float64)
        expected = np.linalg.svd(w.numpy(), compute_uv=False)[::-1] ** 2
        for a in (w, w.T):
            np.testing.assert_allclose(spectrum(a), expected, rtol=1e-10)
        x = np.arange(1., 51.)
        s = common(x, dict(ww_status='ok', slope_status='ok', ww_alpha=2,
                           ww_cutoff=5, slope_alpha=2, slope_cutoff=15))
        self.assertEqual(s['common_n'], 36)
        self.assertEqual(s['ww_common_ks'], s['slope_common_ks'])


if __name__ == "__main__":
    unittest.main()
