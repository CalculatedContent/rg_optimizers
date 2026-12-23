"""Unit tests for projection coverage and row ordering."""
import unittest

import numpy as np
import torch

from ladder.matrices import iter_matrices


def fixture(olmo, kv=2):
    def matrix(*dims):
        return torch.arange(np.prod(dims), dtype=torch.float32).view(*dims)
    if olmo:
        c = dict(model_type="hf_olmo", n_layers=1, d_model=8, n_heads=2, n_kv_heads=kv,
                 vocab_size=19, embedding_size=20, mlp_ratio=8)
        prefix = "model.transformer.blocks.0."
        state = {"model.transformer.wte.weight": matrix(20, 8),
                 "model.transformer.ff_out.weight": matrix(20, 8),
                 prefix + "att_proj.weight": matrix(8 + kv * 8, 8),
                 prefix + "attn_out.weight": matrix(8, 8),
                 prefix + "ff_proj.weight": matrix(64, 8),
                 prefix + "ff_out.weight": matrix(8, 32)}
    else:
        c = dict(model_type="gpt_neox", num_hidden_layers=1, hidden_size=8,
                 num_attention_heads=2, vocab_size=20, intermediate_size=32)
        prefix = "gpt_neox.layers.0."
        state = {"gpt_neox.embed_in.weight": matrix(20, 8),
                 "embed_out.weight": matrix(20, 8),
                 prefix + "attention.query_key_value.weight": matrix(24, 8),
                 prefix + "attention.dense.weight": matrix(8, 8),
                 prefix + "mlp.dense_h_to_4h.weight": matrix(32, 8),
                 prefix + "mlp.dense_4h_to_h.weight": matrix(8, 32)}
    return c, state


class MatrixTests(unittest.TestCase):
    def test_pythia(self):
        cfg, state = fixture(False)
        state["unexpected"] = torch.ones(2, 3, dtype=torch.bfloat16)
        state["vector"] = torch.zeros(9)
        items = list(iter_matrices(cfg, state))
        roles = {meta["role"]: a for _, a, meta in items}
        self.assertEqual(len(roles), 10)
        self.assertEqual(roles["OTHER"].dtype, np.float32)
        self.assertEqual({key for key, _, m in items if m["kind"] == "raw"},
                         {key for key, v in state.items() if v.ndim == 2})
        for index, role in enumerate(("Q", "K", "V")):
            expected = np.r_[0:4, 12:16] + index * 4
            np.testing.assert_array_equal(roles[role][:, 0], expected * 8)

    def test_olmo(self):
        for kv in (1, 2):
            cfg, state = fixture(True, kv)
            items = list(iter_matrices(cfg, state))
            roles = {meta["role"]: a for _, a, meta in items}
            self.assertEqual(len(roles), 11)
            self.assertEqual(roles["K"].shape, (kv * 4, 8))
            for children, raw in ((("Q", "K", "V"), "QKV"),
                                  (("MLP_UP", "MLP_GATE"), "MLP_FUSED")):
                combined = np.vstack([roles[child] for child in children])
                np.testing.assert_array_equal(combined, roles[raw])
            self.assertEqual({meta["role"] for _, _, meta in items if meta["block"] is None},
                             {"EMBED", "HEAD"})

    def test_mutating_raw_cannot_change_derived_or_source(self):
        cfg, state = fixture(True)
        for key, a, meta in iter_matrices(cfg, state):
            if meta["role"] == "QKV":
                a[:] = -1
                self.assertEqual(state[key][0, 0], 0)
            if meta["role"] == "Q":
                self.assertEqual(a[0, 0], 0)

    def test_missing_or_bad_weight_blocks_first_yield(self):
        for olmo in (True, False):
            cfg, state = fixture(olmo)
            key = list(state)[-1]
            state[key] = torch.ones(8, 31)
            with self.assertRaisesRegex(ValueError, "shape"):
                next(iter_matrices(cfg, state))
            del state[key]
            with self.assertRaisesRegex(ValueError, "missing required"):
                next(iter_matrices(cfg, state))
