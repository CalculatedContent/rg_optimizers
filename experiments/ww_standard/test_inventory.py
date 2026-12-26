"""Offline coverage checks. No model downloads or remote execution."""
import json
from types import SimpleNamespace
import unittest

import torch
from torch import nn

from inventory import matrix_inventory
import measure
import neox_data


def _model(tied):
    m = nn.Module()
    m.config = SimpleNamespace(model_type="gpt2")
    m.transformer = nn.Module()
    m.transformer.wte = nn.Embedding(32, 8)
    m.transformer.wpe = nn.Embedding(16, 8)
    m.lm_head = nn.Linear(8, 32, bias=False)
    w = m.transformer.wte.weight
    m.lm_head.weight = w if tied else nn.Parameter(w.detach().clone())
    b = nn.Module()
    m.transformer.h = nn.ModuleList([b])
    b.attn, b.mlp = nn.Module(), nn.Module()
    b.attn.c_attn, b.attn.c_proj = nn.Linear(24, 8), nn.Linear(8, 8)
    b.mlp.c_fc, b.mlp.c_proj = nn.Linear(32, 8), nn.Linear(8, 32)
    b.extra = nn.Linear(8, 4)
    b.register_buffer("mask", torch.ones(8, 8))
    return m.requires_grad_(False)


class InventoryTests(unittest.TestCase):
    def test_full_gpt2_and_aliases(self):
        for tied in (True, False):
            with self.subTest(tied=tied):
                model = _model(tied)
                rows = matrix_inventory(model, measure.projections)
                native = {(i, role): json.loads(meta["ww_names"]) for i, role, _, meta in rows
                          if meta["ww_scope"] == "native"}
                self.assertEqual(len(native), 7 if tied else 8)
                self.assertEqual(len(rows), len(native) + 3)
                self.assertEqual({name for names in native.values() for name in names},
                                 {n for n, t in model.named_parameters(remove_duplicate=False) if t.ndim == 2})
                self.assertIn((0, "packed_qkv"), native)
                self.assertIn((0, "other:transformer.h.0.extra.weight"), native)
                self.assertIn((-1, "position_embedding"), native)
                self.assertEqual("lm_head.weight" in native[-1, "token_embedding"], tied)
                self.assertEqual((-1, "lm_head") in native, not tied)
                self.assertEqual({role for _, role, _, meta in rows if meta["ww_scope"] == "derived"},
                                 set("QKV"))

    def test_native_neox_has_no_duplicate_inference_copy(self):
        model = nn.Module()
        model.config = SimpleNamespace(model_type="gpt_neox", num_hidden_layers=1,
                                       hidden_size=8, num_attention_heads=2)
        model.gpt_neox = nn.Module()
        model.gpt_neox.embed_in = nn.Embedding(32, 8)
        model.embed_out = nn.Linear(8, 32, bias=False)
        b = nn.Module()
        model.gpt_neox.layers = nn.ModuleList([b])
        b.attention, b.mlp = nn.Module(), nn.Module()
        b.attention.query_key_value = nn.Linear(8, 24, bias=False)
        b.attention.dense = nn.Linear(8, 8, bias=False)
        b.mlp.dense_h_to_4h = nn.Linear(8, 32, bias=False)
        b.mlp.dense_4h_to_h = nn.Linear(32, 8, bias=False)
        model.raw = {"sequential.0.word_embeddings.weight": torch.randn(32, 8),
                     "sequential.5.final_linear.weight": torch.randn(32, 8),
                     **{"sequential.2." + n: t.detach().clone() for n, t in b.named_parameters()}}
        model.load_state_dict(neox_data.hf_state(model.raw, 1), strict=True)
        rows = matrix_inventory(model, neox_data.projections)
        native = {(i, role) for i, role, _, meta in rows if meta["ww_scope"] == "native"}
        self.assertEqual(native, {(-1, "token_embedding"), (-1, "lm_head"), (0, "packed_qkv"),
                                  (0, "O"), (0, "up"), (0, "down")})
        self.assertEqual(len(rows), 9)
        source = model.raw["sequential.2.attention.query_key_value.weight"].reshape(2, 3, 4, 8)
        tensors = {role: t for _, role, t, _ in rows}
        for j, role in enumerate("QKV"):
            torch.testing.assert_close(tensors[role], source[:, j].reshape(8, 8))
        # A normal HF load has only the registered inference matrices.
        del model.raw
        standard = matrix_inventory(model, measure.projections)
        self.assertEqual({(b, role): meta for b, role, _, meta in standard},
                         {(b, role): meta for b, role, _, meta in rows})

    def test_pico_decoder_coverage_without_kv_broadcast(self):
        import beetle
        cfg = SimpleNamespace(model_type="pico_decoder", n_layers=2, d_model=16,
                              activation_hidden_dim=32, attention_n_heads=4,
                              attention_n_kv_heads=1, vocab_size=32, norm_eps=1e-5)
        rows = matrix_inventory(beetle.Beetle(cfg), beetle.projections)
        self.assertTrue(all(meta["ww_scope"] == "native" for _, _, _, meta in rows))
        shapes = {(i, role): tuple(t.shape) for i, role, t, _ in rows}
        self.assertEqual(len(shapes), 2 * 7 + 2)
        for i in range(2):
            self.assertEqual(shapes[i, "K"], (4, 16))
            self.assertEqual(shapes[i, "V"], (4, 16))
            self.assertEqual(shapes[i, "Q"], (16, 16))
        for role in ("token_embedding", "lm_head"):
            self.assertEqual(shapes[-1, role], (32, 16))

    def test_dynamic_alibi_raw_dictionary(self):
        import dynamic_alibi
        model = nn.Module()
        model.config = SimpleNamespace(num_hidden_layers=1)
        model.w = {"model.embeddings": torch.randn(32, 8), "lm_head": torch.randn(32, 8),
                   "model.layers.0.mlp.gate_proj": torch.randn(64, 8),
                   "model.layers.0.mlp.down_proj": torch.randn(8, 32),
                   **{f"model.layers.0.attn.{role}_proj": torch.randn(8, 8) for role in "qkvo"}}
        rows = matrix_inventory(model, dynamic_alibi.projections)
        self.assertEqual(len(rows), 10)
        self.assertEqual({role for _, role, _, meta in rows if meta["ww_scope"] == "derived"},
                         {"gate", "up"})
        self.assertIn((0, "packed_gate_up"), [(i, role) for i, role, _, _ in rows])

    def test_missing_vocabulary_head(self):
        model = _model(False)
        del model.lm_head
        with self.assertRaisesRegex(ValueError, "vocabulary head"):
            matrix_inventory(model, measure.projections)
