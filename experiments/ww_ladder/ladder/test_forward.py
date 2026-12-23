"""Offline tests and optional reference parity on real local checkpoints.

For a separate validation environment, set LADDER_PARITY_ROOT to the directory
containing pythia-14m/ and DataDecide-fineweb-pro-10M/ with local config.json
and model.safetensors. Requires transformers==4.50.3 and ai2-olmo==0.6.0.
Run python -m unittest ladder.test_forward from the repository root.
"""
import json
import math
import os
from pathlib import Path
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from ladder.forward import _neox, _olmo, perplexities
from ladder.test_matrices import fixture


def small(olmo):
    c, s = fixture(olmo)
    c.update(layer_norm_eps=1e-5, max_position_embeddings=1024)
    if olmo:
        c.update(layer_norm_type="rms", rope=True, block_type="sequential",
                 activation_type="swiglu", max_sequence_length=1024)
        for k in ("blocks.0.attn_norm", "blocks.0.ff_norm", "ln_f"):
            s["model.transformer." + k + ".weight"] = torch.ones(8)
    else:
        c["rotary_pct"] = 0.5
        for k in ("layers.0.input_layernorm", "layers.0.post_attention_layernorm",
                  "final_layer_norm"):
            s["gpt_neox." + k + ".weight"] = torch.ones(8)
        for name in list(s):
            if name.startswith("gpt_neox.layers.") or name.startswith("gpt_neox.final"):
                s[name.replace(".weight", ".bias")] = torch.zeros(s[name].size(0))
    gen = torch.Generator().manual_seed(132)
    for name, tensor in s.items():
        if tensor.ndim == 2:
            s[name] = torch.randn(tensor.shape, generator=gen) * 0.15
    return c, s


class ForwardTests(unittest.TestCase):
    def test_causality_target_alignment_and_chunk_reduction(self):
        for olmo in (True, False):
            c, s = small(olmo)
            forward = _olmo if olmo else _neox
            rows = torch.arange(2 * 259).reshape(2, -1) % c["vocab_size"]
            altered = rows[0].clone()
            altered[17:] = 1
            a, _ = forward(c, s, rows[0])
            b, _ = forward(c, s, altered)
            torch.testing.assert_close(a[:17], b[:17], atol=0, rtol=0)
            output = perplexities(c, s, {"sample": rows.numpy()})["sample"]
            expected = []
            for row in rows:
                hidden, head = forward(c, s, row)
                expected.append((hidden @ head.T)[:-1])
            logits = torch.cat(expected)
            target = rows[:, 1:].flatten()
            nll = F.cross_entropy(logits, target, reduction="none").double().mean().item()
            self.assertAlmostEqual(output["nll"], nll, places=6)
            self.assertAlmostEqual(output["ppl"], math.exp(nll), places=5)
            self.assertEqual(output["tokens"], 516)
            self.assertEqual(output["correct"], int((logits.argmax(1) == target).sum()))

    def test_invalid_tokens(self):
        c, s = small(True)
        with self.assertRaises(ValueError):
            perplexities(c, s, {"bad": np.array([[0, -1]])})

    @unittest.skipUnless(os.environ.get("LADDER_PARITY_ROOT"), "local reference models optional")
    @torch.inference_mode()
    def test_official_implementations(self):
        from safetensors.torch import load_file
        from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
        from hf_olmo import OLMoConfig, OLMoForCausalLM

        for model, cfg, cls, forward in [
            ("pythia-14m", GPTNeoXConfig, GPTNeoXForCausalLM, _neox),
            ("DataDecide-fineweb-pro-10M", OLMoConfig, OLMoForCausalLM, _olmo),
        ]:
            path = Path(os.environ["LADDER_PARITY_ROOT"]) / model
            c = json.loads((path / "config.json").read_text())
            s = load_file(str(path / "model.safetensors"))
            ref = cls(cfg(**c)).eval()
            ref.load_state_dict(s, strict=True)
            row = torch.randint(c["vocab_size"], (257,), generator=torch.Generator().manual_seed(72))
            h, head = forward(c, {k: v.float() for k, v in s.items()}, row[:-1])
            logits = ref(row[None, :-1], use_cache=False).logits[0]
            torch.testing.assert_close(h @ head.T, logits, atol=2e-4, rtol=2e-5)
            score = perplexities(c, s, {"sample": row[None].numpy()})["sample"]
            nll = F.cross_entropy(logits, row[1:], reduction="none").double().mean().item()
            self.assertAlmostEqual(score["nll"], nll, places=5)
            self.assertEqual(score["correct"], int((logits.argmax(1) == row[1:]).sum()))
