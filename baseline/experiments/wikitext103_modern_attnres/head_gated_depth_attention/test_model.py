"""CPU checks; setup.sh also runs a real eight-chip XLA forward/backward."""
import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from model import Decoder
from head_gated_depth_attention import HeadGatedDepthDecoder, head_mix, GATE_INIT
from routing_diagnostics import RouteCollector


def config(layers=3):
    return SimpleNamespace(vocab_size=89, hidden_size=24, num_hidden_layers=layers,
                           num_attention_heads=6, num_key_value_heads=2,
                           intermediate_size=48, max_position_embeddings=16)


class HeadGatedTests(unittest.TestCase):
    def test_head_specific_formula_and_limits(self):
        # Both queries share the same KV head but select opposite depth sources.
        q = torch.tensor([[[[2., 0.]], [[-2., 0.]]]])
        k = torch.tensor([[[[-1., 0.]]]])
        old_k = -k
        v = torch.ones_like(q)
        old_v = 3 * v
        one = torch.ones_like(q[..., 0])
        zero = torch.zeros_like(one)
        raw = torch.stack([(q * old_k).sum(-1), (q * k).sum(-1)], -1) / math.sqrt(2)
        p = raw.softmax(-1)
        self.assertGreater(p[0, 0, 0, 0], p[0, 1, 0, 0])
        for g in (zero, one, torch.full_like(one, GATE_INIT)):
            result, weights = head_mix(q, k, v, [(old_k, old_v)], g)
            expected = torch.stack((g * p[..., 0], 1 - g + g * p[..., 1]), -1)
            torch.testing.assert_close(weights, expected)
            torch.testing.assert_close(result, expected[..., 0, None]*old_v + expected[..., 1, None]*v)
            torch.testing.assert_close(weights.sum(-1), one)
        same, weights = head_mix(q, k, v, [], zero)
        self.assertIs(same, v)
        torch.testing.assert_close(weights, torch.ones_like(weights))

    def test_backbone_and_closed_gate_equivalence(self):
        c = config()
        torch.manual_seed(42)
        base = Decoder(c)
        torch.manual_seed(42)
        model = HeadGatedDepthDecoder(c)
        for name, tensor in base.state_dict().items():
            torch.testing.assert_close(model.state_dict()[name], tensor, rtol=0, atol=0)
        extras = set(model.state_dict()) - set(base.state_dict())
        self.assertEqual(len(extras), 2*(c.num_hidden_layers-1))
        self.assertTrue(all("depth_gate" in key for key in extras))
        self.assertEqual(sum(p.numel() for p in model.parameters()) -
                         sum(p.numel() for p in base.parameters()), 2*6*5)
        with torch.no_grad():
            for layer in model.layers[1:]:
                layer.attention.depth_gate_bias.fill_(-1000)
            ids = torch.arange(16).reshape(2, 8)
            torch.testing.assert_close(model(ids).logits, base(ids).logits, rtol=1e-6, atol=1e-6)

    def test_routing_causality_and_adamw_gate_updates(self):
        torch.manual_seed(42)
        model = HeadGatedDepthDecoder(config())
        ids = torch.arange(16).reshape(2, 8)
        audit = RouteCollector()
        logits = model(ids, route_collector=audit).logits
        torch.testing.assert_close(logits, model(ids).logits, rtol=0, atol=0)
        changed = ids.clone()
        changed[:, 4:] += 20
        torch.testing.assert_close(logits[:, :4], model(changed).logits[:, :4], rtol=1e-5, atol=1e-6)
        for block in range(3):
            for head in range(6):
                dest = f"block_{block}.attn.q{head}"
                g = [r for r in audit.rows if r["destination"] == dest and
                     r["kind"] == "depth_gate_head" and r["source"] == "depth_path"]
                self.assertEqual(len(g), 1)
                self.assertAlmostEqual(g[0]["mean"], GATE_INIT if block else 0, places=6)
                w = [r for r in audit.rows if r["destination"] == dest and r["kind"] == "depth_kv_head"]
                self.assertEqual(len(w), block+1)
                self.assertAlmostEqual(sum(r["mean"] for r in w), 1, places=6)
        opt = torch.optim.AdamW(
            [{"params": [p for p in model.parameters() if p.ndim >= 2], "weight_decay": .1},
             {"params": [p for p in model.parameters() if p.ndim < 2], "weight_decay": 0.}],
            lr=.001, betas=(.9, .95))
        before = {n: p.detach().clone() for n,p in model.named_parameters() if "depth_gate" in n}
        loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1,89), ids[:, 1:].reshape(-1))
        loss.backward()
        for n, p in model.named_parameters():
            self.assertIsNotNone(p.grad, n)
            self.assertTrue(torch.isfinite(p.grad).all(), n)
            if n in before:
                self.assertGreater(p.grad.abs().max().item(), 0., n)
        opt.step()
        for n, p in model.named_parameters():
            if n in before:
                self.assertFalse(torch.equal(before[n], p), n)
        clone = HeadGatedDepthDecoder(config())
        clone.load_state_dict(model.state_dict())
        torch.testing.assert_close(clone(ids).logits, model(ids).logits, rtol=0, atol=0)

    def test_full_size_parameter_count(self):
        cfg = SimpleNamespace(vocab_size=50304,hidden_size=384,num_hidden_layers=6,
                              num_attention_heads=6,num_key_value_heads=2,intermediate_size=1024,
                              max_position_embeddings=1024)
        model = HeadGatedDepthDecoder(cfg)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 28770846)
        self.assertEqual(sum(p.numel() for n,p in model.named_parameters()
                             if "depth_gate" in n), 1950)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
