"""CPU regression checks for parameter-free K/V depth mixing."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from model import Decoder
from depth_attention import DepthDecoder
from depth_attention.mix import mix_values
from routing_diagnostics import RouteCollector


def config(layers=3):
    return SimpleNamespace(vocab_size=89, hidden_size=24, num_hidden_layers=layers,
                           num_attention_heads=6, num_key_value_heads=2,
                           intermediate_size=48, max_position_embeddings=16)


class DepthTests(unittest.TestCase):
    def test_formula(self):
        torch.manual_seed(3)
        q = torch.randn(1, 6, 4, 8)
        k, v, old_k, old_v = [torch.randn(1, 2, 4, 8, requires_grad=True) for _ in range(4)]
        z, a = mix_values(q, k, v, [(old_k, old_v)])
        qg = q.reshape(1, 2, 3, 4, 8).mean(2)
        logits = torch.stack([(qg * x).sum(-1) / 8**0.5 for x in (old_k,k)], dim=-1)
        expected = logits.softmax(-1)
        torch.testing.assert_close(a, expected)
        torch.testing.assert_close(z, expected[...,0,None]*old_v + expected[...,1,None]*v)
        torch.testing.assert_close(a.sum(-1), torch.ones_like(a[...,0]))
        z.square().sum().backward()
        for x in (old_k,old_v,k,v):
            self.assertGreater(x.grad.abs().max().item(), 0)
        same, one = mix_values(q,k,v,[])
        self.assertIs(same,v)
        torch.testing.assert_close(one, torch.ones_like(one))

    def test_identical_backbone_causality_routing_and_gradients(self):
        torch.manual_seed(42)
        baseline = Decoder(config())
        torch.manual_seed(42)
        model = DepthDecoder(config())
        self.assertEqual(list(baseline.state_dict()), list(model.state_dict()))
        for name, value in baseline.state_dict().items():
            torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)
        self.assertEqual(sum(p.numel() for p in baseline.parameters()), sum(p.numel() for p in model.parameters()))
        ids = torch.arange(16).reshape(2,8)
        audit = RouteCollector()
        logits = model(ids, route_collector=audit).logits
        torch.testing.assert_close(logits, model(ids).logits, rtol=0, atol=0)
        changed = ids.clone()
        changed[:,4:] += 20
        torch.testing.assert_close(logits[:,:4], model(changed).logits[:,:4])
        torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,89), ids[:,1:].reshape(-1)).backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad,name)
            self.assertTrue(torch.isfinite(p.grad).all(),name)
        rows = [r for r in audit.rows if r["kind"] == "depth_kv"]
        self.assertEqual(len(rows), 6)
        self.assertAlmostEqual(sum(r["mean"] for r in rows if r["destination"]=="block_2.attn"),1, places=6)
        self.assertTrue(any(r["kind"]=="depth_kv_head" for r in audit.rows))
        self.assertTrue(any(r["kind"]=="depth" for r in audit.rows))

    def test_one_layer_exact_baseline(self):
        torch.manual_seed(42)
        baseline = Decoder(config(1))
        torch.manual_seed(42)
        model = DepthDecoder(config(1))
        ids = torch.arange(8).reshape(1,8)
        torch.testing.assert_close(baseline(ids).logits, model(ids).logits, rtol=0, atol=0)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
