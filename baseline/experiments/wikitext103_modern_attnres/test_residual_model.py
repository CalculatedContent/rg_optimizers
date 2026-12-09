import unittest
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from model import Decoder
from residual_model import GatedResidual, build_decoder


def small_config():
    return SimpleNamespace(vocab_size=89, hidden_size=32, num_attention_heads=4,
                           num_key_value_heads=2, intermediate_size=64,
                           num_hidden_layers=2, max_position_embeddings=16)


class Audit:
    def __init__(self):
        self.routes = {}

    def record(self, kind, destination, source_labels, weights, source_axis=-1):
        assert len(source_labels) == weights.shape[source_axis]
        self.routes[kind, destination] = weights


class ResidualTests(unittest.TestCase):
    def test_matched_init_causality_and_gradients(self):
        c = small_config()
        ids = torch.arange(12).reshape(2, 6)
        torch.manual_seed(42)
        baseline = Decoder(c)
        for mode in ("full", "gated", "hybrid"):
            with self.subTest(mode=mode):
                torch.manual_seed(42)
                model = build_decoder(c, mode)
                common = set(baseline.state_dict()) & set(model.state_dict())
                for name in common:
                    torch.testing.assert_close(model.state_dict()[name], baseline.state_dict()[name],
                                               rtol=0, atol=0)
                audit = Audit()
                logits = model(ids, route_collector=audit).logits
                if mode == "full":
                    torch.testing.assert_close(logits, baseline(ids).logits, rtol=0, atol=0)
                    self.assertEqual(set(model.state_dict()), set(baseline.state_dict()))
                changed = ids.clone()
                changed[:, 3:] += 12
                torch.testing.assert_close(logits[:, :3], model(changed).logits[:, :3])
                F.cross_entropy(logits[:, :-1].reshape(-1, c.vocab_size), ids[:, 1:].flatten()).backward()
                for name, parameter in model.named_parameters():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(parameter.grad.isfinite().all(), name)
                if mode != "full":
                    for path in ("down", "up", "inject"):
                        gradient = getattr(model.layers[0].attn_route, path).weight.grad
                        self.assertGreater(gradient.abs().max().item(), 0)
                if mode == "hybrid":
                    self.assertGreater(model.layers[1].attn_mix.query.grad.abs().max().item(), 0)
                self.assertEqual(("depth", "final") in audit.routes, mode != "gated")
                self.assertEqual(("read", "final") in audit.routes, mode != "full")
                self.assertNotIn(("write", "final"), audit.routes)
                for (kind, _), weights in audit.routes.items():
                    if kind == "depth":
                        torch.testing.assert_close(weights.sum(-1), torch.ones_like(weights[..., 0]))
                    else:
                        self.assertTrue((weights > 0).all())
                        self.assertTrue((weights < (2 if kind == "write" else 1)).all())

    def test_gated_read_write_and_directional_derivative(self):
        torch.manual_seed(3)
        route = GatedResidual(8, 4, 3)
        state = torch.randn(2, 3, 4, 8, requires_grad=True)
        update = torch.randn(2, 3, 8)
        tangent = torch.randn_like(state)
        def score(x):
            read, write = route(x, "test", None)
            return read.square().sum() + (x + write.unsqueeze(-1) * update.unsqueeze(-2)).square().sum()
        actual, = torch.autograd.grad(score(state), state)
        delta = 0.005
        numerical = (score(state + delta * tangent) - score(state - delta * tangent)) / (2 * delta)
        torch.testing.assert_close((actual * tangent).sum(), numerical, rtol=1e-3, atol=1e-2)
        with torch.no_grad():
            route.up.weight.zero_()
            route.inject.weight.zero_()
            read, write = route(state, "test", None)
            normalized = state / (state.square().mean(-1, keepdim=True) + 1e-6).sqrt()
            torch.testing.assert_close(read, 0.5 * normalized.mean(-2))
            torch.testing.assert_close(write, torch.ones_like(write))


if __name__ == "__main__":
    unittest.main()
