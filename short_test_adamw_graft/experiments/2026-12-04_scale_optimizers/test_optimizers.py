"""Test matched auxiliary Adam, fixed radii, RNG isolation and checkpoint continuation."""
import copy
import unittest

import torch
from optimizers import AUX_BETAS, AUX_EPS, AUX_LR, make_optimizer, hyperball_step


class OptimizerTests(unittest.TestCase):
    def test_training_and_resume(self):
        torch.set_num_threads(1)
        for arm in ('muonh', 'kronh'):
            with self.subTest(arm=arm):
                self.check_arm(arm)

    def check_arm(self, arm):
        local = torch.Generator().manual_seed(1340)
        origin = torch.randn((5, 9), generator=local)
        initial_v = torch.randn(3, generator=local)
        w = torch.nn.Parameter(origin.clone())
        v = torch.nn.Parameter(initial_v.clone())
        v_ref = torch.nn.Parameter(initial_v.clone())
        aux = torch.optim.Adam([v_ref], lr=AUX_LR, betas=AUX_BETAS, eps=AUX_EPS, foreach=False, fused=False)
        opt, _ = make_optimizer(arm, {'proj':w}, [v], seed=1340)
        global_rng = torch.get_rng_state().clone()
        restored = None
        for step in range(8):
            if step == 4:
                w2, v2 = (torch.nn.Parameter(p.detach().clone()) for p in (w,v))
                restored, _ = make_optimizer(arm, {'proj':w2}, [v2], seed=1340)
                restored.load_state_dict(copy.deepcopy(opt.state_dict()))
            g = torch.randn(origin.shape, generator=local)
            g_aux = torch.randn(initial_v.shape, generator=local)
            w.grad, v.grad, v_ref.grad = g.clone(), g_aux.clone(), g_aux.clone()
            opt.step()
            aux.step()
            torch.testing.assert_close(v, v_ref, rtol=1e-6, atol=1e-7)
            torch.testing.assert_close(w.norm(), origin.norm(), rtol=2e-6, atol=1e-7)
            if restored is not None:
                w2.grad, v2.grad = g.clone(), g_aux.clone()
                restored.step()
                assert torch.equal(w2, w) and torch.equal(v2, v)
        assert torch.equal(global_rng, torch.get_rng_state())

    def test_positive_rescaling_over_multiple_updates(self):
        torch.set_num_threads(1)
        for arm in ("muonh", "kronh"):
            rng = torch.Generator().manual_seed(199)
            c = 3.0
            w = torch.nn.Parameter(torch.randn((8, 11), generator=rng))
            scaled = torch.nn.Parameter(w.detach().clone() * c)
            opt, _ = make_optimizer(arm, {"w": w}, [], seed=1340)
            opt2, _ = make_optimizer(arm, {"w": scaled}, [], seed=1340)
            for _ in range(9):
                grad = torch.randn(w.shape, generator=rng)
                w.grad, scaled.grad = grad, grad/c
                opt.step()
                opt2.step()
                torch.testing.assert_close(scaled, c*w, rtol=3e-5, atol=2e-6)

    def test_radial_rescaling(self):
        rng = torch.Generator().manual_seed(44)
        weights = torch.randn((5,9), generator=rng)
        direction = torch.randn((5,9), generator=rng)
        scaled = 7.0 * weights
        hyperball_step(weights, direction, weights.norm(), .00630)
        hyperball_step(scaled, direction/7.0, scaled.norm(), .00630)
        torch.testing.assert_close(scaled, 7*weights, rtol=1e-6, atol=1e-6)


if __name__ == '__main__':
    unittest.main()
