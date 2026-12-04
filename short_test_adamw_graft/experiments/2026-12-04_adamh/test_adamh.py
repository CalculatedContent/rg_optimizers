"""Exercise normalized Adam directions, ordinary Adam, and checkpoint resumption."""

import copy
import unittest

import torch

from adamh import AdamH


class AdamHTest(unittest.TestCase):
    def test_reference_trajectory_and_resume(self):
        dtype = torch.float64
        w0 = torch.tensor([[1., 2.], [-0.5, 0.75]], dtype=dtype)
        w = torch.nn.Parameter(w0.clone())
        v = torch.nn.Parameter(torch.tensor([0.3, 1.1], dtype=dtype))
        v_ref = torch.nn.Parameter(v.detach().clone())
        beta1, beta2 = 0.8, 0.9
        eps = 1e-5

        def optimizer(matrix, vector):
            return AdamH([dict(params=[matrix], hyperball=True),
                          dict(params=[vector], hyperball=False)],
                         lr=0.002, relative_lr_ratio=3.0,
                         betas=(beta1, beta2), eps=eps)

        opt = optimizer(w, v)
        adam = torch.optim.Adam([v_ref], lr=0.002, betas=(beta1, beta2), eps=eps)
        w_ref = w0.clone()
        radius = w0.norm()
        m = torch.zeros_like(w)
        s = torch.zeros_like(w)
        rng = torch.Generator().manual_seed(1337)
        for t in range(1, 8):
            if t == 4:
                w_new = torch.nn.Parameter(w.detach().clone())
                v_new = torch.nn.Parameter(v.detach().clone())
                restored = optimizer(w_new, v_new)
                restored.load_state_dict(copy.deepcopy(opt.state_dict()))
                w, v, opt = w_new, v_new, restored
            scheduled = 0.002 / t
            for group in opt.param_groups + adam.param_groups:
                group["lr"] = scheduled
            w.grad = torch.randn(w.shape, dtype=dtype, generator=rng)
            v.grad = torch.randn(v.shape, dtype=dtype, generator=rng)
            v_ref.grad = v.grad.clone()
            m = beta1 * m + (1 - beta1) * w.grad
            s = beta2 * s + (1 - beta2) * w.grad.square()
            d = (m / (1 - beta1 ** t)) / ((s / (1 - beta2 ** t)).sqrt() + eps)
            trial = w_ref - (3 * scheduled) * radius * d / d.norm()
            w_ref = trial / trial.norm() * radius
            opt.step()
            adam.step()
            torch.testing.assert_close(v, v_ref, atol=1e-14, rtol=1e-14)
            torch.testing.assert_close(w, w_ref, atol=1e-14, rtol=1e-14)
            torch.testing.assert_close(w.norm(), radius, atol=1e-14, rtol=1e-14)

    def test_zero_grad_and_zero_radius(self):
        w = torch.nn.Parameter(torch.eye(2))
        z = torch.nn.Parameter(torch.zeros(2, 2))
        opt = AdamH([dict(params=[w, z], hyperball=True)], lr=0.01)
        w.grad, z.grad = torch.zeros_like(w), torch.ones_like(z)
        opt.step()
        torch.testing.assert_close(w, torch.eye(2))
        torch.testing.assert_close(z, torch.zeros(2, 2))


if __name__ == "__main__":
    unittest.main()
