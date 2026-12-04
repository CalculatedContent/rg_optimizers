"""Check the FP32 matrix update against a scalar polynomial on singular values."""
import unittest
import torch
from muon import muon_direction


class MuonReferenceTest(unittest.TestCase):
    def test_multiple_steps_match_singular_value_reference(self):
        for shape in ((4, 7), (7, 4), (6, 6)):
            with self.subTest(shape=shape):
                rng = torch.Generator().manual_seed(1340)
                momentum = torch.zeros(shape, dtype=torch.float64)
                state = {}
                for _ in range(3):
                    grad = torch.randn(shape, generator=rng)
                    before = grad.clone()
                    observed = muon_direction(grad, state)
                    self.assertTrue(torch.equal(grad, before))

                    momentum = 0.95 * momentum + 0.05 * grad.double()
                    direction = 0.05 * grad.double() + 0.95 * momentum
                    u, s, vh = torch.linalg.svd(direction, full_matrices=False)
                    s = s / torch.linalg.vector_norm(s)
                    for _ in range(5):
                        s = 3.4445 * s - 4.7750 * s**3 + 2.0315 * s**5
                    torch.testing.assert_close(observed.double(), (u * s) @ vh,
                                               rtol=7e-5, atol=7e-6)

    def test_rescaling_and_zero(self):
        rng = torch.Generator().manual_seed(1344)
        reference, rescaled = {}, {}
        for _ in range(4):
            grad = torch.randn((5, 4), generator=rng)
            torch.testing.assert_close(muon_direction(grad, reference),
                                       muon_direction(64 * grad, rescaled), rtol=1e-5, atol=1e-6)
        zeros = torch.zeros(10, 3)
        self.assertTrue(torch.equal(muon_direction(zeros, {}), zeros))


if __name__ == "__main__":
    unittest.main()
