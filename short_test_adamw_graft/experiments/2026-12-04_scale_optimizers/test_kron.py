"""Check the homogeneous initialization, the whitening direction and checkpoint replay."""
import copy
import unittest

import torch
from kron import kron_direction


def reference_whitening_direction(grad, rng, state, step):
    """Independent float64 implementation using dense inverses and direct moment."""
    grad = grad.double()
    if not state:
        scale = grad.pow(4).mean().pow(-1 / 16)
        state.update(left=scale * torch.eye(grad.shape[0], dtype=grad.dtype),
                     right=scale * torch.eye(grad.shape[1], dtype=grad.dtype),
                     velocity=torch.zeros_like(grad))
    state["velocity"] = 0.95 * state["velocity"] + 0.05 * grad
    moment = state["velocity"] / (1 - 0.95 ** step)
    probe, noise = (torch.randn(grad.shape, generator=rng, dtype=torch.float32).double()
                    for _ in range(2))
    balance = (state["right"].abs().max() / state["left"].abs().max()).sqrt()
    left = state["left"] * balance
    right = state["right"] / balance
    signal = left @ (moment + torch.finfo(torch.float32).eps * moment.abs() * noise) @ right.T
    inverse_probe = torch.linalg.inv(left.T) @ probe @ torch.linalg.inv(right)
    for label, factor, data, random_sample in (
        ("left", left, signal, inverse_probe),
        ("right", right, signal.T, inverse_probe.T),
    ):
        data_gram = data @ data.T
        noise_gram = random_sample @ random_sample.T
        gram = data_gram + noise_gram
        strongest = gram[:, torch.linalg.vector_norm(gram, dim=0).argmax()]
        power_vector = gram @ strongest
        denominator = torch.linalg.vector_norm(gram @ power_vector) / power_vector.norm()
        state[label] = factor - ((data_gram - noise_gram).triu() / denominator) @ factor
    left, right = state["left"], state["right"]
    return left.T @ left @ moment @ right.T @ right


class KronTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_matches_dense_reference(self):
        for shape in ((7, 4), (4, 7)):
            with self.subTest(shape=shape):
                state, reference = {"kron_seed": 77}, {}
                rng = torch.Generator().manual_seed(77)
                data = torch.Generator().manual_seed(13)
                for step in range(1, 10):
                    grad = torch.randn(shape, generator=data) * 0.003
                    expected = reference_whitening_direction(grad, rng, reference, step)
                    actual = kron_direction(grad, state)
                    torch.testing.assert_close(actual.double(), expected, atol=1e-5, rtol=3e-5)

    def test_rescales_after_initial_zeros_and_replays(self):
        shape = (6, 11)
        for a in (1 / 8, 3.0):
            with self.subTest(a=a):
                data = torch.Generator().manual_seed(717)
                base, rescaled = {"kron_seed": 31}, {"kron_seed": 31}
                param = torch.nn.Parameter(torch.zeros(shape))
                checkpoint_opt = torch.optim.SGD([param], lr=1.0)
                replay = None
                for i in range(18):
                    grad = torch.randn(shape, generator=data) * 0.019
                    if i in (0, 1, 12):
                        grad.zero_()
                    expected = kron_direction(grad, base)
                    observed = kron_direction(a * grad, rescaled)
                    if i < 2:
                        self.assertEqual(base, {"kron_seed": 31})
                        self.assertEqual(rescaled, {"kron_seed": 31})
                        self.assertTrue(torch.equal(expected, grad))
                        self.assertTrue(torch.equal(observed, grad))
                        continue
                    torch.testing.assert_close(observed, expected, atol=1e-5, rtol=3e-5)
                    for key in ("kron_left", "kron_right"):
                        torch.testing.assert_close(rescaled[key], a ** -0.25 * base[key],
                                                   atol=1e-5, rtol=3e-5)
                    if replay is not None:
                        self.assertTrue(torch.equal(observed, kron_direction(a * grad, replay)))
                    if i == 6:
                        checkpoint_opt.state[param] = rescaled
                        checkpoint_opt.load_state_dict(copy.deepcopy(checkpoint_opt.state_dict()))
                        replay = checkpoint_opt.state[param]

    def test_extreme_initial_magnitudes(self):
        grad = torch.tensor([[1.0, 0.5, 0.25], [-0.5, 0.25, -1.0]])
        expected = kron_direction(grad, {"kron_seed": 31})
        for scale in (1e-25, 1e25):
            observed = kron_direction(scale * grad, {"kron_seed": 31})
            torch.testing.assert_close(observed, expected, atol=1e-5, rtol=3e-5)


if __name__ == "__main__":
    unittest.main()
