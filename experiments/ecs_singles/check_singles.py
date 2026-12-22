"""Small deterministic checks independent of the image datasets."""
import numpy as np
from scipy.linalg import expm
from scipy.special import log_softmax

from singles import Basis, Singles, replace
from train import forward


def check():
    rng = np.random.default_rng(49)
    p = [rng.normal(scale=0.4, size=d) for d in ((7, 11), 7, (7, 7), 7, (3, 7), 3)]
    x, y = rng.normal(size=(61, 11)), rng.integers(3, size=61)
    for i in (0, 2):
        basis = Basis.decompose(p[i])
        k = 3
        op = Singles(basis, k, p, i, (x, y))
        K = np.zeros((7, 7))
        K[k:, :k] = rng.normal(size=(7-k, k))
        K -= K.T.copy()

        def loss(eps):
            C = expm(eps * K)[:, :k]
            logits = forward(replace(p, i, basis.projected(C)), x)[2]
            return -log_softmax(logits, axis=1)[np.arange(len(y)), y].mean()

        h = 1e-6
        slope = (loss(h) - loss(-h)) / (2*h)
        np.testing.assert_allclose(slope, 2 * np.sum(op.block * K[k:, :k]), atol=2e-9)
        np.testing.assert_allclose(basis.projected(op.solve("ccc", 0)),
                                   basis.A[:, :k] @ basis.Vt[:k], atol=1e-12)
        C = op.solve("ccc", .2)
        d, z, angles = op.verify(C, .2, p, i, (x, y))
        assert d["bulk_occupation"] > 0 and np.isclose((C**2).sum(), k)
        a, b = op.solve("first", h), op.solve("ccc", h)
        np.testing.assert_allclose(a @ a.T, b @ b.T, atol=1e-12)
        print("FC", i//2+1, "rotation derivative", slope, "checks passed")


if __name__ == "__main__":
    check()
