"""Fixed-field, right-projector singles in the thin singular basis."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, expm, solve, svd

from train import backward


def replace(p, i, weight):
    q = list(p)
    q[i] = weight
    return q


@dataclass
class Basis:
    A: np.ndarray
    s: np.ndarray
    Vt: np.ndarray

    @classmethod
    def decompose(cls, W):
        u, s, vt = svd(W, full_matrices=False)
        return cls(u * s, s, vt)

    def factors(self, C):
        return self.A @ C, C.T @ self.Vt

    def projected(self, C):
        L, R = self.factors(C)
        return L @ R

    def gradient(self, p, i, C, calibration):
        """Derivative w.r.t. symmetric P for W(P)=A P Vt at P=C C^T."""
        q = replace(p, i, self.projected(C))
        G = backward(q, *calibration)[i]
        D = self.A.T @ G @ self.Vt.T
        return (D + D.T) * 0.5


class Singles:
    """One loss derivative at the rank-k reference, held fixed for every eta."""
    def __init__(self, basis, k, p, i, calibration):
        self.basis, self.k = basis, k
        self.ref = np.eye(len(basis.s), k)
        self.d = -basis.s / basis.s[0]
        self.gap = self.d[k:, None] - self.d[None, :k]
        if np.min(self.gap) <= 0:
            raise ValueError("The cutoff splits a degenerate subspace")
        # The derivative with respect to a skew rotation is 2 H_BT.
        self.block = basis.gradient(p, i, self.ref, calibration)[k:, :k]
        self.scale = float(np.linalg.norm(self.block, 2))
        self.B = self.block / (self.scale or 1.0)

    def field(self, eta):
        F = np.diag(self.d)
        F[self.k:, :self.k] = eta * self.B
        F[:self.k, self.k:] = eta * self.B.T
        return F

    def solve(self, method, eta):
        if eta == 0 or self.scale == 0:
            return self.ref
        if method == "first":
            # Drop only the quadratic term in the graph equation.
            z = -eta * self.B / self.gap
            return np.linalg.qr(np.vstack((np.eye(self.k), z)), mode="reduced")[0]
        if method != "ccc":
            raise ValueError(method)
        return eigh(self.field(eta), driver="evd")[1][:, :self.k]

    def verify(self, C, eta, p, i, calibration):
        """Recover both graph amplitudes and an equivalent exponential rotation."""
        k = self.k
        z = solve(C[:k].T, C[k:].T).T
        B = eta * self.B
        riccati = B + self.gap * z - z @ (B.T @ z)
        u, t, vt = svd(z, full_matrices=False)
        angles = np.arctan(t)
        K = np.zeros((len(C), len(C)))
        K[k:, :k] = (u * angles) @ vt
        K[:k, k:] = -K[k:, :k].T
        X = expm(K)[:, :k]
        P = C @ C.T
        H = self.basis.gradient(p, i, C, calibration)
        diagnostics = dict(
            eta=eta, coupling_norm=self.scale, min_gap=float(self.gap.min()),
            riccati_norm=float(np.linalg.norm(riccati)),
            exponential_error=float(np.linalg.norm(P - X @ X.T)),
            orthogonality_error=float(np.linalg.norm(C.T @ C - np.eye(k))),
            max_angle_deg=float(np.degrees(angles.max())),
            bulk_occupation=float(np.trace(P[k:, k:])),
            reference_gradient=float(2 * np.linalg.norm(self.block)),
            final_gradient=float(2 * np.linalg.norm(H @ C - P @ H @ C)))
        for key in ("riccati_norm", "exponential_error", "orthogonality_error"):
            if not diagnostics[key] < 1e-8:
                raise ArithmeticError((key, diagnostics[key]))
        return diagnostics, z, K[k:, :k]
