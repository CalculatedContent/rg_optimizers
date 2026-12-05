"""The FP32 Muon direction used by the Tiny Shakespeare Hyperball comparison.

References: Keller Jordan et al., https://github.com/KellerJordan/Muon
and Wen et al., https://arxiv.org/abs/2606.16899 (Algorithm 1).
"""
import torch


@torch.no_grad()
def muon_direction(gradient, state):
    """Update a matrix's Nesterov momentum and return its Muon direction.

    The caller Frobenius-normalizes this result in the Hyperball update. The
    rectangular shape multiplier used by unconstrained Muon cancels there.
    """
    if gradient.ndim != 2:
        raise ValueError("MuonH requires a two-dimensional projection weight")

    grad = gradient.float()
    if "momentum_buffer" not in state:
        state["momentum_buffer"] = torch.zeros_like(grad)
    momentum = state["momentum_buffer"]
    momentum.lerp_(grad, 0.05)
    lookahead = torch.lerp(grad, momentum, 0.95)

    # Work on the smaller Gram matrix in the five quintic Newton–Schulz steps.
    tall = lookahead.shape[0] > lookahead.shape[1]
    x = lookahead.T if tall else lookahead
    norm = torch.linalg.vector_norm(x)
    # Keep zero updates at zero while preserving positive rescaling symmetry.
    x = x / torch.where(norm == 0, torch.ones_like(norm), norm)
    for _ in range(5):
        gram = x @ x.T
        polynomial = 2.0315 * (gram @ gram) - 4.7750 * gram
        x = 3.4445 * x + polynomial @ x
    return x.T if tall else x
