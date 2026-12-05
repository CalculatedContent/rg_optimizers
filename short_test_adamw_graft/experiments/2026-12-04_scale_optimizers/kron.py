"""CPU/float32 implementation of the PSGD-Kron direction in modded-nanoGPT PR 316.

Source: records/track_3_optimization/results/20260527_psgd/train_psgd.py,
git blob 5a2461780f4d876e3a648eb428ae36ad6b985b0e. The single algorithmic
change is the initial factor scale. Each starts at (mean(|g|^4))^(-1/16)
on the first nonzero gradient, with no absolute floor. Multiplying the gradient
history by a positive a then rescales both factors by a^(-1/4) and preserves
the preconditioned direction, given the same random probes. The caller applies the
same Hyperball retraction as the other Shakespeare arms. Use a distinct
kron_seed per matrix to isolate the Gaussian probes from data/model RNGs.
"""
import torch


def _psd_spectral_norm(matrix):
    """Upstream 1.5-step power approximation for a positive semidefinite Gram."""
    scale = matrix.abs().amax()
    if scale == 0:
        return scale
    scaled = matrix / scale
    column = scaled.square().sum(0).argmax()
    vector = scaled @ scaled[:, column]
    return scale * torch.linalg.vector_norm(scaled @ (vector / torch.linalg.vector_norm(vector)))


def _update_factor(factor, signal_gram, probe_gram, rate):
    denom = _psd_spectral_norm(signal_gram + probe_gram)
    if not torch.isfinite(denom) or denom <= 0:
        raise FloatingPointError("Invalid PSGD whitening factor normalization")
    correction = (rate / denom) * torch.triu(signal_gram - probe_gram)
    factor.sub_(correction @ factor)


@torch.no_grad()
def kron_direction(gradient, state, *, beta=0.95, precond_lr=1.0):
    """Return the preconditioned first moment and update this matrix's state in place.

    Provide state['kron_seed'] once. The step counter, EMA, triangular factors,
    and private probe RNG state are serializable with optimizer.state_dict().
    Both full triangular factors are updated at every step.
    """
    if gradient.layout != torch.strided or gradient.device.type != "cpu" or gradient.ndim != 2:
        raise ValueError("This CPU PSGD run requires dense matrix gradients")
    grad = gradient.float()
    generator = torch.Generator(device="cpu")
    if "kron_step" not in state:
        rows, cols = grad.shape
        peak = grad.abs().amax()
        if peak == 0:
            return torch.zeros_like(grad)
        if not torch.isfinite(peak):
            raise FloatingPointError("Non-finite initial gradient in PSGD")
        # Separating peak keeps the fourth moment representable for tiny or large g.
        relative_fourth_moment = (grad / peak).pow(4).mean()
        scale = peak.pow(-0.25) * relative_fourth_moment.pow(-1/16)
        state["kron_left"] = torch.eye(rows, dtype=grad.dtype) * scale
        state["kron_right"] = torch.eye(cols, dtype=grad.dtype) * scale
        state["kron_momentum"] = torch.zeros_like(grad)
        state["kron_step"] = 0
        generator.manual_seed(int(state.get("kron_seed", 0)))
    else:
        # PyTorch may cast optimizer-state tensors to the parameter dtype upon load.
        generator.set_state(state["kron_rng"].to(dtype=torch.uint8, device="cpu"))
    state["kron_step"] += 1
    moment = state["kron_momentum"].lerp_(grad, 1 - beta)
    update = moment / (1 - beta ** state["kron_step"])

    probe = torch.randn(update.shape, generator=generator, dtype=update.dtype)
    noise = torch.randn(update.shape, generator=generator, dtype=update.dtype)
    state["kron_rng"] = generator.get_state()

    left, right = state["kron_left"], state["kron_right"]
    balance = (right.abs().amax() / left.abs().amax()).sqrt()
    left.mul_(balance)
    right.div_(balance)
    perturbed = update + (torch.finfo(update.dtype).eps * update.abs()) * noise
    signal = left @ perturbed @ right.T
    inverse_probe = torch.linalg.solve_triangular(left.T, probe, upper=False)
    inverse_probe = torch.linalg.solve_triangular(right, inverse_probe, upper=True, left=False)
    _update_factor(left, signal @ signal.T, inverse_probe @ inverse_probe.T, precond_lr)
    _update_factor(right, signal.T @ signal, inverse_probe.T @ inverse_probe, precond_lr)
    return (left.T @ left) @ update @ (right.T @ right)
