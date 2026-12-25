"""Paired prefix truncation on the same 4,096 scored tokens. No model updates."""
import hashlib
import math
import re

import numpy as np

# Indices are zero-based within raw[0:257]. Every right endpoint is exclusive.
GEOMETRY = {
    "windows": 64, "raw_tokens": 257, "drop": 128, "bos_inserted": False,
    "full_inputs": [0, 256], "short_inputs": [128, 256], "labels": [193, 257],
    "full_logit_rows": [192, 256], "short_logit_rows": [64, 128],
    "full_context_tokens": [193, 256], "short_context_tokens": [65, 128],
    "score_per_window": 64, "units": "natural log", "position_ids": "restart at zero",
}


def _require(ok, label):
    if not ok:
        raise ValueError("Context audit failed: " + label)


def _hash(ids):
    return hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes(order="C")).hexdigest()


def _close(x, y):
    return math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-10)


def _vector(values, label, signed=False):
    _require(len(values) == 64 and all(math.isfinite(v) and (signed or v >= 0)
                                       for v in values), label)


def _audit_score(score):
    _require(score["targets"] == 16384, "preflight targets")
    starts = score["window_starts"]
    _require(len(starts) == 64 and all(type(i) is int and i >= 0 for i in starts)
             and all(b-a >= 257 for a,b in zip(starts, starts[1:])), "window starts")
    _vector(score["nll"], "preflight sums")
    loss = math.fsum(score["nll"]) / 16384
    _require(_close(loss, score["loss"]) and _close(math.exp(loss), score["ppl"]),
             "preflight mean or perplexity")


def validate_context(paired, score):
    """Recompute the estimate from the saved sums and audit its link to preflight."""
    _audit_score(score)
    p = paired
    _require(p["geometry"] == GEOMETRY and p["targets"] == 4096, "geometry")
    _require(p["window_starts"] == score["window_starts"], "sample differs")
    for key in ("full_input_sha", "short_input_sha", "labels_sha",
                "score_target_sha", "score_labels_sha"):
        _require(re.fullmatch(r"[0-9a-f]{64}", p[key]), key)
    _require(p["score_target_sha"] == score["target_sha"] and
             p["score_labels_sha"] == score["labels_sha"], "preflight digests")
    _require(p["full_input_sha"] != p["short_input_sha"], "input digests identical")
    for key in ("full_nll", "short_nll", "score_window_nll", "window_gain_nats"):
        _vector(p[key], key, signed=key == "window_gain_nats")
    gains = []
    for i, (full, short) in enumerate(zip(p["full_nll"], p["short_nll"])):
        total = p["score_window_nll"][i]
        _require(math.isclose(total, score["nll"][i], rel_tol=1e-6, abs_tol=1e-5),
                 f"preflight NLL differs in window {i}")
        _require(full <= total + 1e-9, "suffix exceeds full window")
        gains.append((short-full)/64)
        _require(_close(gains[-1], p["window_gain_nats"][i]), "window gain")
    gain = math.fsum(gains)/64
    _require(_close(gain,p["gain_nats"]), "mean gain")
    _require(p["improved_windows"] == sum(v > 0 for v in gains), "improved count")
    _require(_close(math.fsum(p["full_nll"])/4096,p["full_loss"]) and
             _close(math.fsum(p["short_nll"])/4096,p["short_loss"]), "loss")
    return gain


def paired_context(model, tok, text, score):
    """Drop 128 input tokens, then score the same final 64 next-token labels."""
    import torch
    _audit_score(score)
    ids = np.asarray(tok.encode(text, add_special_tokens=False), dtype="<i8")
    starts = np.linspace(0, len(ids)-257, 64, dtype=int)
    _require(starts.tolist() == score["window_starts"], "preflight spacing")
    raw = np.stack([ids[i:i+257] for i in starts])
    _require(raw.shape == (64,257) and _hash(raw) == score["target_sha"] and
             _hash(raw[:,1:]) == score["labels_sha"], "preflight input or label mismatch")
    full_x, short_x, labels = raw[:,:256], raw[:,128:256], raw[:,193:257]
    _require(np.array_equal(raw[:,128:][:,65:],labels), "paired label alignment")
    _require(not model.training, "model must be in evaluation mode")
    device = next(model.parameters()).device
    old_threads = torch.get_num_threads()
    full, short, totals = [], [], []

    def token_losses(inputs, targets):
        x = torch.from_numpy(inputs).to(device)
        logits = model(input_ids=x.unsqueeze(0), use_cache=False).logits[0]
        _require(logits.ndim == 2 and logits.shape[0] == len(inputs), "logit dimensions")
        y = torch.from_numpy(targets).to(logits.device)
        return torch.nn.functional.cross_entropy(
            logits[-len(targets):].float(), y, reduction="none").double()

    try:
        torch.set_num_threads(3)
        with torch.inference_mode():
            for i in range(64):
                losses = token_losses(full_x[i], raw[i,1:])
                totals.append(float(losses.sum()))
                _require(math.isclose(totals[-1], score["nll"][i], rel_tol=1e-6, abs_tol=1e-5),
                         f"replayed preflight differs in window {i}")
                full.append(float(losses[-64:].sum()))
                short.append(float(token_losses(short_x[i], labels[i]).sum()))
    finally:
        torch.set_num_threads(old_threads)
    gains = [(b-a)/64 for a,b in zip(full, short)]
    p = dict(geometry=dict(GEOMETRY), targets=4096, window_starts=starts.tolist(),
             score_target_sha=_hash(raw), score_labels_sha=_hash(raw[:,1:]),
             full_input_sha=_hash(full_x), short_input_sha=_hash(short_x),
             labels_sha=_hash(labels), score_window_nll=totals, full_nll=full, short_nll=short,
             full_loss=math.fsum(full)/4096, short_loss=math.fsum(short)/4096,
             window_gain_nats=gains, gain_nats=math.fsum(gains)/64,
             improved_windows=sum(v > 0 for v in gains))
    validate_context(p, score)
    return p
