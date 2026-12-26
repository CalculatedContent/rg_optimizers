"""SmolLM2 post-residual activations, causal attention and local Jacobian probes."""

import math

SEEDS = (1729, 2718)


def _hidden(y):
    """Absolute activation statistics before the decoder's final RMSNorm."""
    flat = y.abs().flatten()
    peak, index = flat.max(0)
    rms = float(y.square().mean().sqrt())
    # Exact nearest-rank 99.9th percentile, without sorting the entire tensor.
    p999 = float(flat.topk(flat.numel() // 1000 + 1, sorted=False).values.min())
    tail = y[:, 1:, :]
    tail_peak, tail_idx = tail.abs().flatten().max(0)
    tail_rms = float(tail.square().mean().sqrt())
    if not (rms > 0 and tail_rms > 0):
        raise ValueError('Invalid residual activation scale')
    _, t, width = y.shape
    token, channel = divmod(int(index), width)
    tail_token, tail_channel = divmod(int(tail_idx), width)
    return dict(
        hidden_max_abs=float(peak), hidden_rms=rms, hidden_max_over_rms=float(peak)/rms,
        hidden_p999_over_rms=p999/rms, hidden_max_position=token % t,
        hidden_max_window=token // t, hidden_max_channel=channel,
        nonfirst_max_abs=float(tail_peak), nonfirst_rms=tail_rms,
        nonfirst_max_over_rms=float(tail_peak)/tail_rms,
        nonfirst_max_over_global_rms=float(tail_peak)/rms,
        nonfirst_max_position=1 + tail_token % (t-1), nonfirst_max_window=tail_token // (t-1),
        nonfirst_max_channel=tail_channel,
    )


def _attention(weights, log_lengths):
    """Exclude query 0 in every attention metric. Key 0 remains eligible."""
    import torch
    p = weights[:, :, 1:, :]
    if not torch.allclose(p.sum(-1), torch.ones_like(p[..., 0]), atol=2e-6, rtol=0):
        raise ValueError('Invalid attention probabilities')
    # entr(0) = 0 for masked positions. Average over windows and queries per head.
    by_head = (torch.special.entr(p).sum(-1) / log_lengths).mean(dim=(0, 2))
    return dict(
        attention_entropy_norm=float(by_head.mean()),
        attention_mean_max=float(p.amax(-1).mean()),
        attention_first_token=float(p[..., 0].mean()),
        attention_min_head_entropy_norm=float(by_head.min()),
        attention_min_entropy_head=int(by_head.argmin()),
    )


def diagnose(model, ids, labels, reference_nll):
    """Return one row per block for four fixed, unpadded CPU input windows.

    Use the same two independent Rademacher vectors in every block and checkpoint
    of a given size. The squared gain estimates ||J||_F^2 / d for a block with
    d input coordinates, including both residual paths. It is not a spectral norm.
    Window, position, channel, head and block indices are zero-based.
    """
    import torch
    if (ids.shape != (4, 256) or ids.dtype != torch.long or ids.device.type != 'cpu'
            or model.training or any(p.requires_grad for p in model.parameters())
            or model.config._attn_implementation != 'eager'):
        raise ValueError('Need four 256-token CPU windows and a frozen eager eval model')
    decoder = model.model
    if len(decoder.layers) != model.config.num_hidden_layers:
        raise ValueError('Unexpected decoder depth')
    rows = []
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(3)
        with torch.inference_mode(False), torch.enable_grad():
            hidden = decoder.embed_tokens(ids)
            if hidden.dtype != torch.float32 or hidden.device.type != 'cpu':
                raise ValueError('Expected fp32 CPU activations')
            b, t, _ = hidden.shape
            positions = torch.arange(t)
            pos = positions[None, :]
            rope = decoder.rotary_emb(hidden, pos)
            # Native Llama eager attention takes an additive upper triangle.
            # All four windows have equal length, no padding and no cached prefix.
            mask = hidden.new_full((1, 1, t, t), torch.finfo(hidden.dtype).min).triu_(1)
            log_lengths = torch.arange(2, t+1, dtype=hidden.dtype).log()
            directions = [torch.empty_like(hidden).bernoulli_(
                0.5, generator=torch.Generator(device='cpu').manual_seed(seed)
            ).mul_(2).sub_(1) for seed in SEEDS]

            def capture_attention(module, args, output):
                weights = output[1]
                if weights is None or weights.shape != (b, model.config.num_attention_heads, t, t):
                    raise ValueError('Missing per-head eager attention')
                captured.append(weights.detach())

            for i, layer in enumerate(decoder.layers):
                x = hidden.detach().requires_grad_(True)
                captured = []
                handle = layer.self_attn.register_forward_hook(capture_attention)
                try:
                    y = layer(x, attention_mask=mask, position_ids=pos, cache_position=positions,
                              position_embeddings=rope, use_cache=False)
                finally:
                    handle.remove()
                if len(captured) != 1 or y.shape != x.shape:
                    raise ValueError('Unexpected decoder output')
                hidden = y.detach()
                row = dict(block=i, **_hidden(hidden), **_attention(captured.pop(), log_lengths))
                energies = []
                for j, v in enumerate(directions):
                    g, = torch.autograd.grad(y, x, grad_outputs=v, retain_graph=(j == 0))
                    energies.append(float(g.square().mean()))
                row.update(jacobian_gain_1=math.sqrt(energies[0]),
                           jacobian_gain_2=math.sqrt(energies[1]),
                           jacobian_rms_gain=math.sqrt(sum(energies)/len(energies)))
                if not all(math.isfinite(v) for v in row.values()):
                    raise ValueError(f'Nonfinite diagnostics in block {i}')
                rows.append(row)
                del y, x, g
            with torch.no_grad():
                nll = []
                for h, label in zip(hidden,labels):
                    logits = model.lm_head(decoder.norm(h))
                    nll.append(float(torch.nn.functional.cross_entropy(logits, label, reduction='none').double().sum()))
                relerr=max(abs(a-b)/b for a,b in zip(nll, reference_nll, strict=True))
                if not relerr <= 2e-5:
                    raise ValueError(f'Decoder NLL mismatch {relerr}')
                for row in rows:
                    row.update(max_window_nll_relative_error=relerr)
    finally:
        torch.set_num_threads(old_threads)
    return rows
