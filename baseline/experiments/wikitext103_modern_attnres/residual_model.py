"""Gated-residual ablations for the six-block WikiText decoder.

The four-stream read/write equations follow Qwen3.8-Flash-Next's Gated Residual.
The hybrid is experimental. Each sublayer and the vocabulary readout consume a
fixed, equal mixture of the unit-RMS Full-AttnRes read and the unit-RMS gated
read. The content-dependent stream writes never overwrite the raw sublayer
outputs kept by Full AttnRes.
"""
import torch
from torch import nn
from torch.nn import functional as F

from model import Decoder, rms, site_name


class GatedResidual(nn.Module):
    """Token-local GR read and optional broadcast write (no stream permutation)."""

    def __init__(self, width, streams, rank, *, terminal=False):
        super().__init__()
        self.streams = streams
        self.stream_names = tuple(f"stream_{i}" for i in range(streams))
        # Store the RMS gains as a vector, like the backbone's other norm
        # gains, so the shared AdamW parameter grouping excludes their decay.
        self.gain = nn.Parameter(torch.ones(streams * width))
        self.down = nn.Linear(streams * width, rank, bias=False)
        self.up = nn.Linear(rank, streams * width, bias=False)
        self.inject = None if terminal else nn.Linear(streams * width, streams, bias=False)
        for projection in (self.down, self.up, self.inject):
            if projection is not None:
                nn.init.normal_(projection.weight, std=0.02)

    def forward(self, state, destination, collector):
        # state: [batch, time, streams, width]. Normalize each stream separately.
        normalized = rms(state) * self.gain.view(self.streams, -1).to(state.dtype)
        flattened = normalized.flatten(-2) / self.streams
        read_gate = torch.sigmoid(self.up(F.silu(self.down(flattened)))).reshape_as(state)
        read = (normalized * read_gate).mean(dim=-2)
        if collector is not None:
            collector.record("read", destination, self.stream_names, read_gate.detach().transpose(-2, -1))
        write_gate = None
        if self.inject is not None:
            write_gate = 2.0 * torch.sigmoid(self.inject(flattened))
            if collector is not None:
                collector.record("write", destination, self.stream_names, write_gate.detach())
        return read, write_gate


class RoutedDecoder(Decoder):
    def __init__(self, config, mode, streams, gate_rank):
        # Build the common backbone before any gate consumes the RNG. Runs with
        # the same seed start with bit-identical embeddings, Q/K/V/O and MLPs.
        super().__init__(config)
        self.streams = streams
        self.mode = mode
        width = config.hidden_size
        for layer in self.layers:
            layer.attn_route = GatedResidual(width, streams, gate_rank)
            layer.mlp_route = GatedResidual(width, streams, gate_rank)
            if mode == "gated":
                del layer.attn_mix, layer.mlp_mix
        self.final_route = GatedResidual(width, streams, gate_rank, terminal=True)
        if mode == "gated":
            del self.final_mix

    @staticmethod
    def _merge(read, depth_mix, sources, collector, destination):
        if depth_mix is None:
            return read
        depth = depth_mix(sources, collector, destination)
        # Raw historical outputs and normalized stream reads differ in scale.
        # Normalize each before combining to give both paths the declared weight.
        return 0.5 * (rms(depth) + rms(read))

    def _sublayer(self, state, sources, destination, route, depth_mix, norm, operation, collector):
        read, write_gate = route(state, destination, collector)
        hidden = self._merge(read, depth_mix, sources, collector, destination)
        update = operation(norm(hidden))
        if sources is not None:
            sources.append(update)
        return state + write_gate.unsqueeze(-1) * update.unsqueeze(-2)

    def hidden_states(self, input_ids, route_collector=None):
        embedding = self.embed(input_ids)
        state = embedding.unsqueeze(-2).expand(-1, -1, self.streams, -1)
        sources = [embedding] if self.mode == "hybrid" else None
        for i, layer in enumerate(self.layers):
            state = self._sublayer(
                state, sources, site_name(2 * i), layer.attn_route,
                getattr(layer, "attn_mix", None), layer.attn_norm, layer.attention, route_collector,
            )
            state = self._sublayer(
                state, sources, site_name(2 * i + 1), layer.mlp_route,
                getattr(layer, "mlp_mix", None), layer.mlp_norm, layer.mlp, route_collector,
            )
        read, _ = self.final_route(state, "final", route_collector)
        hidden = self._merge(read, getattr(self, "final_mix", None), sources, route_collector, "final")
        return self.final_norm(hidden)


def build_decoder(config, mode=None, streams=None, gate_rank=None):
    """Build an explicit arm or recover it from a saved protocol's model config."""
    if mode is None:
        mode = getattr(config, "residual_mode", "full")
    if mode == "full":
        return Decoder(config)
    if mode == "depth":
        from depth_attention import DepthDecoder
        return DepthDecoder(config)
    if mode == "head-gated-depth":
        from head_gated_depth_attention import HeadGatedDepthDecoder
        return HeadGatedDepthDecoder(config)
    if mode not in ("gated", "hybrid"):
        raise ValueError(f"Unknown residual mode {mode!r}, expected full, gated, hybrid, depth or head-gated-depth")
    if streams is None:
        streams = getattr(config, "residual_streams", 4)
    if gate_rank is None:
        gate_rank = getattr(config, "gate_rank", None)
    if gate_rank is None:
        gate_rank = max(1, config.hidden_size // 8)
    if not isinstance(streams, int) or streams < 1 or not isinstance(gate_rank, int) or gate_rank < 1:
        raise ValueError("Residual stream count and gate rank must be positive integers")
    return RoutedDecoder(config, mode, streams, gate_rank)
