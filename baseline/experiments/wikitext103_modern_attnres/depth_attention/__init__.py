"""Full AttnRes plus cross-layer K/V Depth-Attention."""
from model import Decoder


class DepthDecoder(Decoder):
    """Same trainable tensors as the original Full AttnRes model."""
    def hidden_states(self, input_ids, route_collector=None):
        sources = [self.embed(input_ids)]
        history = []
        for i, layer in enumerate(self.layers):
            x = layer.attn_norm(layer.attn_mix(sources, route_collector))
            sources.append(layer.attention(x, depth_history=history,
                                           route_collector=route_collector, depth_index=i))
            sources.append(layer.mlp(layer.mlp_norm(layer.mlp_mix(sources, route_collector))))
        return self.final_norm(self.final_mix(sources, route_collector, "final"))
