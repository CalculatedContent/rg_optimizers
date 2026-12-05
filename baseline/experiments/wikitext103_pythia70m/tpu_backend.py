"""XLA SPMD training on one eight-chip host with fixed-shape causal attention."""
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stock_gpt2_sgdm_december_20261204"))
sys.path.insert(1, str(HERE.parents[1] / "gpt2_small/muon_speedrun"))
from runtime import Runtime


def setup(work):
    rt = Runtime("tpu", work/"xla-cache")
    from torch_xla.experimental.custom_kernel import jax_import_guard
    jax_import_guard()
    kernel = rt.attention("flash")

    # GPT-NeoX 4.46 routes its rotary-transformed Q,K,V to PyTorch SDPA.
    # The input stream is causal; right-padded labels are ignored in the loss.
    def causal_sdpa(query, key, value, attn_mask=None, dropout_p=0., is_causal=False, **kwargs):
        if attn_mask is not None or dropout_p or not is_causal or kwargs:
            raise ValueError("TPU attention requires unmasked causal SDPA without dropout")
        return kernel(query,key,value)

    torch.nn.functional.scaled_dot_product_attention = causal_sdpa
    print("XLA initialized: 8 global and 8 addressable chips", flush=True)
    return rt
