"""CPU fp32 evaluation of native BF16 Qwen2, OLMo 3 and SmolLM3 on a limited runner.

Load with dtype="auto" and SDPA, then call evaluate(model.eval(), x).
The decoder runs one window at a time using the original HF forward. Its
floating tensors are temporarily exposed as fp32 at use, so no complete
fp32 model copy is needed. The original BF16 parameters remain intact for
later spectral analysis. Requires exclusive access to the model during use.
"""
from contextlib import contextmanager, ExitStack
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize


class _Float(nn.Module):
    def forward(self, value):
        return value.float()


@contextmanager
def _fp32_decoder(decoder, embedding):
    # Each accessor casts only the parameter currently needed (including
    # QKV biases and RMSNorm scales). No parametrization cache is enabled.
    # Keep the original tensors, shapes and aliases, even if a forward fails.
    with ExitStack() as cleanup:
        for module in list(decoder.modules()):
            if module is embedding:
                continue
            for name, value in list(module.named_parameters(recurse=False)):
                if value.dtype == torch.float32:
                    continue
                if value.dtype != torch.bfloat16 or parametrize.is_parametrized(module, name):
                    raise ValueError(f"Unsupported parameter {type(module).__name__}.{name}")
                parametrize.register_parametrization(module, name, _Float(), unsafe=True)
                cleanup.callback(parametrize.remove_parametrizations, module, name,
                                 leave_parametrized=False)
            # Includes both full and sliding RoPE frequencies. from_pretrained
            # normally creates these in fp32 independently of weight dtype.
            for name, buf in list(module.named_buffers(recurse=False)):
                if buf.is_floating_point() and buf.dtype != torch.float32:
                    cleanup.callback(setattr, module, name, buf)
                    setattr(module, name, buf.float())
        yield


@torch.inference_mode()
def evaluate(model, x):
    """Return window NLL sums; each row contains one context token plus labels."""
    if model.training or model.config.model_type not in ("qwen2", "olmo3", "smollm3"):
        raise ValueError("Expected Qwen2, OLMo 3 or SmolLM3 in eval mode")
    if x.device.type != "cpu" or x.dtype != torch.long or x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("Expected a CPU long tensor [windows, context + 1]")
    decoder = model.base_model
    embedding = model.get_input_embeddings()
    head = model.get_output_embeddings()
    if not isinstance(embedding, nn.Embedding) or embedding.max_norm is not None or not isinstance(head, nn.Linear):
        raise ValueError("Expected plain lookup and linear LM head")
    if embedding.weight.device.type != "cpu" or head.weight.device.type != "cpu":
        raise ValueError("CPU model required")

    # Lookup and cast the requested rows instead of expanding the full
    # vocabulary table. Save only final hidden states (~192 MiB at 3072d).
    hidden = []
    with _fp32_decoder(decoder, embedding):
        for row in x:
            inputs = embedding(row[:-1].unsqueeze(0)).float()
            h = decoder(inputs_embeds=inputs, use_cache=False, return_dict=True).last_hidden_state[0]
            if h.dtype != torch.float32 or len(h) != len(row) - 1:
                raise ValueError("Unexpected decoder output")
            hidden.append(h)

    # Cast the full output head just once, after all decoder casts are gone.
    # Chunk only positions; every cross entropy uses the entire vocabulary.
    weight = head.weight.float()
    bias = head.bias.float() if head.bias is not None else None
    sums = []
    for row, h in zip(x, hidden):
        parts = []
        for i in range(0, len(h), 64):
            logits = F.linear(h[i:i + 64], weight, bias)
            labels = row[i + 1:i + 1 + len(logits)]
            parts.append(float(F.cross_entropy(logits, labels, reduction="none").double().sum()))
            del logits
        sums.append(math.fsum(parts))
    return sums
