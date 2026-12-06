"""Karpathy stories15M architecture with explicit, XLA-compatible causal attention."""
import math

import torch
from torch import nn
from torch.nn import functional as F

WIDTH, HEADS, HIDDEN, LAYERS, VOCAB, CONTEXT = 288, 6, 768, 6, 32000, 256
HEAD_WIDTH = WIDTH // HEADS
REFERENCE_SHA256 = "3da00c0fef684f3f83b457736837c46ab55e92a26662b61d6104de2d271c708d"


class RMSNorm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(WIDTH))

    def forward(self, x):
        normalized = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-5)
        return normalized.to(x.dtype) * self.weight


def rotate(x, cos, sin):
    # The released checkpoint interleaves real and imaginary coordinates.
    real, imag = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((real * cos - imag * sin, real * sin + imag * cos), -1).flatten(-2).to(x.dtype)


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.wq = nn.Linear(WIDTH, WIDTH, bias=False)
        self.wk = nn.Linear(WIDTH, WIDTH, bias=False)
        self.wv = nn.Linear(WIDTH, WIDTH, bias=False)
        self.wo = nn.Linear(WIDTH, WIDTH, bias=False)

    def forward(self, x, cos, sin, causal_mask):
        def heads(projection):
            return projection(x).unflatten(-1, (HEADS, HEAD_WIDTH)).transpose(1, 2)
        q = rotate(heads(self.wq), cos, sin)
        k = rotate(heads(self.wk), cos, sin)
        v = heads(self.wv)
        scores = (q @ k.transpose(-1, -2)) * (HEAD_WIDTH ** -0.5)
        prob = scores.float().masked_fill(causal_mask, float('-inf')).softmax(dim=-1)
        output = (prob.to(v.dtype) @ v).transpose(1, 2).flatten(2)
        return self.wo(output)


class FeedForward(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Linear(WIDTH, HIDDEN, bias=False)
        self.w2 = nn.Linear(HIDDEN, WIDTH, bias=False)
        self.w3 = nn.Linear(WIDTH, HIDDEN, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = Attention()
        self.feed_forward = FeedForward()
        self.attention_norm = RMSNorm()
        self.ffn_norm = RMSNorm()

    def forward(self, x, cos, sin, mask):
        x = x + self.attention(self.attention_norm(x), cos, sin, mask)
        return x + self.feed_forward(self.ffn_norm(x))


class Stories15M(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok_embeddings = nn.Embedding(VOCAB, WIDTH)
        self.layers = nn.ModuleList(Block() for _ in range(LAYERS))
        self.norm = RMSNorm()
        self.output = nn.Linear(WIDTH, VOCAB, bias=False)
        self.output.weight = self.tok_embeddings.weight
        inv_freq = 1.0 / (10000 ** (torch.arange(0, HEAD_WIDTH, 2).float() / HEAD_WIDTH))
        angles = torch.outer(torch.arange(CONTEXT).float(), inv_freq)
        self.register_buffer('cos', angles.cos(), persistent=False)
        self.register_buffer('sin', angles.sin(), persistent=False)
        mask = torch.ones(CONTEXT, CONTEXT, dtype=torch.bool).triu(1)
        self.register_buffer('mask', mask, persistent=False)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
        for name, weight in self.named_parameters():
            if name.endswith(('wo.weight', 'w3.weight')):
                nn.init.normal_(weight, std=0.02 / math.sqrt(2 * LAYERS))

    def forward(self, tokens):
        length = tokens.shape[1]
        cos, sin, mask = self.cos[:length], self.sin[:length], self.mask[:length, :length]
        x = self.tok_embeddings(tokens)
        for block in self.layers:
            x = block(x, cos, sin, mask)
        return self.output(self.norm(x))
