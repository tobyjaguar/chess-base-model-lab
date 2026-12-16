"""A small decoder-only transformer: the same kind of model as a text LLM, with chess moves as its words."""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .tokenizer import VOCAB_SIZE


@dataclass
class ModelConfig:
    layers: int = 4
    heads: int = 4
    width: int = 128
    vocab: int = VOCAB_SIZE


def rotate(x, cos, sin):
    """Rotary position embedding: encodes how far apart two moves are, not their absolute place in the row."""
    a, b = x.chunk(2, dim=-1)
    return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.heads = c.heads
        self.norm1, self.norm2 = nn.RMSNorm(c.width), nn.RMSNorm(c.width)
        self.qkv = nn.Linear(c.width, 3 * c.width, bias=False)
        self.out = nn.Linear(c.width, c.width, bias=False)
        self.up = nn.Linear(c.width, 4 * c.width, bias=False)
        self.down = nn.Linear(4 * c.width, c.width, bias=False)

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(B, T, 3, self.heads, C // self.heads).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        # is_causal: each move sees only the moves before it
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(y.transpose(1, 2).reshape(B, T, C))
        return x + self.down(F.gelu(self.up(self.norm2(x))))


class ChessGPT(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.embed = nn.Embedding(c.vocab, c.width)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = nn.RMSNorm(c.width)
        self.head = nn.Linear(c.width, c.vocab, bias=False)
        self.head.weight = self.embed.weight          # shared: saves parameters in a small model
        for name, p in self.named_parameters():
            if p.dim() == 2:
                residual = name.endswith(('out.weight', 'down.weight'))
                nn.init.normal_(p, std=0.02 / ((2 * c.layers) ** 0.5 if residual else 1))

    def forward(self, tokens, targets=None):
        T, half = tokens.shape[1], self.config.width // self.config.heads // 2
        freq = 10000 ** (-torch.arange(half, device=tokens.device).float() / half)
        angle = torch.arange(T, device=tokens.device).float()[:, None] * freq
        cos, sin = angle.cos(), angle.sin()
        x = self.embed(tokens)
        for block in self.blocks:
            x = block(x, cos.to(x.dtype), sin.to(x.dtype))
        logits = self.head(self.norm(x))
        if targets is None:
            return logits
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))

    def size(self):
        return sum(p.numel() for p in self.parameters())
