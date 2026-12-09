"""The text encoder: ids -> one unit-length vector per text.

Stage 1: token + position embeddings, and self-attention.
Stage 2: feed-forward network, transformer block, the stacked encoder, pooling.

Shape notation: B = batch size, L = number of positions (pieces),
D = width of each vector (256), H = number of attention heads.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F


class Embeddings(nn.Module):
    """ids (B, L) -> vectors (B, L, D): piece vector + position vector."""

    def __init__(self, vocab_size, max_len, dim, dropout, pad_id=0):
        super().__init__()
        # One learned row per piece. The [PAD] row stays zero and is never updated.
        self.tokens = nn.Embedding(vocab_size, dim, padding_idx=pad_id)
        # One learned row per position 0 .. max_len-1.
        self.positions = nn.Embedding(max_len, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, ids):
        _, length = ids.shape
        positions = torch.arange(length, device=ids.device)           # (L,)
        # (B, L, D) + (L, D): the position rows are added to every example.
        x = self.tokens(ids) + self.positions(positions)
        return self.dropout(x)


class SelfAttention(nn.Module):
    """Multi-head self-attention: each position's new vector is a weighted
    average of the value vectors of all real positions in the same text."""

    def __init__(self, dim, heads, dropout):
        super().__init__()
        assert dim % heads == 0, "dim must be divisible by the number of heads"
        self.heads = heads
        self.head_dim = dim // heads
        # One matrix that produces the query, key and value vectors at once.
        self.qkv = nn.Linear(dim, 3 * dim)
        # Mixes the heads' outputs back together.
        self.out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        """x: (B, L, D). mask: (B, L) bool, True where the position is real."""
        batch, length, dim = x.shape

        q, k, v = self.qkv(x).chunk(3, dim=-1)          # each (B, L, D)

        # Split D into H heads of head_dim each: (B, L, D) -> (B, H, L, head_dim)
        def split_heads(t):
            return t.reshape(batch, length, self.heads, self.head_dim).transpose(1, 2)

        q, k, v = split_heads(q), split_heads(k), split_heads(v)

        # How well does each position's query match each position's key?
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)   # (B, H, L, L)
        # Padding positions must get zero attention weight.
        scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))

        weights = scores.softmax(dim=-1)                # each row sums to 1
        weights = self.dropout(weights)

        out = weights @ v                               # (B, H, L, head_dim)
        # Put the heads back side by side: (B, H, L, head_dim) -> (B, L, D)
        out = out.transpose(1, 2).reshape(batch, length, dim)
        return self.out(out)


class FeedForward(nn.Module):
    """Applied to each position separately: widen D -> hidden, nonlinearity,
    narrow hidden -> D. Attention moves information between positions; this
    transforms the information at each one."""

    def __init__(self, dim, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )

    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """One layer: attention then feed-forward, each with layer norm applied
    first ("pre-norm") and its output ADDED to its input (residual)."""

    def __init__(self, dim, heads, ff_dim, dropout):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = SelfAttention(dim, heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = FeedForward(dim, ff_dim, dropout)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        x = x + self.dropout(self.attn(self.norm1(x), mask))
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x


class TextEncoder(nn.Module):
    """ids (B, L) + mask (B, L) -> one unit-length vector per text, (B, out_dim).

    The same class encodes queries and declarations (shared weights); they
    differ only in the text we feed in.
    """

    def __init__(self, vocab_size, max_len, dim=256, heads=4, layers=4,
                 ff_dim=1024, out_dim=256, dropout=0.1, pad_id=0):
        super().__init__()
        self.embeddings = Embeddings(vocab_size, max_len, dim, dropout, pad_id)
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, heads, ff_dim, dropout) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(dim)     # pre-norm blocks need one at the end
        self.project = nn.Linear(dim, out_dim)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        """Small random starting values (std 0.02) for all linear and
        embedding weights; zero biases. Called on every submodule by apply()."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def forward(self, ids, mask):
        x = self.embeddings(ids)                # (B, L, D)
        for block in self.blocks:
            x = block(x, mask)
        x = self.final_norm(x)

        # Average over REAL positions only: zero out padding, sum, divide by
        # the number of real positions.
        m = mask.unsqueeze(-1).to(x.dtype)                       # (B, L, 1)
        pooled = (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1)  # (B, D)

        # Project, then scale to length 1 so a dot product is a cosine similarity.
        return F.normalize(self.project(pooled), dim=-1)         # (B, out_dim)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters())