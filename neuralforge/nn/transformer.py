"""Transformer decoder block (pre-norm architecture)."""

from .activations import GELU
from .attention import MultiHeadAttention
from .dropout import Dropout
from .linear import Linear
from .module import Module, Sequential
from .normalization import LayerNorm


class TransformerBlock(Module):
    """Pre-norm Transformer block: LN -> MHA -> residual -> LN -> FFN -> residual."""

    def __init__(self, d_model, n_heads, d_ff=None, dropout=0.0):
        super().__init__()
        if d_ff is None:
            d_ff = 4 * d_model

        self.ln1 = LayerNorm(d_model)
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ln2 = LayerNorm(d_model)
        self.ff = Sequential(
            Linear(d_model, d_ff),
            GELU(),
            Linear(d_ff, d_model),
        )
        self.drop1 = Dropout(dropout) if dropout > 0 else None
        self.drop2 = Dropout(dropout) if dropout > 0 else None

    def forward(self, x, mask=None):
        h = self.attn(self.ln1(x), mask)
        if self.drop1 is not None:
            h = self.drop1(h)
        x = x + h

        h = self.ff(self.ln2(x))
        if self.drop2 is not None:
            h = self.drop2(h)
        x = x + h
        return x

    def __repr__(self):
        return (
            f"TransformerBlock(d_model={self.ln1.normalized_shape[0]}, n_heads={self.attn.n_heads})"
        )
