"""Multi-head scaled dot-product attention."""

import numpy as np
from ..tensor import Tensor
from .module import Module
from .linear import Linear


class MultiHeadAttention(Module):
    """Multi-head attention (Q, K, V projections + output projection).

    Supports an optional causal mask for autoregressive decoding.
    """

    def __init__(self, d_model, n_heads, dropout=0.0):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = Linear(d_model, d_model)
        self.W_k = Linear(d_model, d_model)
        self.W_v = Linear(d_model, d_model)
        self.W_o = Linear(d_model, d_model)

    def forward(self, x, mask=None):
        """
        Parameters
        ----------
        x : Tensor (B, T, d_model)
        mask : Tensor or ndarray, broadcastable to (B, n_heads, T, T).
               Use -1e9 for masked positions.
        """
        B, T, _ = x.shape

        q = self.W_q(x).reshape(B, T, self.n_heads, self.d_k).transpose(0, 2, 1, 3)
        k = self.W_k(x).reshape(B, T, self.n_heads, self.d_k).transpose(0, 2, 1, 3)
        v = self.W_v(x).reshape(B, T, self.n_heads, self.d_k).transpose(0, 2, 1, 3)

        scale = Tensor(np.array(1.0 / np.sqrt(self.d_k)))
        scores = (q @ k.transpose(0, 1, 3, 2)) * scale  # (B, H, T, T)

        if mask is not None:
            if not isinstance(mask, Tensor):
                mask = Tensor(mask)
            scores = scores + mask

        attn = scores.softmax(axis=-1)                       # (B, H, T, T)
        out = attn @ v                                       # (B, H, T, d_k)

        out = out.transpose(0, 2, 1, 3).reshape(B, T, self.d_model)
        return self.W_o(out)

    def __repr__(self):
        return f"MultiHeadAttention(d_model={self.d_model}, n_heads={self.n_heads})"
