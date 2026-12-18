"""Dropout regularization."""

import numpy as np
from ..tensor import Tensor
from .module import Module


class Dropout(Module):
    """Inverted dropout: scale activations by 1/(1-p) during training."""

    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x

        mask = (np.random.rand(*x.shape) > self.p).astype(x.data.dtype)
        scale = 1.0 / (1.0 - self.p)
        out_data = x.data * mask * scale

        out = Tensor(out_data, requires_grad=x.requires_grad,
                     _parents=(x,), _op="dropout")

        if out.requires_grad:
            def _backward():
                if x.requires_grad:
                    gx = out.grad * mask * scale
                    x.grad = gx if x.grad is None else x.grad + gx
            out._backward_fn = _backward

        return out

    def __repr__(self):
        return f"Dropout(p={self.p})"
