"""Fully-connected (linear / dense) layer."""

import numpy as np
from ..tensor import Tensor
from .module import Module, Parameter


class Linear(Module):
    """y = x @ W^T + b  with Kaiming-uniform initialization."""

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        k = 1.0 / np.sqrt(in_features)
        self.weight = Parameter(
            Tensor(np.random.uniform(-k, k, (out_features, in_features)))
        )
        if bias:
            self.bias = Parameter(
                Tensor(np.random.uniform(-k, k, (out_features,)))
            )
        else:
            self.bias = None

    def forward(self, x):
        out = x @ self.weight.transpose()
        if self.bias is not None:
            out = out + self.bias
        return out

    def __repr__(self):
        return (f"Linear(in_features={self.weight.shape[1]}, "
                f"out_features={self.weight.shape[0]}, "
                f"bias={self.bias is not None})")
