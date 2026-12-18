"""Embedding lookup table."""

import numpy as np
from ..tensor import Tensor
from .. import ops
from .module import Module, Parameter


class Embedding(Module):
    """Learnable lookup table mapping integer indices to dense vectors."""

    def __init__(self, num_embeddings, embedding_dim):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.weight = Parameter(
            Tensor(np.random.randn(num_embeddings, embedding_dim) * 0.02)
        )

    def forward(self, x):
        if isinstance(x, Tensor):
            indices = x.data.astype(np.intp)
        else:
            indices = np.asarray(x, dtype=np.intp)
        return ops.embedding_lookup(self.weight, indices)

    def __repr__(self):
        return f"Embedding({self.num_embeddings}, {self.embedding_dim})"
