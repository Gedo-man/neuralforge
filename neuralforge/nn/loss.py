"""Loss functions."""

import numpy as np

from ..tensor import Tensor
from .module import Module


class CrossEntropyLoss(Module):
    """Numerically-stable cross-entropy = -log_softmax + NLL."""

    def forward(self, logits, targets):
        """
        Parameters
        ----------
        logits : Tensor, shape (N, C)
        targets : ndarray of ints, shape (N,)
        """
        if isinstance(targets, Tensor):
            targets = targets.data.astype(np.intp)
        else:
            targets = np.asarray(targets, dtype=np.intp)

        log_probs = logits.log_softmax(axis=-1)

        N = logits.shape[0]
        nll = log_probs[np.arange(N), targets]  # (N,)
        loss = nll.sum() * (-1.0 / N)
        return loss

    def __repr__(self):
        return "CrossEntropyLoss()"


class MSELoss(Module):
    """Mean-squared error: mean((pred - target)^2)."""

    def forward(self, pred, target):
        if not isinstance(target, Tensor):
            target = Tensor(np.asarray(target, dtype=np.float64))
        diff = pred - target
        return (diff * diff).mean()

    def __repr__(self):
        return "MSELoss()"
