"""Stochastic Gradient Descent with optional momentum."""

import numpy as np


class SGD:
    """SGD optimizer with optional Nesterov momentum.

    Parameters
    ----------
    params : list of Tensor/Parameter
    lr : float
    momentum : float
    weight_decay : float  (L2 regularisation)
    """

    def __init__(self, params, lr=0.01, momentum=0.0, weight_decay=0.0):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.velocities = [np.zeros_like(p.data) for p in self.params]

    def step(self):
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue

            grad = p.grad
            if self.weight_decay != 0:
                grad = grad + self.weight_decay * p.data

            if self.momentum != 0:
                self.velocities[i] = self.momentum * self.velocities[i] + grad
                p.data = p.data - self.lr * self.velocities[i]
            else:
                p.data = p.data - self.lr * grad

    def zero_grad(self):
        for p in self.params:
            p.grad = None
