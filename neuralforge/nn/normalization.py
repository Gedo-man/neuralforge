"""Batch Normalization and Layer Normalization with custom backward."""

import numpy as np

from ..tensor import Tensor
from .module import Module, Parameter


class BatchNorm1d(Module):
    """Batch normalization over a 2-D input (N, C)."""

    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.weight = Parameter(Tensor(np.ones(num_features)))
        self.bias = Parameter(Tensor(np.zeros(num_features)))
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)

    def forward(self, x):
        if self.training:
            mean = x.data.mean(axis=0)
            var = x.data.var(axis=0)
            unbiased_var = x.data.var(axis=0, ddof=1)  # what PyTorch keeps for evaluation
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * unbiased_var
        else:
            mean, var = self.running_mean, self.running_var

        std = np.sqrt(var + self.eps)
        x_hat = (x.data - mean) / std
        out_data = self.weight.data * x_hat + self.bias.data

        rg = x.requires_grad or self.weight.requires_grad or self.bias.requires_grad
        out = Tensor(
            out_data, requires_grad=rg, _parents=(x, self.weight, self.bias), _op="batchnorm1d"
        )

        if out.requires_grad:
            N = x.data.shape[0]
            training = self.training

            def _backward():
                dy = out.grad
                if self.weight.requires_grad:
                    gw = (dy * x_hat).sum(axis=0)
                    self.weight.grad = gw if self.weight.grad is None else self.weight.grad + gw
                if self.bias.requires_grad:
                    gb = dy.sum(axis=0)
                    self.bias.grad = gb if self.bias.grad is None else self.bias.grad + gb
                if x.requires_grad:
                    dx_hat = dy * self.weight.data
                    if training:
                        gx = (1.0 / (N * std)) * (
                            N * dx_hat - dx_hat.sum(axis=0) - x_hat * (dx_hat * x_hat).sum(axis=0)
                        )
                    else:  # mean and variance are constants
                        gx = dx_hat / std
                    x.grad = gx if x.grad is None else x.grad + gx

            out._backward_fn = _backward
        return out

    def __repr__(self):
        return f"BatchNorm1d({self.num_features})"


class BatchNorm2d(Module):
    """Batch normalization over a 4-D input (N, C, H, W)."""

    def __init__(self, num_features, eps=1e-5, momentum=0.1):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.momentum = momentum
        self.weight = Parameter(Tensor(np.ones(num_features)))
        self.bias = Parameter(Tensor(np.zeros(num_features)))
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)

    def forward(self, x):
        reduce_axes = (0, 2, 3)
        if self.training:
            mean = x.data.mean(axis=reduce_axes)
            var = x.data.var(axis=reduce_axes)
            unbiased_var = x.data.var(axis=reduce_axes, ddof=1)
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * unbiased_var
        else:
            mean, var = self.running_mean, self.running_var

        mean4 = mean.reshape(1, -1, 1, 1)
        var4 = var.reshape(1, -1, 1, 1)
        std = np.sqrt(var4 + self.eps)
        x_hat = (x.data - mean4) / std

        gamma = self.weight.data.reshape(1, -1, 1, 1)
        beta = self.bias.data.reshape(1, -1, 1, 1)
        out_data = gamma * x_hat + beta

        rg = x.requires_grad or self.weight.requires_grad or self.bias.requires_grad
        out = Tensor(
            out_data, requires_grad=rg, _parents=(x, self.weight, self.bias), _op="batchnorm2d"
        )

        if out.requires_grad:
            N, C, H, W = x.data.shape
            m = N * H * W
            training = self.training

            def _backward():
                dy = out.grad
                if self.weight.requires_grad:
                    gw = (dy * x_hat).sum(axis=reduce_axes)
                    self.weight.grad = gw if self.weight.grad is None else self.weight.grad + gw
                if self.bias.requires_grad:
                    gb = dy.sum(axis=reduce_axes)
                    self.bias.grad = gb if self.bias.grad is None else self.bias.grad + gb
                if x.requires_grad:
                    dx_hat = dy * gamma
                    if training:
                        gx = (1.0 / (m * std)) * (
                            m * dx_hat
                            - dx_hat.sum(axis=reduce_axes, keepdims=True)
                            - x_hat * (dx_hat * x_hat).sum(axis=reduce_axes, keepdims=True)
                        )
                    else:  # mean and variance are constants
                        gx = dx_hat / std
                    x.grad = gx if x.grad is None else x.grad + gx

            out._backward_fn = _backward
        return out

    def __repr__(self):
        return f"BatchNorm2d({self.num_features})"


class LayerNorm(Module):
    """Layer normalization (normalizes over the last *len(normalized_shape)* dims)."""

    def __init__(self, normalized_shape, eps=1e-5):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.weight = Parameter(Tensor(np.ones(self.normalized_shape)))
        self.bias = Parameter(Tensor(np.zeros(self.normalized_shape)))

    def forward(self, x):
        axes = tuple(range(-len(self.normalized_shape), 0))
        mean = x.data.mean(axis=axes, keepdims=True)
        var = x.data.var(axis=axes, keepdims=True)
        std = np.sqrt(var + self.eps)
        x_hat = (x.data - mean) / std
        out_data = self.weight.data * x_hat + self.bias.data

        rg = x.requires_grad or self.weight.requires_grad or self.bias.requires_grad
        out = Tensor(
            out_data, requires_grad=rg, _parents=(x, self.weight, self.bias), _op="layernorm"
        )

        if out.requires_grad:
            m = 1
            for s in self.normalized_shape:
                m *= s
            batch_axes = tuple(range(x.data.ndim - len(self.normalized_shape)))

            def _backward():
                dy = out.grad
                if self.weight.requires_grad:
                    if batch_axes:
                        gw = (dy * x_hat).sum(axis=batch_axes)
                    else:
                        gw = dy * x_hat
                    self.weight.grad = gw if self.weight.grad is None else self.weight.grad + gw
                if self.bias.requires_grad:
                    if batch_axes:
                        gb = dy.sum(axis=batch_axes)
                    else:
                        gb = dy.copy()
                    self.bias.grad = gb if self.bias.grad is None else self.bias.grad + gb
                if x.requires_grad:
                    dx_hat = dy * self.weight.data
                    gx = (1.0 / (m * std)) * (
                        m * dx_hat
                        - dx_hat.sum(axis=axes, keepdims=True)
                        - x_hat * (dx_hat * x_hat).sum(axis=axes, keepdims=True)
                    )
                    x.grad = gx if x.grad is None else x.grad + gx

            out._backward_fn = _backward
        return out

    def __repr__(self):
        return f"LayerNorm({self.normalized_shape})"
