"""Pooling layers."""

from .. import ops
from .module import Module


class MaxPool2d(Module):
    """2-D max pooling."""

    def __init__(self, kernel_size, stride=None, padding=0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding

    def forward(self, x):
        return ops.max_pool2d(x, self.kernel_size, self.stride, self.padding)

    def __repr__(self):
        return (
            f"MaxPool2d(kernel_size={self.kernel_size}, "
            f"stride={self.stride}, padding={self.padding})"
        )


class AdaptiveAvgPool2d(Module):
    """Global average pooling to a fixed spatial size."""

    def __init__(self, output_size):
        super().__init__()
        self.output_size = (
            output_size if isinstance(output_size, tuple) else (output_size, output_size)
        )

    def forward(self, x):
        if self.output_size == (1, 1):
            return x.mean(axis=(2, 3), keepdims=True)
        raise NotImplementedError("Only output_size=(1,1) is currently supported")

    def __repr__(self):
        return f"AdaptiveAvgPool2d(output_size={self.output_size})"
