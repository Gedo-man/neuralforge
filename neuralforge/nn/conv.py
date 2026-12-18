"""2-D convolution layer using im2col."""

import numpy as np
from ..tensor import Tensor
from .. import ops
from .module import Module, Parameter


class Conv2d(Module):
    """2-D convolution with Kaiming-He initialization."""

    def __init__(self, in_channels, out_channels, kernel_size,
                 stride=1, padding=0, bias=True):
        super().__init__()
        if isinstance(kernel_size, int):
            kernel_size = (kernel_size, kernel_size)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        fan_in = in_channels * kernel_size[0] * kernel_size[1]
        std = np.sqrt(2.0 / fan_in)
        self.weight = Parameter(
            Tensor(np.random.randn(out_channels, in_channels, *kernel_size) * std)
        )
        if bias:
            self.bias = Parameter(Tensor(np.zeros(out_channels)))
        else:
            self.bias = None

    def forward(self, x):
        return ops.conv2d_forward(x, self.weight, self.bias,
                                  self.stride, self.padding)

    def __repr__(self):
        return (f"Conv2d({self.in_channels}, {self.out_channels}, "
                f"kernel_size={self.kernel_size}, stride={self.stride}, "
                f"padding={self.padding}, bias={self.bias is not None})")
