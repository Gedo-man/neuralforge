"""A reverse-mode autograd engine and small neural-network library in NumPy."""

from . import analysis, data, experiments, nn, ops, optim, viz
from .tensor import Tensor

__version__ = "0.4.0.dev0"
