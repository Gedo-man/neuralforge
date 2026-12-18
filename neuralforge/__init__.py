"""NeuralForge - Automatic Differentiation Engine & Deep Learning Framework.

A transparent autograd engine and modular DL library built from first
principles.  Includes analysis tools, visualisation, PyTorch interop,
and benchmark infrastructure for studying optimisation dynamics and
framework-level systems behaviour.
"""

from . import analysis, bridge, data, experiments, nn, ops, optim, viz
from .tensor import Tensor

__version__ = "0.3.0"
