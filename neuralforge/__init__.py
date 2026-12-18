"""NeuralForge - Automatic Differentiation Engine & Deep Learning Framework.

A transparent autograd engine and modular DL library built from first
principles.  Includes analysis tools, visualisation, PyTorch interop,
and benchmark infrastructure for studying optimisation dynamics and
framework-level systems behaviour.
"""

from .tensor import Tensor
from . import ops
from . import nn
from . import optim
from . import data
from . import analysis
from . import viz
from . import bridge
from . import experiments

__version__ = "0.3.0"
