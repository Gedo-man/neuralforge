"""PyTorch interop: export/import weights, side-by-side comparison."""

from .pytorch_bridge import (
    to_pytorch,
    from_pytorch,
    compare_forward,
    compare_backward,
    NumericalComparisonReport,
)
