"""PyTorch interop: export/import weights, side-by-side comparison."""

from .pytorch_bridge import (
    NumericalComparisonReport,
    compare_backward,
    compare_forward,
    from_pytorch,
    to_pytorch,
)
