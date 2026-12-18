"""Bridge between NeuralForge and PyTorch.

Allows exporting NeuralForge model weights to PyTorch (for faster inference
or fine-tuning), importing PyTorch weights into NeuralForge (for analysis),
and running automated numerical comparisons between the two frameworks.
"""

import numpy as np
from dataclasses import dataclass, field
from ..tensor import Tensor


@dataclass
class NumericalComparisonReport:
    """Results of comparing NeuralForge vs PyTorch outputs."""
    forward_max_diff: float = 0.0
    forward_mean_diff: float = 0.0
    backward_max_diff: dict = field(default_factory=dict)
    backward_mean_diff: dict = field(default_factory=dict)
    forward_pass: bool = True
    backward_pass: bool = True

    def summary(self):
        status = "PASS" if self.forward_pass and self.backward_pass else "FAIL"
        print(f"\n{'='*60}")
        print(f"  Numerical Comparison Report  [{status}]")
        print(f"{'='*60}")
        print(f"  Forward  max abs diff : {self.forward_max_diff:.2e}")
        print(f"  Forward  mean abs diff: {self.forward_mean_diff:.2e}")
        if self.backward_max_diff:
            print(f"  Backward diffs:")
            for name, diff in self.backward_max_diff.items():
                m = self.backward_mean_diff.get(name, 0.0)
                ok = "OK" if diff < 1e-5 else "MISMATCH"
                print(f"    {name:40s}  max={diff:.2e}  mean={m:.2e}  [{ok}]")
        fwd = "PASS" if self.forward_pass else "FAIL"
        bwd = "PASS" if self.backward_pass else "FAIL"
        print(f"  Forward parity:  {fwd}")
        print(f"  Backward parity: {bwd}")
        print(f"{'='*60}\n")


def _check_torch():
    try:
        import torch
        return torch
    except ImportError:
        raise ImportError("PyTorch is required for bridge functions. "
                          "Install with: pip install torch")


# ---------------------------------------------------------------------------
# Export NeuralForge -> PyTorch
# ---------------------------------------------------------------------------

def to_pytorch(nf_model, pt_model):
    """Copy weights from a NeuralForge model into a PyTorch model.

    Both models must have the same named parameter structure.
    Returns a list of matched parameter names.
    """
    torch = _check_torch()
    matched = []

    nf_params = dict(nf_model.named_parameters())
    pt_params = dict(pt_model.named_parameters())

    for name, pt_param in pt_params.items():
        if name in nf_params:
            nf_data = nf_params[name].data
            pt_param.data = torch.tensor(nf_data, dtype=pt_param.dtype)
            matched.append(name)
        else:
            print(f"  Warning: '{name}' not found in NeuralForge model")

    unmatched = set(nf_params.keys()) - set(matched)
    if unmatched:
        print(f"  NeuralForge params not in PyTorch: {unmatched}")

    print(f"Exported {len(matched)}/{len(pt_params)} parameters to PyTorch")
    return matched


# ---------------------------------------------------------------------------
# Import PyTorch -> NeuralForge
# ---------------------------------------------------------------------------

def from_pytorch(pt_model, nf_model):
    """Copy weights from a PyTorch model into a NeuralForge model.

    Returns a list of matched parameter names.
    """
    torch = _check_torch()
    matched = []

    nf_params = dict(nf_model.named_parameters())
    pt_params = dict(pt_model.named_parameters())

    for name, nf_param in nf_params.items():
        if name in pt_params:
            pt_data = pt_params[name].detach().cpu().numpy().astype(np.float64)
            nf_param.data = pt_data.copy()
            matched.append(name)
        else:
            print(f"  Warning: '{name}' not found in PyTorch model")

    print(f"Imported {len(matched)}/{len(nf_params)} parameters from PyTorch")
    return matched


# ---------------------------------------------------------------------------
# Forward parity comparison
# ---------------------------------------------------------------------------

def compare_forward(nf_model, pt_model, input_np, atol=1e-6):
    """Run the same input through both models and compare outputs.

    Parameters
    ----------
    nf_model : NeuralForge Module
    pt_model : PyTorch Module
    input_np : ndarray  (the raw input data)
    atol : absolute tolerance for passing

    Returns
    -------
    NumericalComparisonReport
    """
    torch = _check_torch()

    nf_model.eval()
    pt_model.eval()

    nf_out = nf_model(Tensor(input_np)).data
    pt_out = pt_model(torch.tensor(input_np, dtype=torch.float64)).detach().numpy()

    diff = np.abs(nf_out - pt_out)
    report = NumericalComparisonReport(
        forward_max_diff=float(diff.max()),
        forward_mean_diff=float(diff.mean()),
        forward_pass=bool(diff.max() < atol),
    )
    return report


# ---------------------------------------------------------------------------
# Backward parity comparison
# ---------------------------------------------------------------------------

def compare_backward(nf_model, pt_model, input_np, target_np,
                     nf_loss_fn, pt_loss_fn, atol_fwd=1e-6, atol_bwd=1e-5):
    """Run forward + backward on both models and compare all gradients.

    Parameters
    ----------
    nf_model, pt_model : the two models (weights must already match)
    input_np : ndarray
    target_np : ndarray of targets
    nf_loss_fn : NeuralForge loss function
    pt_loss_fn : PyTorch loss function
    """
    torch = _check_torch()

    # --- NeuralForge ---
    nf_model.train()
    nf_model.zero_grad()
    nf_out = nf_model(Tensor(input_np, requires_grad=False))
    nf_loss = nf_loss_fn(nf_out, target_np)
    nf_loss.backward()

    # --- PyTorch ---
    pt_model.train()
    pt_model.zero_grad()
    pt_input = torch.tensor(input_np, dtype=torch.float64, requires_grad=False)
    pt_out = pt_model(pt_input)
    pt_loss = pt_loss_fn(pt_out, torch.tensor(target_np, dtype=torch.long))
    pt_loss.backward()

    # --- Compare ---
    fwd_diff = np.abs(nf_out.data - pt_out.detach().numpy())
    report = NumericalComparisonReport(
        forward_max_diff=float(fwd_diff.max()),
        forward_mean_diff=float(fwd_diff.mean()),
        forward_pass=bool(fwd_diff.max() < atol_fwd),
    )

    nf_params = dict(nf_model.named_parameters())
    pt_params = dict(pt_model.named_parameters())

    all_ok = True
    for name in nf_params:
        if name not in pt_params:
            continue
        nf_grad = nf_params[name].grad
        pt_grad = pt_params[name].grad
        if nf_grad is None or pt_grad is None:
            continue
        diff = np.abs(nf_grad - pt_grad.detach().numpy())
        report.backward_max_diff[name] = float(diff.max())
        report.backward_mean_diff[name] = float(diff.mean())
        if diff.max() >= atol_bwd:
            all_ok = False

    report.backward_pass = all_ok
    return report
