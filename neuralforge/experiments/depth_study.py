"""Gradient norm per layer in MLPs of different depth.

Compares no normalization, BatchNorm and LayerNorm at initialization, on random
data, after one backward pass. experiments/depth_gradients.py saves five seeds.
"""

import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def first_and_last(grad_norms):
    """Return the gradient norms of the first and last linear layer, by layer number."""
    layers = {}
    for name, norm in grad_norms.items():
        match = re.fullmatch(r"linear_(\d+)\.weight", name)
        if match:
            layers[int(match.group(1))] = norm
    return layers[min(layers)], layers[max(layers)]


def run_depth_study(
    input_dim=784, hidden_dim=128, output_dim=10, depths=None, batch_size=64, seed=42, verbose=True
):
    """Run the depth study.

    Parameters
    ----------
    input_dim, hidden_dim, output_dim : int
    depths : list of int — network depths to test
    batch_size : int
    seed : int, for the initial weights

    Returns
    -------
    results : dict of {
        "no_norm": {depth: {layer_name: grad_norm}},
        "batchnorm": {depth: {layer_name: grad_norm}},
        "layernorm": {depth: {layer_name: grad_norm}},
    }
    """
    from ..nn import BatchNorm1d, CrossEntropyLoss, LayerNorm, Linear, Module, ReLU
    from ..tensor import Tensor

    if depths is None:
        depths = [2, 4, 8, 16, 32]

    results = {"no_norm": {}, "batchnorm": {}, "layernorm": {}}
    criterion = CrossEntropyLoss()

    x = np.random.randn(batch_size, input_dim)
    y = np.random.randint(0, output_dim, size=batch_size)

    for depth in depths:
        if verbose:
            print(f"\n--- Depth {depth} ---")

        for norm_type in ["no_norm", "batchnorm", "layernorm"]:
            np.random.seed(seed)

            class DeepMLP(Module):
                def __init__(self):
                    super().__init__()
                    self.layers = []
                    self.norms = []

                    dims = [input_dim] + [hidden_dim] * (depth - 1) + [output_dim]
                    for i in range(len(dims) - 1):
                        layer = Linear(dims[i], dims[i + 1])
                        setattr(self, f"linear_{i}", layer)
                        self.layers.append(layer)

                        if i < len(dims) - 2 and norm_type != "no_norm":
                            if norm_type == "batchnorm":
                                norm = BatchNorm1d(dims[i + 1])
                            else:
                                norm = LayerNorm(dims[i + 1])
                            setattr(self, f"norm_{i}", norm)
                            self.norms.append(norm)
                        else:
                            self.norms.append(None)

                    self._relu = ReLU()

                def forward(self, x_in):
                    for i, (layer, norm) in enumerate(zip(self.layers, self.norms)):
                        x_in = layer(x_in)
                        if i < len(self.layers) - 1:
                            if norm is not None:
                                x_in = norm(x_in)
                            x_in = self._relu(x_in)
                    return x_in

            model = DeepMLP()
            model.train()
            model.zero_grad()

            logits = model(Tensor(x))
            loss = criterion(logits, y)
            loss.backward()

            grad_norms = {}
            for name, p in model.named_parameters():
                if p.grad is not None and "weight" in name:
                    grad_norms[name] = float(np.linalg.norm(p.grad))

            results[norm_type][depth] = grad_norms

            if verbose:
                first, last = first_and_last(grad_norms)
                print(
                    f"  {norm_type:12s}: first_layer_grad={first:.2e}  "
                    f"last_layer_grad={last:.2e}  ratio={first / (last + 1e-30):.1e}"
                )

    if verbose:
        print(f"\n{'=' * 70}")
        print(f"{'DEPTH STUDY SUMMARY':^70s}")
        print(f"{'=' * 70}")
        print(
            f"\n{'Depth':>6s}  {'No Norm (first/last)':>25s}  "
            f"{'BatchNorm':>25s}  {'LayerNorm':>25s}"
        )
        print(f"{'-' * 85}")
        for d in depths:
            parts = []
            for nt in ["no_norm", "batchnorm", "layernorm"]:
                first, last = first_and_last(results[nt][d])
                parts.append(f"{first:.1e} / {last:.1e}")
            print(f"{d:6d}  {parts[0]:>25s}  {parts[1]:>25s}  {parts[2]:>25s}")

    return results
