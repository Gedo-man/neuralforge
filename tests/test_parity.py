"""Cross-validate NeuralForge forward/backward outputs against PyTorch.

Requires PyTorch installed (reference only).
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

torch = pytest.importorskip("torch")  # skip if torch is not installed

import neuralforge as nf
from neuralforge import nn as nfnn


def _to_nf(arr, requires_grad=True):
    return nf.Tensor(arr.copy(), requires_grad=requires_grad)


def _to_torch(arr, requires_grad=True):
    return torch.tensor(arr, dtype=torch.float64, requires_grad=requires_grad)


# ---- forward parity ----


class TestForwardParity:
    def test_linear(self):
        np.random.seed(0)
        x_np = np.random.randn(4, 8)
        w_np = np.random.randn(5, 8)
        b_np = np.random.randn(5)

        x_nf = _to_nf(x_np)
        w_nf = _to_nf(w_np)
        b_nf = _to_nf(b_np)
        out_nf = (x_nf @ w_nf.transpose() + b_nf).data

        x_pt = _to_torch(x_np)
        out_pt = torch.nn.functional.linear(x_pt, _to_torch(w_np), _to_torch(b_np)).detach().numpy()

        assert np.allclose(out_nf, out_pt, atol=1e-6), (
            f"Max diff: {np.max(np.abs(out_nf - out_pt))}"
        )

    def test_softmax(self):
        np.random.seed(1)
        x_np = np.random.randn(4, 10)
        nf_out = nf.Tensor(x_np).softmax(axis=-1).data
        pt_out = torch.softmax(_to_torch(x_np, False), dim=-1).numpy()
        assert np.allclose(nf_out, pt_out, atol=1e-6)

    def test_log_softmax(self):
        np.random.seed(2)
        x_np = np.random.randn(4, 10)
        nf_out = nf.Tensor(x_np).log_softmax(axis=-1).data
        pt_out = torch.log_softmax(_to_torch(x_np, False), dim=-1).numpy()
        assert np.allclose(nf_out, pt_out, atol=1e-6)

    def test_relu(self):
        x_np = np.random.randn(5, 5)
        nf_out = nf.Tensor(x_np).relu().data
        pt_out = torch.relu(_to_torch(x_np, False)).numpy()
        assert np.allclose(nf_out, pt_out, atol=1e-10)

    def test_sigmoid(self):
        x_np = np.random.randn(4, 4)
        nf_out = nf.Tensor(x_np).sigmoid().data
        pt_out = torch.sigmoid(_to_torch(x_np, False)).numpy()
        assert np.allclose(nf_out, pt_out, atol=1e-10)


# ---- backward parity ----


class TestBackwardParity:
    def test_linear_backward(self):
        np.random.seed(10)
        x_np = np.random.randn(4, 8)
        w_np = np.random.randn(5, 8)
        b_np = np.random.randn(5)

        # NeuralForge
        x_nf = _to_nf(x_np)
        w_nf = _to_nf(w_np)
        b_nf = _to_nf(b_np)
        out_nf = (x_nf @ w_nf.transpose() + b_nf).sum()
        out_nf.backward()

        # PyTorch
        x_pt = _to_torch(x_np)
        w_pt = _to_torch(w_np)
        b_pt = _to_torch(b_np)
        out_pt = (x_pt @ w_pt.T + b_pt).sum()
        out_pt.backward()

        assert np.allclose(x_nf.grad, x_pt.grad.numpy(), atol=1e-5)
        assert np.allclose(w_nf.grad, w_pt.grad.numpy(), atol=1e-5)
        assert np.allclose(b_nf.grad, b_pt.grad.numpy(), atol=1e-5)

    def test_cross_entropy_backward(self):
        np.random.seed(20)
        logits_np = np.random.randn(8, 10)
        targets = np.array([0, 3, 5, 2, 9, 1, 7, 4])

        # NeuralForge
        logits_nf = _to_nf(logits_np)
        loss_nf = nfnn.CrossEntropyLoss()(logits_nf, targets)
        loss_nf.backward()

        # PyTorch
        logits_pt = _to_torch(logits_np)
        loss_pt = torch.nn.CrossEntropyLoss()(logits_pt, torch.tensor(targets))
        loss_pt.backward()

        assert np.allclose(logits_nf.grad, logits_pt.grad.numpy(), atol=1e-5), (
            f"Max diff: {np.max(np.abs(logits_nf.grad - logits_pt.grad.numpy()))}"
        )

    def test_softmax_backward(self):
        np.random.seed(30)
        x_np = np.random.randn(4, 6)

        x_nf = _to_nf(x_np)
        (x_nf.softmax(axis=-1).sum()).backward()

        x_pt = _to_torch(x_np)
        (torch.softmax(x_pt, dim=-1).sum()).backward()

        assert np.allclose(x_nf.grad, x_pt.grad.numpy(), atol=1e-6)

    def test_gelu_backward(self):
        np.random.seed(40)
        x_np = np.random.randn(4, 5)

        x_nf = _to_nf(x_np)
        x_nf.gelu().sum().backward()

        x_pt = _to_torch(x_np)
        torch.nn.functional.gelu(x_pt, approximate="tanh").sum().backward()

        assert np.allclose(x_nf.grad, x_pt.grad.numpy(), atol=1e-5)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
