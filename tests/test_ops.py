"""Numerical gradient checking for every differentiable operation."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from neuralforge import ops
from neuralforge.tensor import Tensor

# ---------------------------------------------------------------------------
# Gradient-check utility
# ---------------------------------------------------------------------------


def gradient_check(fn, inputs, eps=1e-7, rtol=1e-5):
    """Compare autograd analytical gradients with finite-difference numerical
    gradients for every input that requires grad.

    Parameters
    ----------
    fn : callable(*Tensor) -> Tensor
    inputs : list of Tensor (must have requires_grad=True)
    eps : perturbation size
    rtol : max allowed relative error
    """
    for inp in inputs:
        inp.grad = None
    out = fn(*inputs)
    scalar = out.sum()
    scalar.backward()

    for idx, inp in enumerate(inputs):
        if not inp.requires_grad:
            continue
        analytical = inp.grad.copy()
        numerical = np.zeros_like(inp.data)

        it = np.nditer(inp.data, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            mi = it.multi_index
            old = inp.data[mi]

            inp.data[mi] = old + eps
            fpos = fn(*inputs).data.sum()

            inp.data[mi] = old - eps
            fneg = fn(*inputs).data.sum()

            numerical[mi] = (fpos - fneg) / (2 * eps)
            inp.data[mi] = old
            it.iternext()

        denom = np.maximum(np.abs(analytical), np.abs(numerical)) + 1e-10
        rel = np.abs(analytical - numerical) / denom
        max_err = rel.max()
        assert max_err < rtol, (
            f"Input {idx}: max relative error {max_err:.2e} exceeds {rtol}. "
            f"analytical:\n{analytical}\nnumerical:\n{numerical}"
        )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestArithmetic:
    def test_add(self):
        a = Tensor(np.random.randn(3, 4), requires_grad=True)
        b = Tensor(np.random.randn(3, 4), requires_grad=True)
        gradient_check(lambda a, b: a + b, [a, b])

    def test_add_broadcast(self):
        a = Tensor(np.random.randn(3, 4), requires_grad=True)
        b = Tensor(np.random.randn(4), requires_grad=True)
        gradient_check(lambda a, b: a + b, [a, b])

    def test_mul(self):
        a = Tensor(np.random.randn(3, 4), requires_grad=True)
        b = Tensor(np.random.randn(3, 4), requires_grad=True)
        gradient_check(lambda a, b: a * b, [a, b])

    def test_mul_broadcast(self):
        a = Tensor(np.random.randn(3, 4), requires_grad=True)
        b = Tensor(np.random.randn(1, 4), requires_grad=True)
        gradient_check(lambda a, b: a * b, [a, b])

    def test_sub(self):
        a = Tensor(np.random.randn(3, 4), requires_grad=True)
        b = Tensor(np.random.randn(3, 4), requires_grad=True)
        gradient_check(lambda a, b: a - b, [a, b])

    def test_div(self):
        a = Tensor(np.random.randn(3, 4), requires_grad=True)
        b = Tensor(np.random.rand(3, 4) + 0.5, requires_grad=True)
        gradient_check(lambda a, b: a / b, [a, b])

    def test_neg(self):
        a = Tensor(np.random.randn(3, 4), requires_grad=True)
        gradient_check(lambda a: -a, [a])

    def test_pow(self):
        a = Tensor(np.random.rand(3, 4) + 0.1, requires_grad=True)
        gradient_check(lambda a: a**2.5, [a])


class TestMatmul:
    def test_2d(self):
        a = Tensor(np.random.randn(3, 4), requires_grad=True)
        b = Tensor(np.random.randn(4, 5), requires_grad=True)
        gradient_check(lambda a, b: a @ b, [a, b])

    def test_batched(self):
        a = Tensor(np.random.randn(2, 3, 4), requires_grad=True)
        b = Tensor(np.random.randn(2, 4, 5), requires_grad=True)
        gradient_check(lambda a, b: a @ b, [a, b])

    def test_4d_attention_style(self):
        a = Tensor(np.random.randn(2, 2, 3, 4), requires_grad=True)
        b = Tensor(np.random.randn(2, 2, 4, 3), requires_grad=True)
        gradient_check(lambda a, b: a @ b, [a, b])

    def test_1d_dot(self):
        a = Tensor(np.random.randn(5), requires_grad=True)
        b = Tensor(np.random.randn(5), requires_grad=True)
        gradient_check(lambda a, b: a @ b, [a, b])

    def test_1d_times_2d(self):
        a = Tensor(np.random.randn(4), requires_grad=True)
        b = Tensor(np.random.randn(4, 5), requires_grad=True)
        gradient_check(lambda a, b: a @ b, [a, b])

    def test_2d_times_1d(self):
        a = Tensor(np.random.randn(3, 4), requires_grad=True)
        b = Tensor(np.random.randn(4), requires_grad=True)
        gradient_check(lambda a, b: a @ b, [a, b])


class TestReductions:
    def test_sum_all(self):
        a = Tensor(np.random.randn(3, 4), requires_grad=True)
        gradient_check(lambda a: a.sum(), [a])

    def test_sum_axis(self):
        a = Tensor(np.random.randn(3, 4), requires_grad=True)
        gradient_check(lambda a: a.sum(axis=1), [a])

    def test_mean_all(self):
        a = Tensor(np.random.randn(3, 4), requires_grad=True)
        gradient_check(lambda a: a.mean(), [a])

    def test_mean_axis(self):
        a = Tensor(np.random.randn(3, 4), requires_grad=True)
        gradient_check(lambda a: a.mean(axis=0), [a])

    def test_mean_multi_axis(self):
        a = Tensor(np.random.randn(2, 3, 4, 5), requires_grad=True)
        gradient_check(lambda a: a.mean(axis=(2, 3)), [a])

    def test_max_all(self):
        a = Tensor(np.random.randn(3, 4), requires_grad=True)
        gradient_check(lambda a: a.max(), [a])

    def test_max_axis(self):
        a = Tensor(np.random.randn(3, 4), requires_grad=True)
        gradient_check(lambda a: a.max(axis=1), [a])


class TestShape:
    def test_reshape(self):
        a = Tensor(np.random.randn(3, 4), requires_grad=True)
        gradient_check(lambda a: a.reshape(12), [a])

    def test_transpose_2d(self):
        a = Tensor(np.random.randn(3, 4), requires_grad=True)
        gradient_check(lambda a: a.transpose(), [a])

    def test_transpose_perm(self):
        a = Tensor(np.random.randn(2, 3, 4), requires_grad=True)
        gradient_check(lambda a: a.transpose(0, 2, 1), [a])

    def test_flatten(self):
        a = Tensor(np.random.randn(2, 3, 4), requires_grad=True)
        gradient_check(lambda a: a.flatten(), [a])

    def test_slice(self):
        a = Tensor(np.random.randn(5, 4), requires_grad=True)
        gradient_check(lambda a: a[1:3, :2], [a])


class TestActivations:
    def test_relu(self):
        a = Tensor(np.random.randn(4, 5), requires_grad=True)
        gradient_check(lambda a: a.relu(), [a])

    def test_sigmoid(self):
        a = Tensor(np.random.randn(4, 5), requires_grad=True)
        gradient_check(lambda a: a.sigmoid(), [a])

    def test_tanh(self):
        a = Tensor(np.random.randn(4, 5), requires_grad=True)
        gradient_check(lambda a: a.tanh(), [a])

    def test_gelu(self):
        a = Tensor(np.random.randn(4, 5), requires_grad=True)
        gradient_check(lambda a: a.gelu(), [a])

    def test_exp(self):
        a = Tensor(np.random.randn(4, 5) * 0.5, requires_grad=True)
        gradient_check(lambda a: a.exp(), [a])

    def test_log(self):
        a = Tensor(np.random.rand(4, 5) + 0.1, requires_grad=True)
        gradient_check(lambda a: a.log(), [a])

    def test_softmax(self):
        a = Tensor(np.random.randn(3, 5), requires_grad=True)
        w = np.random.randn(3, 5)  # fixed weights so sum isn't trivially 1
        gradient_check(lambda a: (a.softmax(axis=-1) * Tensor(w)).sum(), [a])

    def test_log_softmax(self):
        a = Tensor(np.random.randn(3, 5), requires_grad=True)
        gradient_check(lambda a: a.log_softmax(axis=-1), [a])


class TestConv:
    def test_conv2d_grad(self):
        x = Tensor(np.random.randn(2, 1, 6, 6), requires_grad=True)
        w = Tensor(np.random.randn(2, 1, 3, 3), requires_grad=True)
        b = Tensor(np.zeros(2), requires_grad=True)
        gradient_check(
            lambda x, w, b: ops.conv2d_forward(x, w, b, stride=1, padding=0),
            [x, w, b],
        )

    def test_conv2d_with_padding(self):
        x = Tensor(np.random.randn(1, 1, 5, 5), requires_grad=True)
        w = Tensor(np.random.randn(1, 1, 3, 3), requires_grad=True)
        b = Tensor(np.zeros(1), requires_grad=True)
        gradient_check(
            lambda x, w, b: ops.conv2d_forward(x, w, b, stride=1, padding=1),
            [x, w, b],
        )


class TestEmbedding:
    def test_embedding_grad(self):
        w = Tensor(np.random.randn(10, 4), requires_grad=True)
        idx = np.array([0, 3, 7, 2])
        gradient_check(lambda w: ops.embedding_lookup(w, idx), [w])


class TestComposite:
    """Test gradient flow through composed operations (the chain rule)."""

    def test_linear_relu_sum(self):
        x = Tensor(np.random.randn(4, 3), requires_grad=True)
        w = Tensor(np.random.randn(3, 5), requires_grad=True)
        b = Tensor(np.random.randn(5), requires_grad=True)

        def fn(x, w, b):
            return ((x @ w + b).relu()).sum()

        gradient_check(fn, [x, w, b])

    def test_fan_out(self):
        """Same tensor used twice -- gradients must accumulate correctly."""
        a = Tensor(np.random.randn(3, 4), requires_grad=True)

        def fn(a):
            return (a * a).sum()  # d/da = 2a

        gradient_check(fn, [a])

    def test_softmax_cross_entropy(self):
        logits = Tensor(np.random.randn(4, 5), requires_grad=True)
        targets = np.array([0, 2, 4, 1])

        def fn(logits):
            log_p = logits.log_softmax(axis=-1)
            nll = log_p[np.arange(4), targets]
            return nll.sum() * (-1.0 / 4)

        gradient_check(fn, [logits])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
