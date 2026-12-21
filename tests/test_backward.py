"""Graph-traversal tests for Tensor.backward()."""

import sys

import numpy as np

from neuralforge.tensor import Tensor


def test_backward_on_graph_deeper_than_recursion_limit():
    depth = sys.getrecursionlimit() * 5
    x = Tensor(np.array([2.0]), requires_grad=True)
    y = x
    for _ in range(depth):
        y = y + 1.0
    y.sum().backward()
    np.testing.assert_allclose(x.grad, [1.0])


def test_backward_accumulates_over_shared_nodes():
    # z = a * b with a = x^2 and b = a + x, so z = x^4 + x^3 and dz/dx = 4x^3 + 3x^2.
    x = Tensor(np.array([3.0]), requires_grad=True)
    a = x * x
    b = a + x
    (a * b).sum().backward()
    np.testing.assert_allclose(x.grad, [4 * 27.0 + 3 * 9.0])


def test_backward_same_parent_used_twice():
    x = Tensor(np.array([5.0]), requires_grad=True)
    (x * x).sum().backward()
    np.testing.assert_allclose(x.grad, [10.0])
