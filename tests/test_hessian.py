"""Curvature tools checked on a loss whose Hessian is known exactly."""

import numpy as np

from neuralforge.analysis import hessian_spectrum, hutchinson_trace, top_hessian_eigenvalue
from neuralforge.nn import Linear, MSELoss


def test_curvature_of_linear_regression():
    # loss = mean((x w - y)^2) has Hessian 2 x^T x / n.
    x, y = np.random.randn(20, 3), np.random.randn(20, 1)
    model, loss = Linear(3, 1, bias=False), MSELoss()
    hessian = 2 * x.T @ x / len(x)
    eigenvalues = np.linalg.eigvalsh(hessian)[::-1]

    top, _, _ = top_hessian_eigenvalue(model, loss, x, y, n_iter=300, tol=1e-10)
    np.testing.assert_allclose(top, eigenvalues[0], rtol=1e-4)
    np.testing.assert_allclose(hessian_spectrum(model, loss, x, y), eigenvalues, rtol=1e-5)
    trace, error = hutchinson_trace(model, loss, x, y, n_samples=300)
    assert abs(trace - np.trace(hessian)) < 5 * error
