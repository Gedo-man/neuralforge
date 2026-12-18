"""Hessian analysis — second-order geometry of the loss landscape.

Provides:
  - Hessian-vector products via finite differences (no second-order autograd needed)
  - Power iteration for top Hessian eigenvalue (spectral norm / max curvature)
  - Stochastic Lanczos quadrature for Hessian spectrum approximation
  - Hutchinson's trace estimator for tr(H) — average curvature
  - Sharpness metrics: epsilon-sharpness (Keskar et al., 2017)

Formal derivations: HVP formula, Hutchinson unbiasedness, etc. — see docs/DERIVATIONS.md §3, §4.

References:
  - Pearlmutter, 1994: "Fast exact multiplication by the Hessian"
  - Ghorbani et al., 2019: "An investigation into neural net optimization via Hessian eigenvalue density"
  - Yao et al., 2020: "PyHessian: Neural Networks Through the Lens of the Hessian"
"""

import numpy as np

from ..tensor import Tensor


def _flatten_params(model):
    """Return (flat_vector, shapes, param_list) for all model parameters."""
    params = list(model.parameters())
    shapes = [p.data.shape for p in params]
    flat = np.concatenate([p.data.ravel() for p in params])
    return flat, shapes, params


def _flatten_grads(model):
    """Return flat gradient vector."""
    grads = []
    for p in model.parameters():
        if p.grad is not None:
            grads.append(p.grad.ravel())
        else:
            grads.append(np.zeros(p.data.size))
    return np.concatenate(grads)


def _set_params(params, flat, shapes):
    """Load a flat vector back into model parameters."""
    offset = 0
    for p, s in zip(params, shapes):
        size = int(np.prod(s))
        p.data = flat[offset : offset + size].reshape(s).copy()
        offset += size


def _compute_grad(model, loss_fn, x, y, params, shapes):
    """Forward + backward, return flat gradient vector."""
    model.zero_grad()
    logits = model(Tensor(x))
    loss = loss_fn(logits, y)
    loss.backward()
    return _flatten_grads(model), loss.item()


def hvp_finite_diff(model, loss_fn, x, y, vector, eps=1e-4):
    """Hessian-vector product via finite differences.

    Hv ≈ (∇f(θ + εv) - ∇f(θ - εv)) / 2ε

    This avoids computing the full Hessian (O(n²) memory).
    Cost: 2 forward+backward passes.

    Parameters
    ----------
    model : nn.Module
    loss_fn : callable(logits, targets) -> Tensor
    x, y : data batch (numpy arrays)
    vector : numpy array, same size as flattened parameters
    eps : perturbation scale

    Returns
    -------
    hv : numpy array — the Hessian-vector product H @ v
    """
    theta, shapes, params = _flatten_params(model)
    v = np.asarray(vector, dtype=theta.dtype)
    # Hv ≈ (∇L(θ + εv) − ∇L(θ − εv)) / (2ε); caller typically passes unit-norm v for stability

    # θ + εv
    _set_params(params, theta + eps * v, shapes)
    g_plus, _ = _compute_grad(model, loss_fn, x, y, params, shapes)

    # θ - εv
    _set_params(params, theta - eps * v, shapes)
    g_minus, _ = _compute_grad(model, loss_fn, x, y, params, shapes)

    # restore
    _set_params(params, theta, shapes)

    return (g_plus - g_minus) / (2 * eps)


def top_hessian_eigenvalue(model, loss_fn, x, y, n_iter=50, tol=1e-6):
    """Estimate the top eigenvalue of the Hessian via power iteration.

    The top eigenvalue λ_max indicates the maximum curvature of the loss
    surface. Large λ_max → sharp minimum → potential generalization issues.

    Parameters
    ----------
    n_iter : max iterations
    tol : convergence threshold

    Returns
    -------
    eigenvalue : float
    eigenvector : numpy array (flattened parameter space)
    convergence_history : list of eigenvalue estimates per iteration
    """
    theta, shapes, params = _flatten_params(model)
    n = len(theta)

    v = np.random.randn(n)
    v = v / np.linalg.norm(v)

    eigenvalue = 0.0
    history = []

    for i in range(n_iter):
        hv = hvp_finite_diff(model, loss_fn, x, y, v)

        new_eigenvalue = float(np.dot(v, hv))
        history.append(new_eigenvalue)

        v_new = hv / (np.linalg.norm(hv) + 1e-30)

        if abs(new_eigenvalue - eigenvalue) < tol * (abs(eigenvalue) + 1e-10):
            eigenvalue = new_eigenvalue
            v = v_new
            break

        eigenvalue = new_eigenvalue
        v = v_new

    return eigenvalue, v, history


def hessian_spectrum(model, loss_fn, x, y, n_eigenvalues=10, lanczos_iter=50):
    """Approximate top-k eigenvalues of the Hessian via Lanczos iteration.

    The Lanczos algorithm builds a tridiagonal matrix whose eigenvalues
    approximate the extremal eigenvalues of the Hessian. This gives the
    "spectral shape" of the loss landscape: bulk eigenvalues near zero,
    outliers indicating sharp directions.

    Returns
    -------
    eigenvalues : numpy array of approximate eigenvalues (sorted descending)
    """
    theta, shapes, params = _flatten_params(model)
    n = len(theta)
    k = min(lanczos_iter, n)

    alphas = np.zeros(k)
    betas = np.zeros(k)

    q = np.random.randn(n)
    q = q / np.linalg.norm(q)
    q_prev = np.zeros(n)

    Q = np.zeros((n, k))
    Q[:, 0] = q

    for j in range(k):
        w = hvp_finite_diff(model, loss_fn, x, y, q)

        alphas[j] = np.dot(q, w)
        w = w - alphas[j] * q
        if j > 0:
            w = w - betas[j - 1] * q_prev

        # re-orthogonalize against all previous Lanczos vectors
        for prev in range(j + 1):
            w = w - np.dot(Q[:, prev], w) * Q[:, prev]

        beta = np.linalg.norm(w)
        if beta < 1e-12:
            k = j + 1
            alphas = alphas[:k]
            betas = betas[:k]
            break

        betas[j] = beta
        q_prev = q.copy()
        q = w / beta
        if j + 1 < k:
            Q[:, j + 1] = q

    T = np.diag(alphas[:k])
    for j in range(k - 1):
        T[j, j + 1] = betas[j]
        T[j + 1, j] = betas[j]

    eigvals = np.linalg.eigvalsh(T)
    eigvals = np.sort(eigvals)[::-1]

    return eigvals[: min(n_eigenvalues, len(eigvals))]


def hutchinson_trace(model, loss_fn, x, y, n_samples=20):
    """Estimate tr(H) using Hutchinson's stochastic trace estimator.

    tr(H) = E[z^T H z]  where z ~ Rademacher(±1)

    tr(H) = Σ_i λ_i is the sum of all eigenvalues — the average curvature
    across all parameter directions. High trace → sharp in many directions.

    Returns
    -------
    trace_estimate : float
    std_estimate : float — standard deviation of the estimate
    """
    theta, shapes, params = _flatten_params(model)
    n = len(theta)

    estimates = []
    for _ in range(n_samples):
        z = np.random.choice([-1.0, 1.0], size=n)
        hz = hvp_finite_diff(model, loss_fn, x, y, z)
        estimates.append(float(np.dot(z, hz)))

    return float(np.mean(estimates)), float(np.std(estimates) / np.sqrt(n_samples))


def epsilon_sharpness(model, loss_fn, x, y, epsilon=1e-3, n_directions=20):
    """Measure epsilon-sharpness (Keskar et al., 2017).

    Sharpness = max_{||δ|| < ε} [f(θ + δ) - f(θ)] / (1 + f(θ))

    Approximated by sampling random directions within the epsilon-ball.
    Higher sharpness → less generalizable minimum.

    Returns
    -------
    sharpness : float
    loss_at_theta : float — loss at current parameters
    worst_direction_loss : float — maximum loss found in the epsilon-ball
    """
    theta, shapes, params = _flatten_params(model)
    n = len(theta)

    # loss at current parameters
    _set_params(params, theta, shapes)
    model.eval()
    logits = model(Tensor(x))
    loss_0 = loss_fn(logits, y).item()

    max_loss = loss_0
    for _ in range(n_directions):
        delta = np.random.randn(n)
        delta = delta / np.linalg.norm(delta) * epsilon * np.linalg.norm(theta)

        _set_params(params, theta + delta, shapes)
        logits = model(Tensor(x))
        loss_d = loss_fn(logits, y).item()
        max_loss = max(max_loss, loss_d)

    # restore
    _set_params(params, theta, shapes)

    sharpness = (max_loss - loss_0) / (1.0 + abs(loss_0))
    return sharpness, loss_0, max_loss


class HessianAnalyzer:
    """High-level interface for Hessian-based loss landscape analysis.

    Usage
    -----
    analyzer = HessianAnalyzer(model, loss_fn)
    report = analyzer.full_report(x_batch, y_batch)
    """

    def __init__(self, model, loss_fn):
        self.model = model
        self.loss_fn = loss_fn

    def full_report(
        self, x, y, n_eigenvalues=10, n_trace_samples=20, sharpness_eps=1e-3, verbose=True
    ):
        """Run all Hessian analyses and return a comprehensive report."""
        results = {}

        if verbose:
            print("Computing top Hessian eigenvalue (power iteration)...")
        lam_max, _, eig_hist = top_hessian_eigenvalue(self.model, self.loss_fn, x, y)
        results["top_eigenvalue"] = lam_max
        results["eigenvalue_convergence"] = eig_hist

        if verbose:
            print(f"  λ_max = {lam_max:.6f}")
            print(f"  Converged in {len(eig_hist)} iterations")

        if verbose:
            print("Computing Hessian spectrum (Lanczos)...")
        spectrum = hessian_spectrum(
            self.model,
            self.loss_fn,
            x,
            y,
            n_eigenvalues=n_eigenvalues,
            lanczos_iter=max(n_eigenvalues * 3, 30),
        )
        results["spectrum"] = spectrum

        if verbose:
            print(f"  Top eigenvalues: {spectrum[:5].round(4)}")
            ratio = spectrum[0] / (abs(spectrum[-1]) + 1e-30)
            print(f"  Spectral ratio λ_max/λ_min: {ratio:.1f}")

        if verbose:
            print("Estimating tr(H) (Hutchinson)...")
        trace, trace_std = hutchinson_trace(
            self.model, self.loss_fn, x, y, n_samples=n_trace_samples
        )
        results["trace"] = trace
        results["trace_std"] = trace_std

        if verbose:
            print(f"  tr(H) ≈ {trace:.4f} ± {trace_std:.4f}")

        if verbose:
            print("Computing epsilon-sharpness...")
        sharp, loss_0, worst_loss = epsilon_sharpness(
            self.model, self.loss_fn, x, y, epsilon=sharpness_eps
        )
        results["sharpness"] = sharp
        results["loss_at_minimum"] = loss_0
        results["worst_perturbed_loss"] = worst_loss

        if verbose:
            print(f"  ε-sharpness = {sharp:.6f}")
            print(f"  Loss at θ: {loss_0:.4f},  worst in ε-ball: {worst_loss:.4f}")

        n_params = sum(p.data.size for p in self.model.parameters())
        results["n_params"] = n_params
        results["trace_per_param"] = trace / n_params

        if verbose:
            print(f"\n{'=' * 60}")
            print("  HESSIAN ANALYSIS SUMMARY")
            print(f"{'=' * 60}")
            print(f"  Parameters:           {n_params:,}")
            print(f"  λ_max (max curvature): {lam_max:.6f}")
            print(f"  tr(H) (avg curvature): {trace:.4f}")
            print(f"  tr(H)/n (per-param):   {trace / n_params:.6f}")
            print(f"  ε-sharpness:           {sharp:.6f}")
            bulk = spectrum[spectrum > 0.01 * spectrum[0]]
            print(f"  Outlier eigenvalues:   {len(bulk)} of {len(spectrum)}")
            print(f"{'=' * 60}")

        return results
