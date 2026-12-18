"""Research-grade metrics that go beyond standard training curves.

Provides:
  - Gradient noise scale (McCandlish et al., 2018)
  - Neural collapse metrics (Papyan et al., 2020)
  - Effective rank of weight matrices (Roy & Vetterli, 2007)

These are the metrics that separate a tutorial from a systems research project.
"""

import numpy as np
from ..tensor import Tensor


# ---------------------------------------------------------------------------
# 1. Gradient Noise Scale (McCandlish et al., 2018)
# ---------------------------------------------------------------------------

def gradient_noise_scale(model, loss_fn, x, y, small_batch=16, large_batch=None,
                         n_samples=10):
    """Estimate the gradient noise scale B_noise = tr(Σ) / |G|².

    B_noise is the "critical batch size" — the batch size at which the
    gradient noise contributes as much as the signal. Below B_noise,
    larger batches give linear speedup. Above B_noise, you get diminishing
    returns. This is the key quantity from McCandlish et al., "An Empirical
    Model of Large-Batch Training" (2018).

    The estimation uses the relation:
      B_noise = B_small * (|G_large|² / |G_small|² - 1)
                / (1 - B_small/B_large)

    where G_small and G_large are gradient estimates at different batch sizes.

    Parameters
    ----------
    model : nn.Module
    loss_fn : callable(logits, targets) -> Tensor
    x, y : full dataset arrays
    small_batch : int — small batch size for gradient estimation
    large_batch : int or None — large batch size (defaults to len(x))
    n_samples : int — number of samples for averaging

    Returns
    -------
    b_noise : float — the gradient noise scale (critical batch size)
    g_signal : float — ||G||² (gradient signal)
    g_noise : float — tr(Σ) (gradient noise)
    """
    N = len(x)
    if large_batch is None:
        large_batch = min(N, small_batch * 8)

    B_s = small_batch
    B_l = large_batch

    small_grad_norms_sq = []
    large_grad_norms_sq = []

    for _ in range(n_samples):
        # small batch gradient
        idx_s = np.random.choice(N, B_s, replace=False)
        model.zero_grad()
        logits = model(Tensor(x[idx_s]))
        loss = loss_fn(logits, y[idx_s])
        loss.backward()
        g_s = np.concatenate([p.grad.ravel() for p in model.parameters()
                              if p.grad is not None])
        small_grad_norms_sq.append(float(np.dot(g_s, g_s)))

        # large batch gradient
        idx_l = np.random.choice(N, B_l, replace=False)
        model.zero_grad()
        logits = model(Tensor(x[idx_l]))
        loss = loss_fn(logits, y[idx_l])
        loss.backward()
        g_l = np.concatenate([p.grad.ravel() for p in model.parameters()
                              if p.grad is not None])
        large_grad_norms_sq.append(float(np.dot(g_l, g_l)))

    E_gs_sq = np.mean(small_grad_norms_sq)
    E_gl_sq = np.mean(large_grad_norms_sq)

    # Unbiased estimators:
    # E[||g_B||²] = ||G||² + tr(Σ)/B
    # So: ||G||² ≈ (B_l * E_gl_sq - B_s * E_gs_sq) / (B_l - B_s)
    #     tr(Σ)  ≈ B_s * B_l * (E_gs_sq - E_gl_sq) / (B_l - B_s)

    g_signal_sq = (B_l * E_gl_sq - B_s * E_gs_sq) / (B_l - B_s)
    g_noise = B_s * B_l * (E_gs_sq - E_gl_sq) / (B_l - B_s)

    g_signal_sq = max(g_signal_sq, 1e-30)
    g_noise = max(g_noise, 0.0)

    b_noise = g_noise / g_signal_sq

    return b_noise, g_signal_sq, g_noise


# ---------------------------------------------------------------------------
# 2. Neural Collapse Metrics (Papyan et al., 2020)
# ---------------------------------------------------------------------------

def neural_collapse_metrics(model, x, y, n_classes, feature_extractor=None):
    """Measure the four manifestations of neural collapse (NC1-NC4).

    Neural collapse (Papyan et al., 2020) describes the end-of-training
    phenomenon where:
      NC1: Within-class variability collapses to zero
      NC2: Class means converge to a simplex equiangular tight frame (ETF)
      NC3: Classifier weights align with class means
      NC4: Predictions simplify to nearest class-mean

    Parameters
    ----------
    model : nn.Module — the full model
    x, y : data arrays
    n_classes : int
    feature_extractor : callable or None
        If provided, extracts features from the penultimate layer.
        If None, uses all layers except the last Linear.

    Returns
    -------
    metrics : dict with NC1-NC4 measurements
    """
    if feature_extractor is not None:
        features = feature_extractor(Tensor(x)).data
    else:
        features = _extract_penultimate(model, x)

    N, d = features.shape

    # --- NC1: Within-class variability collapse ---
    global_mean = features.mean(axis=0)
    Sw = np.zeros((d, d))  # within-class scatter
    Sb = np.zeros((d, d))  # between-class scatter
    class_means = np.zeros((n_classes, d))
    class_counts = np.zeros(n_classes)

    for c in range(n_classes):
        mask = (y == c)
        if mask.sum() == 0:
            continue
        fc = features[mask]
        class_counts[c] = len(fc)
        class_means[c] = fc.mean(axis=0)

        centered = fc - class_means[c]
        Sw += centered.T @ centered

    for c in range(n_classes):
        if class_counts[c] == 0:
            continue
        diff = (class_means[c] - global_mean).reshape(-1, 1)
        Sb += class_counts[c] * (diff @ diff.T)

    Sw /= N
    Sb /= N

    # NC1 metric: tr(Sw @ Sb^+) — should approach zero
    Sb_pinv = np.linalg.pinv(Sb)
    nc1 = float(np.trace(Sw @ Sb_pinv)) / n_classes

    # --- NC2: Convergence to simplex ETF ---
    # Centered and normalized class means should form angles of -1/(K-1)
    centered_means = class_means - global_mean
    norms = np.linalg.norm(centered_means, axis=1, keepdims=True) + 1e-30
    normalized = centered_means / norms
    cos_matrix = normalized @ normalized.T
    K = n_classes

    # Ideal ETF: diagonal=1, off-diagonal=-1/(K-1)
    etf_ideal = np.eye(K) - np.ones((K, K)) / K
    etf_ideal = etf_ideal / np.linalg.norm(etf_ideal[0])  # normalize
    cos_ideal = np.eye(K) * 1.0 + (1 - np.eye(K)) * (-1.0 / (K - 1))
    nc2 = float(np.linalg.norm(cos_matrix - cos_ideal, 'fro') / K)

    # --- NC3: Classifier-feature alignment ---
    # Check if last layer weights align with class means
    last_weight = _get_last_weight(model)
    if last_weight is not None:
        w_norms = np.linalg.norm(last_weight, axis=1, keepdims=True) + 1e-30
        w_normalized = last_weight / w_norms
        m_norms = np.linalg.norm(centered_means, axis=1, keepdims=True) + 1e-30
        m_normalized = centered_means / m_norms

        if w_normalized.shape == m_normalized.shape:
            alignment = np.diag(w_normalized @ m_normalized.T)
            nc3 = float(1.0 - np.mean(alignment))
        else:
            nc3 = float('nan')
    else:
        nc3 = float('nan')

    # --- NC4: Nearest class-mean decision rule ---
    # What fraction of predictions match nearest class-mean?
    dists = np.zeros((N, n_classes))
    for c in range(n_classes):
        dists[:, c] = np.linalg.norm(features - class_means[c], axis=1)
    ncm_preds = np.argmin(dists, axis=1)
    ncm_accuracy = float(np.mean(ncm_preds == y))

    # Model's actual predictions
    model.eval()
    logits = model(Tensor(x)).data
    model_preds = np.argmax(logits, axis=1)
    model_accuracy = float(np.mean(model_preds == y))

    nc4 = float(np.mean(ncm_preds == model_preds))

    return {
        "NC1_within_class_variability": nc1,
        "NC2_etf_deviation": nc2,
        "NC3_classifier_alignment_error": nc3,
        "NC4_ncm_agreement": nc4,
        "ncm_accuracy": ncm_accuracy,
        "model_accuracy": model_accuracy,
        "class_mean_norms": norms.ravel().tolist(),
        "cos_matrix": cos_matrix,
    }


def _extract_penultimate(model, x):
    """Extract penultimate layer features by running forward and intercepting."""
    params = list(model.named_parameters())
    if not params:
        return model(Tensor(x)).data

    # Find the last weight matrix — features are the input to it
    last_linear = None
    for name, mod in _iter_modules(model):
        from ..nn.linear import Linear
        if isinstance(mod, Linear):
            last_linear = mod

    if last_linear is None:
        return model(Tensor(x)).data

    # Hook: replace the last linear's forward to capture input
    captured = {}
    original_forward = last_linear.forward

    def hooking_forward(inp):
        captured["features"] = inp.data.copy()
        return original_forward(inp)

    last_linear.forward = hooking_forward

    model.eval()
    model(Tensor(x))
    model.train()

    last_linear.forward = original_forward

    return captured.get("features", model(Tensor(x)).data)


def _get_last_weight(model):
    """Get the weight matrix of the last Linear layer."""
    last_w = None
    for name, p in model.named_parameters():
        if "weight" in name:
            last_w = p.data
    return last_w


def _iter_modules(model):
    """Recursively iterate over (name, module) pairs."""
    yield "", model
    if hasattr(model, "_modules"):
        for name, mod in model._modules.items():
            for sub_name, sub_mod in _iter_modules(mod):
                full = f"{name}.{sub_name}" if sub_name else name
                yield full, sub_mod


# ---------------------------------------------------------------------------
# 3. Effective Rank (Roy & Vetterli, 2007)
# ---------------------------------------------------------------------------

def effective_rank(matrix):
    """Compute effective rank of a matrix via Shannon entropy of singular values.

    erank(A) = exp(-Σ p_i log(p_i))  where p_i = σ_i / Σ σ_j

    Effective rank ∈ [1, min(m,n)]. It measures how many singular values
    carry significant energy. A matrix with erank ≈ 1 is nearly rank-1;
    erank ≈ min(m,n) means all singular values are equal (maximally diverse).

    Parameters
    ----------
    matrix : numpy array (2D)

    Returns
    -------
    erank : float
    singular_values : numpy array
    """
    if matrix.ndim != 2:
        raise ValueError("effective_rank requires a 2D matrix")

    sv = np.linalg.svd(matrix, compute_uv=False)
    sv = sv[sv > 1e-30]  # filter zeros

    if len(sv) == 0:
        return 0.0, np.array([])

    p = sv / sv.sum()
    entropy = -np.sum(p * np.log(p))
    return float(np.exp(entropy)), sv


def weight_effective_ranks(model):
    """Compute effective rank for every weight matrix in the model.

    Returns
    -------
    ranks : dict of {layer_name: (effective_rank, max_possible_rank)}
    """
    ranks = {}
    for name, p in model.named_parameters():
        if "weight" in name and p.data.ndim >= 2:
            w = p.data.reshape(p.data.shape[0], -1)
            er, _ = effective_rank(w)
            max_rank = min(w.shape)
            ranks[name] = (er, max_rank)
    return ranks
