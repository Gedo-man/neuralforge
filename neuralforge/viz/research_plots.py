"""Research-grade visualizations for Hessian analysis, neural collapse,
attention dynamics, and optimization geometry.

These are the plots that belong in a paper, not a tutorial.
"""

import numpy as np

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


def _require_matplotlib():
    if not HAS_MPL:
        raise ImportError("matplotlib is required for visualization")


# ---------------------------------------------------------------------------
# 1. Hessian Spectrum
# ---------------------------------------------------------------------------

def plot_hessian_spectrum(eigenvalues, title="Hessian Eigenvalue Spectrum",
                          save_path=None):
    """Plot the eigenvalue distribution of the Hessian.

    Shows the spectral shape: bulk near zero with outlier eigenvalues
    indicating sharp directions. This is the key plot from
    Ghorbani et al. (2019) / Sagun et al. (2018).
    """
    _require_matplotlib()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    # Bar plot of eigenvalues
    colors = ['tab:red' if e > 0 else 'tab:blue' for e in eigenvalues]
    ax1.bar(range(len(eigenvalues)), eigenvalues, color=colors,
            edgecolor='black', linewidth=0.3)
    ax1.set_xlabel("Index (sorted descending)", fontsize=11)
    ax1.set_ylabel("Eigenvalue", fontsize=11)
    ax1.set_title("Top Hessian Eigenvalues", fontweight="bold")
    ax1.axhline(y=0, color='black', linewidth=0.5)
    ax1.grid(True, alpha=0.3, axis='y')

    # Log-scale magnitude
    abs_eigs = np.abs(eigenvalues)
    ax2.semilogy(range(len(abs_eigs)), abs_eigs, 'ko-', markersize=4)
    ax2.set_xlabel("Index", fontsize=11)
    ax2.set_ylabel("|Eigenvalue| (log scale)", fontsize=11)
    ax2.set_title("Eigenvalue Magnitudes", fontweight="bold")
    ax2.grid(True, alpha=0.3)

    if len(eigenvalues) > 1:
        ratio = eigenvalues[0] / (abs(eigenvalues[-1]) + 1e-30)
        bulk = eigenvalues[eigenvalues > 0.01 * eigenvalues[0]]
        ax1.text(0.95, 0.95,
                 f"λ_max={eigenvalues[0]:.3f}\n"
                 f"Outliers: {len(bulk)}/{len(eigenvalues)}\n"
                 f"Ratio: {ratio:.0f}x",
                 transform=ax1.transAxes, fontsize=9, va='top', ha='right',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# 2. Sharpness Comparison (SGD vs Adam vs SAM)
# ---------------------------------------------------------------------------

def plot_sharpness_comparison(results, title="Sharpness vs Generalization",
                               save_path=None):
    """Scatter plot of sharpness vs test accuracy for different optimizers.

    Parameters
    ----------
    results : dict of {optimizer_name: {"sharpness": float, "accuracy": float,
                                         "loss": list, ...}}
    """
    _require_matplotlib()

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    names = list(results.keys())
    colors = plt.cm.Set2(np.linspace(0, 1, len(names)))

    # Panel 1: Sharpness vs Accuracy scatter
    ax = axes[0]
    for i, (name, data) in enumerate(results.items()):
        ax.scatter(data["sharpness"], data["accuracy"] * 100,
                   s=120, color=colors[i], edgecolor='black',
                   linewidth=0.5, zorder=3, label=name)
    ax.set_xlabel("ε-Sharpness", fontsize=11)
    ax.set_ylabel("Test Accuracy (%)", fontsize=11)
    ax.set_title("Sharpness vs Generalization", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 2: Loss curves
    ax = axes[1]
    for i, (name, data) in enumerate(results.items()):
        if "loss" in data:
            losses = data["loss"]
            window = max(1, len(losses) // 50)
            smoothed = np.convolve(losses, np.ones(window) / window, mode='valid')
            ax.plot(smoothed, color=colors[i], linewidth=1.2, label=name)
    ax.set_xlabel("Step", fontsize=11)
    ax.set_ylabel("Loss (smoothed)", fontsize=11)
    ax.set_title("Training Loss", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Panel 3: Top eigenvalue comparison
    ax = axes[2]
    if all("top_eigenvalue" in d for d in results.values()):
        x_pos = range(len(names))
        eigenvalues = [results[n]["top_eigenvalue"] for n in names]
        ax.bar(x_pos, eigenvalues, color=colors[:len(names)],
               edgecolor='black', linewidth=0.5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(names, rotation=20, ha='right', fontsize=9)
        ax.set_ylabel("λ_max (Hessian)", fontsize=11)
        ax.set_title("Max Curvature at Convergence", fontweight="bold")
        ax.grid(True, alpha=0.3, axis='y')
    else:
        ax.text(0.5, 0.5, "No Hessian data", ha='center', va='center',
                transform=ax.transAxes)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# 3. Neural Collapse Trajectory
# ---------------------------------------------------------------------------

def plot_neural_collapse(nc_trajectory, title="Neural Collapse During Training",
                          save_path=None):
    """Plot NC1-NC4 metrics across training.

    Parameters
    ----------
    nc_trajectory : list of dicts (one per checkpoint), each from
                    neural_collapse_metrics()
    """
    _require_matplotlib()

    metrics = ["NC1_within_class_variability", "NC2_etf_deviation",
               "NC3_classifier_alignment_error", "NC4_ncm_agreement"]
    labels = ["NC1: Within-class\nvariability", "NC2: ETF\ndeviation",
              "NC3: Classifier\nalignment error", "NC4: NCM\nagreement"]
    targets = ["→ 0", "→ 0", "→ 0", "→ 1"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    epochs = range(1, len(nc_trajectory) + 1)

    for i, (metric, label, target) in enumerate(zip(metrics, labels, targets)):
        ax = axes[i]
        values = [d.get(metric, float('nan')) for d in nc_trajectory]
        ax.plot(epochs, values, 'o-', color='tab:blue', linewidth=2, markersize=4)
        ax.set_xlabel("Epoch", fontsize=10)
        ax.set_ylabel(label, fontsize=10)
        ax.set_title(f"{label.split(chr(10))[0]} (target: {target})",
                     fontweight="bold", fontsize=11)
        ax.grid(True, alpha=0.3)

        if "→ 0" in target:
            ax.axhline(y=0, color='green', linestyle='--', alpha=0.5)
        else:
            ax.axhline(y=1, color='green', linestyle='--', alpha=0.5)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_class_mean_geometry(cos_matrix, title="Class Mean Cosine Similarity",
                              save_path=None):
    """Heatmap of cosine similarities between class means.

    At neural collapse, this should approach the ETF structure:
    diagonal = 1, off-diagonal = -1/(K-1).
    """
    _require_matplotlib()

    K = cos_matrix.shape[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # Actual
    im1 = ax1.imshow(cos_matrix, cmap='RdBu_r', vmin=-1, vmax=1, aspect='equal')
    ax1.set_title("Observed", fontweight="bold")
    ax1.set_xlabel("Class"); ax1.set_ylabel("Class")
    fig.colorbar(im1, ax=ax1, fraction=0.046)

    # Ideal ETF
    ideal = np.eye(K) + (1 - np.eye(K)) * (-1.0 / (K - 1))
    im2 = ax2.imshow(ideal, cmap='RdBu_r', vmin=-1, vmax=1, aspect='equal')
    ax2.set_title("Ideal ETF", fontweight="bold")
    ax2.set_xlabel("Class"); ax2.set_ylabel("Class")
    fig.colorbar(im2, ax=ax2, fraction=0.046)

    deviation = np.linalg.norm(cos_matrix - ideal, 'fro') / K
    fig.suptitle(f"{title}\n(Frobenius deviation from ETF: {deviation:.4f})",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.90])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# 4. Attention Entropy / Sparsity Evolution
# ---------------------------------------------------------------------------

def plot_attention_entropy(entropy_per_head, layer_names=None,
                            title="Attention Entropy per Head",
                            save_path=None):
    """Bar chart of attention entropy across heads and layers.

    Parameters
    ----------
    entropy_per_head : list of numpy arrays (H,), one per layer
    """
    _require_matplotlib()

    n_layers = len(entropy_per_head)
    n_heads = max(len(e) for e in entropy_per_head)

    fig, ax = plt.subplots(figsize=(max(8, n_layers * n_heads * 0.4), 5))

    x = np.arange(n_layers * n_heads)
    colors = plt.cm.tab10(np.arange(n_heads) % 10)
    labels = []
    vals = []
    bar_colors = []

    for l in range(n_layers):
        lname = layer_names[l] if layer_names else f"L{l}"
        for h in range(len(entropy_per_head[l])):
            labels.append(f"{lname}\nH{h}")
            vals.append(entropy_per_head[l][h])
            bar_colors.append(colors[h])

    ax.bar(range(len(vals)), vals, color=bar_colors, edgecolor='black',
           linewidth=0.3)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7, rotation=45, ha='right')
    ax.set_ylabel("Shannon Entropy (bits)", fontsize=11)
    ax.set_title(title, fontweight="bold")
    ax.grid(True, alpha=0.3, axis='y')

    # Max possible entropy
    if n_heads > 0 and len(entropy_per_head[0]) > 0:
        ax.axhline(y=np.log(n_heads), color='red', linestyle='--',
                   alpha=0.5, label=f'max entropy (log {n_heads})')
        ax.legend(fontsize=8)

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# 5. Effective Rank Evolution
# ---------------------------------------------------------------------------

def plot_effective_ranks(ranks_dict, title="Weight Matrix Effective Rank",
                          save_path=None):
    """Bar chart comparing effective rank vs maximum rank per layer.

    Parameters
    ----------
    ranks_dict : dict from weight_effective_ranks()
        {layer_name: (effective_rank, max_possible_rank)}
    """
    _require_matplotlib()

    names = list(ranks_dict.keys())
    eranks = [ranks_dict[n][0] for n in names]
    max_ranks = [ranks_dict[n][1] for n in names]
    ratios = [e / m for e, m in zip(eranks, max_ranks)]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    x = np.arange(len(names))
    short_names = [n.replace('.weight', '').replace('net.', '') for n in names]

    # Effective rank vs max rank
    ax1.bar(x - 0.15, eranks, 0.3, color='tab:blue', label='Effective rank',
            edgecolor='black', linewidth=0.3)
    ax1.bar(x + 0.15, max_ranks, 0.3, color='tab:gray', alpha=0.5,
            label='Max rank', edgecolor='black', linewidth=0.3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_names, rotation=45, ha='right', fontsize=8)
    ax1.set_ylabel("Rank", fontsize=11)
    ax1.set_title("Effective vs Maximum Rank", fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3, axis='y')

    # Ratio
    colors = ['tab:red' if r < 0.3 else 'tab:orange' if r < 0.6
              else 'tab:green' for r in ratios]
    ax2.bar(x, ratios, color=colors, edgecolor='black', linewidth=0.3)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_names, rotation=45, ha='right', fontsize=8)
    ax2.set_ylabel("Effective / Max Rank", fontsize=11)
    ax2.set_title("Rank Utilization", fontweight="bold")
    ax2.axhline(y=0.3, color='red', linestyle='--', alpha=0.5,
                label='low rank threshold')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.set_ylim(0, 1.05)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# 6. Gradient Noise Scale Plot
# ---------------------------------------------------------------------------

def plot_gradient_noise_scale(batch_sizes, b_noise_estimates,
                               title="Gradient Noise Scale vs Batch Size",
                               save_path=None):
    """Plot B_noise estimates across batch sizes.

    Parameters
    ----------
    batch_sizes : list of int
    b_noise_estimates : list of float
    """
    _require_matplotlib()

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(batch_sizes, b_noise_estimates, 'o-', color='tab:blue',
            linewidth=2, markersize=6)
    ax.axhline(y=np.mean(b_noise_estimates), color='red', linestyle='--',
               alpha=0.7, label=f'Mean B_noise = {np.mean(b_noise_estimates):.0f}')

    ax.set_xlabel("Small Batch Size", fontsize=12)
    ax.set_ylabel("B_noise (critical batch size)", fontsize=12)
    ax.set_title(title, fontweight="bold", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    ax.text(0.95, 0.05,
            "Below B_noise: linear speedup\nAbove B_noise: diminishing returns",
            transform=ax.transAxes, fontsize=9, va='bottom', ha='right',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig
