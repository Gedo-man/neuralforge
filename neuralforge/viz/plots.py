"""Publication-quality plots for training analysis and model introspection.

Every plot function returns a matplotlib Figure so callers can further
customise or save directly.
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
        raise ImportError("matplotlib is required for visualization. "
                          "Install with: pip install matplotlib")


# ---------------------------------------------------------------------------
# 1. Training curves
# ---------------------------------------------------------------------------

def plot_training_curves(monitor_data, title="Training Dynamics", save_path=None):
    """Plot loss, gradient norm, weight norm, and update ratio from TrainingMonitor.

    Parameters
    ----------
    monitor_data : dict from TrainingMonitor.export()
    """
    _require_matplotlib()

    panels = []
    if "loss" in monitor_data:
        panels.append(("loss", "Loss", "tab:blue"))
    if "total_grad_norm" in monitor_data:
        panels.append(("total_grad_norm", "Gradient Norm", "tab:red"))
    if "total_weight_norm" in monitor_data:
        panels.append(("total_weight_norm", "Weight Norm", "tab:green"))
    if "mean_update_ratio" in monitor_data:
        panels.append(("mean_update_ratio", "Update / Weight Ratio", "tab:orange"))
    if "lr" in monitor_data:
        panels.append(("lr", "Learning Rate", "tab:purple"))

    n = len(panels)
    if n == 0:
        print("No data to plot.")
        return None

    fig, axes = plt.subplots(n, 1, figsize=(10, 3 * n), sharex=True)
    if n == 1:
        axes = [axes]
    fig.suptitle(title, fontsize=14, fontweight="bold")

    steps = monitor_data.get("step", list(range(len(panels[0]))))
    for ax, (key, label, color) in zip(axes, panels):
        data = monitor_data[key]
        x = steps[:len(data)]
        ax.plot(x, data, color=color, linewidth=0.8)
        ax.set_ylabel(label, fontsize=10)
        ax.grid(True, alpha=0.3)
        if key in ("total_grad_norm", "mean_update_ratio"):
            ax.set_yscale("log")

    axes[-1].set_xlabel("Step")
    fig.tight_layout(rect=[0, 0, 1, 0.96])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    return fig


# ---------------------------------------------------------------------------
# 2. Gradient flow bar chart
# ---------------------------------------------------------------------------

def plot_gradient_flow(model, title="Gradient Flow", save_path=None):
    """Bar chart of gradient norms per layer — instantly shows vanishing/exploding.

    Parameters
    ----------
    model : nn.Module after backward() has been called
    """
    _require_matplotlib()

    names, norms = [], []
    for name, p in model.named_parameters():
        if p.grad is not None:
            names.append(name.replace(".weight", "\n.weight").replace(".bias", "\n.bias"))
            norms.append(float(np.linalg.norm(p.grad)))

    fig, ax = plt.subplots(figsize=(max(8, len(names) * 0.5), 5))
    colors = []
    for n in norms:
        if n < 1e-6:
            colors.append("tab:red")       # vanishing
        elif n > 1e3:
            colors.append("tab:orange")    # exploding
        else:
            colors.append("tab:blue")      # healthy

    bars = ax.bar(range(len(norms)), norms, color=colors, edgecolor="black", linewidth=0.3)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("Gradient Norm")
    ax.set_yscale("log")
    ax.set_title(title, fontweight="bold")
    ax.axhline(y=1e-6, color="red", linestyle="--", alpha=0.5, label="vanishing threshold")
    ax.axhline(y=1e3, color="orange", linestyle="--", alpha=0.5, label="exploding threshold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    return fig


# ---------------------------------------------------------------------------
# 3. Weight distribution histograms
# ---------------------------------------------------------------------------

def plot_weight_distributions(model, title="Weight Distributions", save_path=None):
    """Histogram of parameter values per layer — shows initialization health.

    Parameters
    ----------
    model : nn.Module
    """
    _require_matplotlib()

    params = [(n, p) for n, p in model.named_parameters() if "weight" in n]
    n = len(params)
    if n == 0:
        print("No weight parameters found.")
        return None

    cols = min(4, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = np.array(axes).flatten()

    for i, (name, p) in enumerate(params):
        ax = axes[i]
        data = p.data.ravel()
        ax.hist(data, bins=50, color="steelblue", edgecolor="black", linewidth=0.3, density=True)
        ax.set_title(name, fontsize=8)
        ax.axvline(x=0, color="red", linewidth=0.5)
        mean, std = float(np.mean(data)), float(np.std(data))
        ax.text(0.02, 0.95, f"μ={mean:.3f}\nσ={std:.3f}",
                transform=ax.transAxes, fontsize=7, va="top",
                bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    return fig


# ---------------------------------------------------------------------------
# 4. Attention pattern heatmap
# ---------------------------------------------------------------------------

def plot_attention_patterns(attn_weights, head_names=None,
                            title="Attention Patterns", save_path=None):
    """Heatmap of attention weights — visualise what the model attends to.

    Parameters
    ----------
    attn_weights : ndarray (n_heads, T, T) or (T, T) for single head
    head_names : list of str or None
    """
    _require_matplotlib()

    if attn_weights.ndim == 2:
        attn_weights = attn_weights[np.newaxis, :, :]

    n_heads = attn_weights.shape[0]
    cols = min(4, n_heads)
    rows = (n_heads + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.5 * rows))
    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = np.array(axes).flatten()

    for h in range(n_heads):
        ax = axes[h]
        im = ax.imshow(attn_weights[h], cmap="viridis", aspect="auto")
        name = head_names[h] if head_names else f"Head {h}"
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Key position")
        ax.set_ylabel("Query position")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for j in range(n_heads, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    return fig


# ---------------------------------------------------------------------------
# 5. Loss landscape (2D slice)
# ---------------------------------------------------------------------------

def plot_loss_landscape_2d(model, loss_fn, data_x, data_y,
                           resolution=25, range_scale=1.0,
                           title="Loss Landscape", save_path=None):
    """2-D contour plot of the loss surface around the current parameters.

    Chooses two random orthogonal directions in parameter space, evaluates
    the loss on a grid, and plots a contour map. This is the technique from
    Li et al. "Visualizing the Loss Landscape of Neural Nets" (2018).

    Parameters
    ----------
    model : nn.Module
    loss_fn : callable(logits, targets) -> Tensor
    data_x, data_y : input data and targets for evaluation
    resolution : grid size
    range_scale : how far to explore from current params
    """
    _require_matplotlib()
    from ..tensor import Tensor

    params = model.parameters()
    theta = np.concatenate([p.data.ravel() for p in params])

    # two random directions, normalised to same scale as theta
    np.random.seed(0)
    d1 = np.random.randn(len(theta))
    d2 = np.random.randn(len(theta))
    # filter-wise normalisation (approximate)
    d1 = d1 / np.linalg.norm(d1) * np.linalg.norm(theta)
    d2 = d2 / np.linalg.norm(d2) * np.linalg.norm(theta)
    # Gram-Schmidt
    d2 = d2 - np.dot(d1, d2) / np.dot(d1, d1) * d1
    d2 = d2 / np.linalg.norm(d2) * np.linalg.norm(theta)

    alphas = np.linspace(-range_scale, range_scale, resolution)
    betas = np.linspace(-range_scale, range_scale, resolution)
    losses = np.zeros((resolution, resolution))

    for i, a in enumerate(alphas):
        for j, b in enumerate(betas):
            new_theta = theta + a * d1 + b * d2
            # load into model
            offset = 0
            for p in params:
                size = p.data.size
                p.data = new_theta[offset:offset + size].reshape(p.shape).copy()
                offset += size

            model.eval()
            logits = model(Tensor(data_x))
            loss = loss_fn(logits, data_y)
            losses[i, j] = loss.item()

    # restore original parameters
    offset = 0
    for p in params:
        size = p.data.size
        p.data = theta[offset:offset + size].reshape(p.shape).copy()
        offset += size

    fig, ax = plt.subplots(figsize=(8, 6))
    A, B = np.meshgrid(alphas, betas, indexing="ij")
    cs = ax.contourf(A, B, np.log(losses + 1e-8), levels=30, cmap="RdYlBu_r")
    ax.contour(A, B, np.log(losses + 1e-8), levels=15, colors="black", linewidths=0.3)
    fig.colorbar(cs, ax=ax, label="log(loss)")
    ax.plot(0, 0, "k*", markersize=15, label="current params")
    ax.set_xlabel("Direction 1")
    ax.set_ylabel("Direction 2")
    ax.set_title(title, fontweight="bold")
    ax.legend()
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    return fig


# ---------------------------------------------------------------------------
# 6. Optimizer comparison
# ---------------------------------------------------------------------------

def plot_optimizer_comparison(results, title="Optimizer Comparison", save_path=None):
    """Plot training curves for multiple optimizers side by side.

    Parameters
    ----------
    results : dict of {optimizer_name: {"loss": [...], "acc": [...], ...}}
    """
    _require_matplotlib()

    has_acc = any("acc" in v for v in results.values())
    n_panels = 2 if has_acc else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]

    for name, data in results.items():
        if "loss" in data:
            axes[0].plot(data["loss"], label=name, linewidth=1.2)
        if has_acc and "acc" in data:
            axes[1].plot(data["acc"], label=name, linewidth=1.2)

    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    if has_acc:
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].set_title("Test Accuracy")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Saved: {save_path}")
    return fig
