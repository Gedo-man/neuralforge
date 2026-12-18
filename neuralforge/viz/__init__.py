"""Visualization tools for training dynamics and model analysis."""

from .plots import (
    plot_attention_patterns,
    plot_gradient_flow,
    plot_loss_landscape_2d,
    plot_optimizer_comparison,
    plot_training_curves,
    plot_weight_distributions,
)
from .research_plots import (
    plot_attention_entropy,
    plot_class_mean_geometry,
    plot_effective_ranks,
    plot_gradient_noise_scale,
    plot_hessian_spectrum,
    plot_neural_collapse,
    plot_sharpness_comparison,
)
