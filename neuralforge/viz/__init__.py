"""Visualization tools for training dynamics and model analysis."""

from .plots import (
    plot_training_curves,
    plot_gradient_flow,
    plot_weight_distributions,
    plot_attention_patterns,
    plot_loss_landscape_2d,
    plot_optimizer_comparison,
)

from .research_plots import (
    plot_hessian_spectrum,
    plot_sharpness_comparison,
    plot_neural_collapse,
    plot_class_mean_geometry,
    plot_attention_entropy,
    plot_effective_ranks,
    plot_gradient_noise_scale,
)
