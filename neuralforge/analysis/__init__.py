"""Analysis tools: gradient flow, training diagnostics, profiling,
Hessian analysis, research metrics, and attention introspection."""

from .attention import (
    attention_entropy,
    attention_sparsity,
    extract_attention_maps,
    full_attention_report,
    head_importance,
    qk_spectral_analysis,
)
from .gradient_flow import GradientFlowTracker
from .hessian import (
    HessianAnalyzer,
    epsilon_sharpness,
    hessian_spectrum,
    hutchinson_trace,
    hvp_finite_diff,
    top_hessian_eigenvalue,
)
from .profiler import LayerProfiler
from .research_metrics import (
    effective_rank,
    gradient_noise_scale,
    neural_collapse_metrics,
    weight_effective_ranks,
)
from .training_monitor import TrainingMonitor
