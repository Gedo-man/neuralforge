"""Analysis tools: gradient flow, training diagnostics, profiling,
Hessian analysis, research metrics, and attention introspection."""

from .gradient_flow import GradientFlowTracker
from .profiler import LayerProfiler
from .training_monitor import TrainingMonitor
from .hessian import (
    HessianAnalyzer, hvp_finite_diff, top_hessian_eigenvalue,
    hessian_spectrum, hutchinson_trace, epsilon_sharpness,
)
from .research_metrics import (
    gradient_noise_scale, neural_collapse_metrics,
    effective_rank, weight_effective_ranks,
)
from .attention import (
    extract_attention_maps, attention_entropy, attention_sparsity,
    qk_spectral_analysis, head_importance, full_attention_report,
)
