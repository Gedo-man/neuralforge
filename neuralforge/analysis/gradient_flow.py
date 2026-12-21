"""Per-parameter gradient statistics: norm, mean, spread and share of zeros.

Reads each parameter's `.grad` after `backward()`, to spot vanishing or
exploding gradients and weights that receive no gradient.
"""

from collections import defaultdict

import numpy as np


class GradientFlowTracker:
    """Record gradient statistics for each parameter after `backward()`.

    Usage
    -----
    tracker = GradientFlowTracker(model)
    loss.backward()
    report = tracker.report()       # dict of per-parameter stats
    tracker.check_health()           # prints warnings for pathologies
    tracker.reset()                  # clear for next iteration
    """

    def __init__(self, model):
        self.model = model
        self._history = defaultdict(list)  # name -> list of stat dicts
        self._install_hooks()

    def _install_hooks(self):
        """Wrap each parameter's grad accumulation to record statistics."""
        for name, param in self.model.named_parameters():
            param._tracker_name = name

    def snapshot(self):
        """Take a snapshot of current gradient state for all parameters."""
        stats = {}
        for name, param in self.model.named_parameters():
            if param.grad is None:
                stats[name] = {
                    "mean": 0.0,
                    "std": 0.0,
                    "abs_mean": 0.0,
                    "max": 0.0,
                    "min": 0.0,
                    "norm": 0.0,
                    "zero_frac": 1.0,
                    "shape": param.shape,
                }
            else:
                g = param.grad
                stats[name] = {
                    "mean": float(np.mean(g)),
                    "std": float(np.std(g)),
                    "abs_mean": float(np.mean(np.abs(g))),
                    "max": float(np.max(g)),
                    "min": float(np.min(g)),
                    "norm": float(np.linalg.norm(g)),
                    "zero_frac": float(np.mean(g == 0)),
                    "shape": param.shape,
                }
            self._history[name].append(stats[name])
        return stats

    def report(self):
        """Return the latest gradient snapshot."""
        return self.snapshot()

    def check_health(self, warn_vanish=1e-7, warn_explode=1e3):
        """Print diagnostic warnings for gradient pathologies.

        Parameters
        ----------
        warn_vanish : float  — warn if gradient norm is below this
        warn_explode : float — warn if gradient norm is above this
        """
        stats = self.snapshot()
        issues = []

        for name, s in stats.items():
            if s["norm"] < warn_vanish:
                issues.append(f"  VANISHING  {name:40s}  norm={s['norm']:.2e}")
            elif s["norm"] > warn_explode:
                issues.append(f"  EXPLODING  {name:40s}  norm={s['norm']:.2e}")
            if s["zero_frac"] > 0.5 and "weight" in name:
                issues.append(f"  DEAD UNITS {name:40s}  {s['zero_frac'] * 100:.0f}% zero grads")

        if issues:
            print("Gradient health warnings:")
            for issue in issues:
                print(issue)
        else:
            print("Gradient health: OK (no vanishing/exploding/dead units detected)")
        return issues

    def gradient_norms(self):
        """Return ordered dict of {layer_name: gradient_norm}."""
        from collections import OrderedDict

        stats = self.snapshot()
        return OrderedDict((n, s["norm"]) for n, s in stats.items())

    def layer_summary(self):
        """Print a formatted table of gradient statistics per layer."""
        stats = self.snapshot()
        print(f"{'Layer':<45s} {'Norm':>10s} {'Mean':>10s} {'Std':>10s} {'Max':>10s} {'Dead%':>6s}")
        print("-" * 90)
        for name, s in stats.items():
            print(
                f"{name:<45s} {s['norm']:10.2e} {s['mean']:10.2e} "
                f"{s['std']:10.2e} {s['max']:10.2e} {s['zero_frac'] * 100:5.1f}%"
            )

    def history(self, param_name=None):
        """Return the full history of gradient stats across training steps.

        If param_name is given, return history for that parameter only.
        Otherwise return the full dict.
        """
        if param_name:
            return self._history.get(param_name, [])
        return dict(self._history)

    def signal_to_noise(self):
        """Mean absolute gradient divided by its standard deviation, per parameter.

        The spread is across the entries of one gradient, not across batches.
        """
        stats = self.snapshot()
        snr = {}
        for name, s in stats.items():
            if s["std"] > 0:
                snr[name] = s["abs_mean"] / s["std"]
            else:
                snr[name] = float("inf") if s["abs_mean"] > 0 else 0.0
        return snr

    def reset(self):
        """Clear accumulated history."""
        self._history.clear()
