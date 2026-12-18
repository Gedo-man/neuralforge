"""Training monitor: records per-step metrics and detects anomalies.

Tracks loss, gradient norms, learning rate, weight norms, and parameter
update magnitudes across training — then flags anomalies automatically.
"""

import numpy as np
from collections import defaultdict


class TrainingMonitor:
    """Comprehensive training diagnostics recorder.

    Usage
    -----
    monitor = TrainingMonitor(model)
    for step in range(n_steps):
        ...
        loss.backward()
        monitor.step(loss=loss.item(), lr=optimizer.lr)
        optimizer.step()

    monitor.summary()
    monitor.detect_anomalies()
    data = monitor.export()  # for plotting
    """

    def __init__(self, model):
        self.model = model
        self.records = defaultdict(list)
        self._step_count = 0
        self._prev_params = {}
        self._take_param_snapshot()

    def _take_param_snapshot(self):
        for name, p in self.model.named_parameters():
            self._prev_params[name] = p.data.copy()

    def step(self, loss=None, lr=None, extra=None):
        """Record metrics for one training step.

        Parameters
        ----------
        loss : float or None
        lr : float or None
        extra : dict or None — any additional metrics to log
        """
        self._step_count += 1
        self.records["step"].append(self._step_count)

        if loss is not None:
            self.records["loss"].append(float(loss))

        if lr is not None:
            self.records["lr"].append(float(lr))

        # gradient norms per layer
        grad_norms = {}
        total_grad_norm_sq = 0.0
        for name, p in self.model.named_parameters():
            if p.grad is not None:
                gn = float(np.linalg.norm(p.grad))
                grad_norms[name] = gn
                total_grad_norm_sq += gn ** 2
        self.records["total_grad_norm"].append(float(np.sqrt(total_grad_norm_sq)))

        # weight norms
        total_weight_norm_sq = 0.0
        for name, p in self.model.named_parameters():
            total_weight_norm_sq += float(np.sum(p.data ** 2))
        self.records["total_weight_norm"].append(float(np.sqrt(total_weight_norm_sq)))

        # update magnitude: how much did parameters change?
        update_ratios = {}
        for name, p in self.model.named_parameters():
            prev = self._prev_params.get(name)
            if prev is not None:
                delta = float(np.linalg.norm(p.data - prev))
                pnorm = float(np.linalg.norm(p.data)) + 1e-10
                update_ratios[name] = delta / pnorm
        if update_ratios:
            self.records["mean_update_ratio"].append(
                float(np.mean(list(update_ratios.values())))
            )

        self._take_param_snapshot()

        if extra:
            for k, v in extra.items():
                self.records[k].append(v)

    def summary(self, last_n=None):
        """Print summary statistics."""
        if last_n:
            sl = slice(-last_n, None)
        else:
            sl = slice(None)

        print(f"\n{'='*60}")
        print(f"{'TRAINING MONITOR SUMMARY':^60s}")
        print(f"{'='*60}")
        print(f"Total steps recorded: {self._step_count}")

        if self.records["loss"]:
            losses = self.records["loss"][sl]
            print(f"Loss          — latest: {losses[-1]:.4f}  "
                  f"min: {min(losses):.4f}  max: {max(losses):.4f}")

        if self.records["total_grad_norm"]:
            gn = self.records["total_grad_norm"][sl]
            print(f"Grad norm     — latest: {gn[-1]:.4e}  "
                  f"min: {min(gn):.4e}  max: {max(gn):.4e}")

        if self.records["total_weight_norm"]:
            wn = self.records["total_weight_norm"][sl]
            print(f"Weight norm   — latest: {wn[-1]:.4e}  "
                  f"min: {min(wn):.4e}  max: {max(wn):.4e}")

        if self.records["mean_update_ratio"]:
            ur = self.records["mean_update_ratio"][sl]
            print(f"Update ratio  — latest: {ur[-1]:.4e}  "
                  f"min: {min(ur):.4e}  max: {max(ur):.4e}")
        print(f"{'='*60}\n")

    def detect_anomalies(self):
        """Flag training anomalies automatically."""
        issues = []

        # loss NaN/Inf
        if self.records["loss"]:
            for i, l in enumerate(self.records["loss"]):
                if np.isnan(l) or np.isinf(l):
                    issues.append(f"  NaN/Inf loss at step {i+1}")
                    break

            # loss not decreasing over last 20% of training
            losses = self.records["loss"]
            if len(losses) > 20:
                first_half = np.mean(losses[:len(losses)//2])
                second_half = np.mean(losses[len(losses)//2:])
                if second_half > first_half * 1.1:
                    issues.append(f"  Loss INCREASING: first half avg={first_half:.4f}, "
                                  f"second half avg={second_half:.4f}")

            # loss plateau (std < 1% of mean in last 10 steps)
            if len(losses) > 10:
                recent = losses[-10:]
                if np.std(recent) < 0.01 * abs(np.mean(recent)):
                    issues.append(f"  Loss PLATEAUED in last 10 steps "
                                  f"(std={np.std(recent):.6f})")

        # gradient explosion
        if self.records["total_grad_norm"]:
            gn = self.records["total_grad_norm"]
            if any(g > 1e4 for g in gn):
                issues.append(f"  EXPLODING gradients detected (norm > 1e4)")
            if any(g < 1e-8 for g in gn[-10:]) and len(gn) > 10:
                issues.append(f"  VANISHING gradients detected (norm < 1e-8)")

        # update ratio too large or too small
        if self.records["mean_update_ratio"]:
            ur = self.records["mean_update_ratio"]
            if any(u > 0.1 for u in ur):
                issues.append(f"  Very LARGE parameter updates (>10% of weight norm)")
            if len(ur) > 10 and all(u < 1e-8 for u in ur[-10:]):
                issues.append(f"  Very SMALL parameter updates — learning may be stuck")

        if issues:
            print("Training anomalies detected:")
            for i in issues:
                print(i)
        else:
            print("No training anomalies detected.")
        return issues

    def export(self):
        """Return all recorded metrics as a plain dict of lists (for plotting)."""
        return dict(self.records)
