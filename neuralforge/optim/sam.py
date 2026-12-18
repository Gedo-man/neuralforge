"""Sharpness-Aware Minimization (Foret et al., ICLR 2021).

SAM seeks parameters that lie in neighborhoods having uniformly low loss
rather than parameters that only minimize the loss at a single point.
This finds flatter minima, which empirically generalize better.

The update:
  1. Ascent:  ε(θ) = ρ · ∇L(θ) / ||∇L(θ)||   (step toward steepest loss increase)
  2. Compute gradient at the perturbed point: ∇L(θ + ε)
  3. Descent: θ ← θ - lr · ∇L(θ + ε)          (descend from the worst-case point)

The key insight: by computing gradients at the *worst nearby point*, SAM's
gradient points away from sharp regions of the loss landscape, steering
toward flat minima.

Mathematical note: This implements the first-order approximation to
  min_θ max_{||ε|| ≤ ρ} L(θ + ε);
see docs/DERIVATIONS.md §5.

Reference:
  Foret et al., "Sharpness-Aware Minimization for Efficiently Improving
  Generalization", ICLR 2021.
"""

import numpy as np


class SAM:
    """Sharpness-Aware Minimization optimizer.

    Wraps a base optimizer (SGD-like update) with the SAM perturbation step.

    Parameters
    ----------
    params : list of Tensor/Parameter
    lr : float — learning rate
    rho : float — neighborhood size for the ascent step (default 0.05)
    momentum : float — SGD momentum (default 0.9)
    weight_decay : float — L2 regularization (default 0.0)
    """

    def __init__(self, params, lr=0.1, rho=0.05, momentum=0.9, weight_decay=0.0):
        self.params = list(params)
        self.lr = lr
        self.rho = rho
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.velocity = [np.zeros_like(p.data) for p in self.params]
        self._saved_grads = [None] * len(self.params)
        self._perturbations = [None] * len(self.params)

    def first_step(self):
        """Compute ε and perturb parameters: θ → θ + ε.

        Call this AFTER loss.backward() on the original parameters.
        After this, you must do a second forward+backward pass, then call second_step().
        """
        grad_norm = self._grad_norm()
        scale = self.rho / (grad_norm + 1e-12)

        for i, p in enumerate(self.params):
            if p.grad is None:
                self._perturbations[i] = np.zeros_like(p.data)
                continue

            grad = p.grad.copy()
            if self.weight_decay > 0:
                grad = grad + self.weight_decay * p.data

            e_w = grad * scale
            self._perturbations[i] = e_w
            p.data = p.data + e_w

    def second_step(self):
        """Restore parameters and apply the SAM update: θ ← θ - lr · ∇L(θ + ε).

        Call this AFTER the second forward+backward pass at θ + ε.
        """
        for i, p in enumerate(self.params):
            # restore: θ + ε → θ
            p.data = p.data - self._perturbations[i]

            if p.grad is None:
                continue

            grad = p.grad.copy()
            if self.weight_decay > 0:
                grad = grad + self.weight_decay * p.data

            # SGD with momentum
            self.velocity[i] = self.momentum * self.velocity[i] + grad
            p.data = p.data - self.lr * self.velocity[i]

    def _grad_norm(self):
        norm_sq = 0.0
        for p in self.params:
            if p.grad is not None:
                norm_sq += np.sum(p.grad ** 2)
        return float(np.sqrt(norm_sq))

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step_full(self, closure):
        """Convenience method: does both SAM steps using a closure.

        The closure should:
          1. Zero gradients
          2. Compute forward pass
          3. Compute loss
          4. Call loss.backward()
          5. Return the loss value

        Usage:
            def closure():
                optimizer.zero_grad()
                logits = model(Tensor(x_batch))
                loss = criterion(logits, y_batch)
                loss.backward()
                return loss.item()

            loss = optimizer.step_full(closure)
        """
        loss_value = closure()

        self.first_step()

        loss_value_sam = closure()

        self.second_step()

        return loss_value
