# NeuralForge — Formal Derivations & Mathematical Notes

This document gives the core derivations behind the implementation. It answers the “real test” questions: if you can derive these, the project reflects deep understanding.

---

## 1. Reverse-mode AD and fan-out correctness

**Claim:** For a scalar loss \( L = f(x_1, \ldots, x_n) \), reverse-mode AD computes
\[
\frac{\partial L}{\partial x_i} = \sum_{j \in \text{children}(x_i)} \frac{\partial L}{\partial y_j} \frac{\partial y_j}{\partial x_i}.
\]

**Why fan-out is correct:** If \( x \) is used in two ops \( y_1 = g_1(x) \), \( y_2 = g_2(x) \), then
\[
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y_1} \frac{\partial y_1}{\partial x} + \frac{\partial L}{\partial y_2} \frac{\partial y_2}{\partial x}.
\]
We accumulate gradients into `x.grad` by visiting each parent of `L` in reverse topological order; when we process \( y_1 \) we add the first term, when we process \( y_2 \) we add the second. So the same variable gets the *sum* over all paths (correct chain rule for DAGs).

**Complexity:** One forward pass (build graph) + one backward pass (visit each node once). \( O(|V| + |E|) \).

---

## 2. Adam bias correction

**Setup:** Adam maintains
\[
m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2.
\]

**Problem:** At \( t=1 \), \( m_1 = (1-\beta_1)g_1 \), but we want an estimate of \( \mathbb{E}[g] \). The true mean of \( m_t \) is
\[
\mathbb{E}[m_t] = \mathbb{E}[g]\, (1 - \beta_1^t),
\]
because \( \mathbb{E}[g_t] = \mathbb{E}[g] \) and the recurrence gives \( \mathbb{E}[m_t] = \beta_1 \mathbb{E}[m_{t-1}] + (1-\beta_1)\mathbb{E}[g] \), so \( \mathbb{E}[m_t] = \mathbb{E}[g](1-\beta_1^t) \).

**Bias correction:** Define
\[
\hat{m}_t = \frac{m_t}{1-\beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1-\beta_2^t}.
\]
Then \( \mathbb{E}[\hat{m}_t] = \mathbb{E}[g] \). Same for \( \hat{v}_t \) with \( g^2 \). So the update \( \theta \leftarrow \theta - \eta \hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon) \) uses unbiased estimates of the first and second moments, avoiding cold start bias at small \( t \).

---

## 3. Hutchinson trace estimator — unbiasedness

**Claim:** If \( z \in \mathbb{R}^n \) with \( z_i \sim \text{Rademacher}(\pm 1) \) i.i.d., then
\[
\mathbb{E}[z^\top H z] = \operatorname{tr}(H).
\]

**Proof:**
\[
z^\top H z = \sum_{i,j} z_i H_{ij} z_j.
\]
So
\[
\mathbb{E}[z^\top H z] = \sum_{i,j} H_{ij} \mathbb{E}[z_i z_j].
\]
For \( i \neq j \), \( z_i, z_j \) are independent with mean 0, so \( \mathbb{E}[z_i z_j] = 0 \). For \( i = j \), \( \mathbb{E}[z_i^2] = 1 \). Hence
\[
\mathbb{E}[z^\top H z] = \sum_i H_{ii} = \operatorname{tr}(H).
\]
So \( \frac{1}{S}\sum_{s=1}^S z_s^\top H z_s \) is an unbiased estimator of \( \operatorname{tr}(H) \). We compute \( H z_s \) via HVP (no full Hessian).

---

## 4. Hessian–vector product by finite differences

**Claim:** For small \( \varepsilon > 0 \),
\[
H v = \nabla^2 L(\theta)\, v \approx \frac{\nabla L(\theta + \varepsilon v) - \nabla L(\theta - \varepsilon v)}{2\varepsilon}.
\]

**Proof:** By Taylor expansion,
\[
\nabla L(\theta + h) = \nabla L(\theta) + H h + O(\|h\|^2).
\]
So
\[
\nabla L(\theta + \varepsilon v) - \nabla L(\theta - \varepsilon v) = 2\varepsilon H v + O(\varepsilon^3).
\]
Dividing by \( 2\varepsilon \) gives \( H v + O(\varepsilon^2) \). So we never form \( H \); two gradient evaluations suffice. (Same idea as Pearlmutter.)

---

## 5. Why SAM approximates a local worst-case problem

**SAM objective (Foret et al.):**
\[
\min_\theta \max_{\|\varepsilon\| \leq \rho} L(\theta + \varepsilon).
\]

**First-order approximation:** For small \( \rho \), the inner max is approximated by moving in the steepest-ascent direction of \( L \) at \( \theta \):
\[
\varepsilon^* \approx \rho \, \frac{\nabla L(\theta)}{\|\nabla L(\theta)\|}.
\]
So \( \theta + \varepsilon^* \approx \theta + \rho \nabla L / \|\nabla L\| \) is the “worst” point in the \( \rho \)-ball to first order. SAM then sets
\[
\theta \leftarrow \theta - \eta \nabla L(\theta + \varepsilon^*).
\]
So we descend using the gradient at the worst nearby point, which pushes the parameters away from regions where the loss increases quickly (sharp minima). The implementation in `optim/sam.py` does exactly this: `first_step` sets \( \varepsilon = \rho \nabla L / \|\nabla L\| \) and perturbs \( \theta \); after a second backward, `second_step` restores \( \theta \) and applies \( \theta \leftarrow \theta - \eta \nabla L(\theta + \varepsilon) \).

---

## 6. Neural collapse and ETF geometry

**Neural collapse (Papyan et al.):** At the end of training, (1) within-class variance collapses, (2) class means \( \mu_c \) converge to a simplex equiangular tight frame (ETF): equal length and equal pairwise angles.

**Why ETF:** For \( K \) classes in \( \mathbb{R}^d \), the ETF is the configuration that maximizes the minimum pairwise distance under the constraint that means lie on a sphere. That corresponds to \( \langle \mu_c, \mu_{c'} \rangle = \) constant for \( c \neq c' \). For the simplex ETF, \( \|\mu_c\| = 1 \) and \( \langle \mu_c, \mu_{c'} \rangle = -1/(K-1) \) for \( c \neq c' \). Cross-entropy with weight decay encourages the classifier to align with these means and the logits to become a function of distance to class means, so the geometry is driven toward this configuration.

---

## 7. Gradient norms in deep ReLU nets without normalization

**Why gradients decay exponentially with depth:** In a ReLU MLP, \( h_{l+1} = \operatorname{ReLU}(W_l h_l + b_l) \). For a path from output back to input, the gradient is a product of Jacobians. Each layer’s Jacobian (for ReLU) has entries 0 or 1 (and the weight entries). So the gradient magnitude is bounded by a product of \( \|W_l\| \) over layers. If \( \|W_l\| < 1 \) (e.g. with small init), the product shrinks exponentially in depth. Even with Kaiming init, the *effective* scaling can be \( \approx 1/\sqrt{\text{fan-in}} \) per layer, so the product over many layers can still vanish. BatchNorm/LayerNorm rescale activations so that the effective Jacobians don’t shrink, keeping gradient norms in a reasonable range. The depth study in `experiments/depth_study.py` shows this empirically: without normalization, first-layer gradient norm drops by orders of magnitude as depth increases; with LayerNorm it stays stable.

---

## 8. Gradient noise scale (McCandlish et al.)

**Definition:** \( B_{\text{noise}} = \operatorname{tr}(\Sigma) / \|G\|^2 \), where \( G = \mathbb{E}[\nabla L_i] \) is the full-batch gradient and \( \Sigma = \operatorname{Cov}(\nabla L_i) \) is the per-sample gradient covariance.

**Interpretation:** For batch size \( B \), the gradient estimate has variance \( \approx \Sigma/B \). When \( B \ll B_{\text{noise}} \), the noise dominates and increasing \( B \) reduces variance and improves progress (near-linear speedup). When \( B \gg B_{\text{noise}} \), the signal dominates and larger \( B \) gives diminishing returns. So \( B_{\text{noise}} \) is the “critical batch size.” We estimate it in `research_metrics.gradient_noise_scale` by comparing gradient norms at two batch sizes and solving for \( \|G\|^2 \) and \( \operatorname{tr}(\Sigma) \).

---

## 9. Attention scaling by \( 1/\sqrt{d_k} \)

**Why scale by \( 1/\sqrt{d_k} \):** The attention logits are \( Q K^\top \). If \( q, k \in \mathbb{R}^{d_k} \) are i.i.d. with zero mean and variance \( \sigma^2 \), then \( \mathbb{E}[q^\top k] = 0 \) and \( \operatorname{Var}(q^\top k) = d_k \sigma^4 \). So the magnitude of the logits grows with \( \sqrt{d_k} \). Without scaling, for large \( d_k \) the softmax becomes very peaked (nearly one-hot), gradients through softmax become tiny, and training is unstable. Scaling by \( 1/\sqrt{d_k} \) keeps the logits in a range where softmax has non-trivial gradients.

---

## References

- Foret et al., “Sharpness-Aware Minimization for Efficiently Improving Generalization,” ICLR 2021.
- Kingma & Ba, “Adam: A Method for Stochastic Optimization,” ICLR 2015.
- Papyan et al., “Prevalence of Neural Collapse during the terminal phase of deep learning training,” PNAS 2020.
- McCandlish et al., “An Empirical Model of Large-Batch Training,” 2018.
- Pearlmutter, “Fast exact multiplication by the Hessian,” Neural Computation 1994.
