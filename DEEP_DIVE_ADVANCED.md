# NeuralForge: Deep Dive into Advanced Components

This document explores the most sophisticated aspects of the project: how are actually implemented under the hood.

---

## 1. How Reverse-Mode Automatic Differentiation Works

### The Complete Flow

Let's trace a simple computation:

```python
x = Tensor([1.0, 2.0], requires_grad=True)
w = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
b = Tensor([0.5, 0.5], requires_grad=True)

y = x @ w + b      # y = [1*1 + 2*3, 1*2 + 2*4] + [0.5, 0.5]
                   # y = [7.0, 10.0] + [0.5, 0.5] = [7.5, 10.5]
loss = y.sum()     # loss = 18.0
loss.backward()
```

### Step 1: Building the Computation Graph

When `y = x @ w + b` executes:

1. **matmul operation creates a node:**
   ```python
   y1 = x @ w
   
   # Internally in ops.matmul():
   y1 = Tensor(
       data=x.data @ w.data,           # Forward computation
       requires_grad=True,              # At least one parent requires grad
       _parents=(x, w),                 # Links to inputs
       _op="matmul"
   )
   y1._backward_fn = <closure>          # Captures x, w, y1 for backward pass
   ```

2. **add operation creates another node:**
   ```python
   y = y1 + b
   
   y = Tensor(
       data=y1.data + b.data,
       requires_grad=True,
       _parents=(y1, b),
       _op="add"
   )
   y._backward_fn = <closure>
   ```

3. **sum operation creates final node:**
   ```python
   loss = y.sum()
   
   loss = Tensor(
       data=18.0,
       requires_grad=True,
       _parents=(y,),
       _op="sum"
   )
   loss._backward_fn = <closure>
   ```

### Graph visualization:
```
x ──┐
    ├─→ [matmul] ──┐
w ──┘              ├─→ [add] ──→ [sum] ──→ loss (scalar)
                   │
b ──────────────────┘

Each [] is a Tensor node with:
  - .data (NumPy array)
  - .grad (gradient accumulation)
  - ._backward_fn (closure for backward)
  - ._parents (links to input Tensors)
```

### Step 2: Computing Gradients (Backward Pass)

```python
loss.backward()  # loss.backward(grad=1.0)
```

#### Phase 1: Topological Sort

DFS traverse the graph to build reverse topological order:

```python
def _build_topo(tensor):
    if id(tensor) not in visited:
        visited.add(id(tensor))
        for parent in tensor._parents:
            _build_topo(parent)
        topo.append(tensor)

# Result: topo = [x, w, b, y1, y, loss]
# When reversed: [loss, y, y1, b, w, x] ← Process in this order!
```

**Why topological order matters:**
- Process outputs before inputs
- Ensures all upstream gradients are computed before we use them
- Correctness depends on this order

#### Phase 2: Reverse-Mode Traversal

Process nodes in reverse topological order:

```python
topo = [loss, y, y1, b, w, x]  # (after reversal)

# Initialize: loss is scalar, gradient is 1.0
loss.grad = 1.0

# Process loss (no backward_fn, it's the root)

# Process y (from sum operation)
# sum._backward_fn was:
def _sum_backward():
    # d(sum) / dy = 1 for all elements
    y.grad = y.grad + out.grad * ones_like(y.data)
    # y.grad = [1.0, 1.0]

# Process y (from add operation)
# add._backward_fn was:
def _add_backward():
    # d(y1 + b) / y1 = 1
    y1.grad = y1.grad + y.grad
    # y1.grad = [1.0, 1.0]
    
    # d(y1 + b) / b = 1
    b.grad = b.grad + y.grad
    # b.grad = [1.0, 1.0]

# Process y1 (from matmul operation)
# matmul._backward_fn was:
def _matmul_backward():
    # d(x @ w) / x = grad @ w.T
    x.grad = x.grad + y1.grad @ w.data.T
    # x.grad = [1.0, 1.0] @ [[1.0, 3.0], [2.0, 4.0]].T
    #        = [1.0, 1.0] @ [[1.0, 2.0], [3.0, 4.0]]
    #        = [1*1 + 1*3, 1*2 + 1*4] = [4.0, 6.0]
    
    # d(x @ w) / w = x.T @ grad
    w.grad = w.grad + x.data.T @ y1.grad
    # w.grad = [[1.0, 2.0]] @ [[1.0], [1.0]]
    #        = [[1.0, 2.0]] = ... wait this doesn't match!
    # Actually: x: (1,2), w: (2,2), y1: (1,2), grad: (1,2)
    # x.T @ grad.T not right... let me reconsider
    # Actually: w.grad = x.data.T @ y1.grad accounts for batching
    # w.grad accumulates from: (2,1) @ (1,2) = (2,2)
```

### Crucial Concepts

#### **Fan-out (Multiple Uses)**

```python
x = Tensor([1.0])
y1 = x + 1    # First use of x
y2 = x * 2    # Second use of x
loss = y1 + y2

loss.backward()

# When processing y1: x.grad += 1.0 (from d(x+1)/dx = 1)
# When processing y2: x.grad += 2.0 (from d(x*2)/dx = 2)
# Final: x.grad = 3.0 ✓ Correct!
```

**Why accumulation matters:** Chain rule for DAGs:
$$\frac{\partial L}{\partial x} = \sum_{j \in \text{children}(x)} \frac{\partial L}{\partial y_j} \frac{\partial y_j}{\partial x}$$

#### **Broadcasting Challenge**

```python
a = Tensor(np.random.randn(3, 4), requires_grad=True)
b = Tensor(np.random.randn(4), requires_grad=True)
result = a + b  # (3,4) + (4,) → broadcasts to (3,4)

result.backward(np.ones((3,4)))

# In _unbroadcast for b:
# result.grad has shape (3,4)
# b must have shape (4,)
# Solution: sum along broadcast dimension
# b.grad = np.sum(result.grad, axis=0)  # Sum over batch dimension
```

**The problem:** Broadcasting duplicates gradients across dimensions, so we must accumulate them back.

---

## 2. SAM (Sharpness-Aware Minimization) in Detail

### The Research Problem

Standard optimizers (SGD, Adam) minimize loss at a single point:

$$\min_\theta L(\theta)$$

But sharp minima (high curvature) generalize poorly. SAM instead minimizes:

$$\min_\theta \max_{\|\epsilon\| \leq \rho} L(\theta + \epsilon)$$

"Find parameters where the entire neighborhood has low loss."

### The Algorithm

**SAM requires 2 gradient computations per step:**

```python
class SAM:
    def __init__(self, params, lr=0.1, rho=0.05):
        self.params = params
        self.lr = lr
        self.rho = rho
        self.velocity = [zeros_like(p.data) for p in params]
```

#### **First Step: Ascent to Worst-Case Point**

```python
def first_step(self):
    """Step toward steepest loss increase within ρ-ball."""
    
    # Compute gradient norm (acts as scale factor)
    grad_norm = sqrt(sum(||p.grad||² for p in params))
    
    # Compute perturbation direction (normalized gradient)
    scale = self.rho / (grad_norm + 1e-12)
    
    # Perturb parameters toward worst nearby point
    for i, p in enumerate(self.params):
        e_w = p.grad * scale        # Normalized shadow step
        self._perturbations[i] = e_w
        p.data = p.data + e_w       # θ ← θ + ε
    
    # Now p.data is at worst nearby point θ + ε
    # Next: user must run forward+backward at this point
```

#### **Second Step: Descent from Worst-Case Point**

```python
def second_step(self):
    """Restore and apply SGD update from worst-case point."""
    
    for i, p in enumerate(self.params):
        # Restore: θ + ε → θ
        p.data = p.data - self._perturbations[i]
        
        if p.grad is None:
            continue
        
        # Apply SGD update using gradient at worst-case point
        # This gradient points away from sharp regions
        self.velocity[i] = self.momentum * self.velocity[i] + p.grad
        p.data = p.data - self.lr * self.velocity[i]
```

### Usage Pattern

```python
optimizer = SAM(model.parameters(), lr=0.1, rho=0.05)

for epoch in range(10):
    for x_batch, y_batch in loader:
        # ===== First step: compute gradient at current point
        model.zero_grad()
        logits = model(Tensor(x_batch))
        loss = criterion(logits, y_batch)
        loss.backward()
        
        # Perturb: θ → θ + ε
        optimizer.first_step()
        
        # ===== Second step: compute gradient at worst-case point
        model.zero_grad()
        logits = model(Tensor(x_batch))
        loss = criterion(logits, y_batch)
        loss.backward()
        
        # Restore and update: θ + ε → θ - lr∇L(θ+ε)
        optimizer.second_step()
```

### Why This Works

**Mathematical claim:**
The update ∇L(θ + ε) points away from sharp regions because:
- At a sharp minimum: small perturbations cause large loss increases
- So ∇L(θ + ε) points outward (away from sharp point)
- Descending along this gradient moves toward flatter regions

**Empirical result:**
- SAM achieves comparable accuracy to SGD/Adam
- But with measurably lower ε-sharpness
- Demonstrates flat minima hypothesis

---

## 3. Hessian Analysis: Measuring Loss Landscape Geometry

### The Hessian Matrix

For scalar loss L(θ), the Hessian is:

$$H = \frac{\partial^2 L}{\partial \theta^2} \in \mathbb{R}^{n \times n}$$

where n = total number of parameters (often millions).

**Problem:** Computing full H costs O(n²) memory and computation. Impossible for large models.

**Solution:** NeuralForge uses three approaches:

### Approach 1: Hessian-Vector Product (HVP) via Finite Differences

Instead of computing H, compute Hv for any vector v ∈ ℝⁿ:

$$Hv \approx \frac{\nabla L(\theta + \epsilon v) - \nabla L(\theta - \epsilon v)}{2\epsilon}$$

**Cost:** 2 forward+backward passes (cheap!)

```python
def hvp_finite_diff(model, loss_fn, x, y, vector, eps=1e-4):
    """Compute Hessian-vector product."""
    
    theta = flatten_params(model)
    v = np.asarray(vector)
    
    # Gradient at θ + εv
    set_params(model, theta + eps * v)
    g_plus, _ = compute_grad(model, loss_fn, x, y)
    
    # Gradient at θ - εv
    set_params(model, theta - eps * v)
    g_minus, _ = compute_grad(model, loss_fn, x, y)
    
    # Restore θ
    set_params(model, theta)
    
    # Finite difference formula
    return (g_plus - g_minus) / (2 * eps)
```

**Why it works:**
- Gradient is ∇L(θ)
- By definition: ∇L(θ+εv) ≈ ∇L(θ) + ε·H·v (Taylor expansion)
- So: (∇L(θ+εv) - ∇L(θ-εv))/2ε ≈ H·v

### Approach 2: Top Eigenvalue via Power Iteration

Find λ_max = largest eigenvalue:

```python
def top_hessian_eigenvalue(model, loss_fn, x, y, n_iter=50):
    """Power iteration for top eigenvalue."""
    
    v = np.random.randn(n_params)
    v = v / np.linalg.norm(v)  # Unit vector
    
    for iteration in range(n_iter):
        # Hessian-vector product
        hv = hvp_finite_diff(model, loss_fn, x, y, v)
        
        # Rayleigh quotient (eigenvalue estimate)
        eigenvalue = np.dot(v, hv)
        
        # Deflate: v ← v_new (iterate)
        v = hv / np.linalg.norm(hv)
        
        # Check convergence
        if iteration > 0 and abs(eigenvalue - prev_eigenvalue) < tolerance:
            break
        
        prev_eigenvalue = eigenvalue
    
    return eigenvalue, v
```

**Interpretation:**
- λ_max ≈ 1 → Flat minimum (good)
- λ_max >> 1 → Sharp minimum (bad)

### Approach 3: Full Spectrum via Lanczos

Build a tridiagonal matrix T whose eigenvalues approximate H's eigenvalues:

```python
def hessian_spectrum(model, loss_fn, x, y, n_eigenvalues=10, lanczos_iter=50):
    """Lanczos algorithm for spectral approximation."""
    
    # Start with random vector
    v = np.random.randn(n_params)
    v = v / np.linalg.norm(v)
    
    V = []     # Orthonormal basis vectors
    T = []     # Tridiagonal matrix
    
    for k in range(lanczos_iter):
        # Hessian-vector product
        w = hvp_finite_diff(model, loss_fn, x, y, v)
        
        # Compute alpha (diagonal of T)
        alpha = np.dot(v, w)
        T_diag.append(alpha)
        
        # Gram-Schmidt orthogonalization
        w = w - alpha * v
        if k > 0:
            beta = np.linalg.norm(w_prev)
            w = w - beta * v_prev
            T_subdiag.append(beta)
        
        # Normalize
        beta_new = np.linalg.norm(w)
        if beta_new < 1e-10:
            break
        v_new = w / beta_new
        
        V.append(v)
        v_prev, v = v, v_new
    
    # T is a tridiagonal matrix. Compute its eigenvalues
    eigenvalues = np.linalg.eigvals(T)
    
    return sorted(eigenvalues, reverse=True)[:n_eigenvalues]
```

**Why Lanczos?**
- Builds tridiagonal matrix T by projecting H onto a Krylov subspace
- Eigenvalues of T approximate extremal eigenvalues of H
- Much cheaper than full diagonalization

### Sharpness Metrics

#### **ε-Sharpness (Keskar et al., 2017)**

Maximum loss increase within ρ-ball:

$$S(\theta, \rho) = \max_{\|\epsilon\| \leq \rho} \left[ L(\theta + \epsilon) - L(\theta) \right]$$

**Approximation via HVP:**
$$S(\theta, \rho) \approx \rho \cdot \lambda_{\max} + \text{higher order}$$

```python
def epsilon_sharpness(model, loss_fn, x, y, rho=0.05, n_directions=10):
    """Estimate ε-sharpness."""
    
    loss_theta = model(x).loss(y).item()
    
    max_increase = 0.0
    
    for _ in range(n_directions):
        # Random direction
        v = np.random.randn(n_params)
        v = v / np.linalg.norm(v)
        
        # Perturb and evaluate
        theta, shapes = flatten_params(model)
        set_params(model, theta + rho * v)
        loss_perturbed = model(x).loss(y).item()
        set_params(model, theta)  # Restore
        
        increase = loss_perturbed - loss_theta
        max_increase = max(max_increase, increase)
    
    return max_increase
```

**Interpretation:**
- Sharpness < 0.1 → Flat (good)
- Sharpness > 1.0 → Sharp (potentially bad)

---

## 4. Neural Collapse: What Happens at Convergence

From Papyan et al. (2020): Late-stage training exhibits surprising geometric structure.

### The 4 Phenomena (NC1-NC4)

#### **NC1: Within-Class Variance Collapse**

As training progresses, features for the same class cluster tightly:

$$\Sigma_c = \frac{1}{|S_c|} \sum_{i \in S_c} (h_i - \mu_c)(h_i - \mu_c)^T \to 0$$

```python
def measure_nc1(embeddings, labels, num_classes):
    """Measure within-class feature variance."""
    
    nc1_values = []
    
    for c in range(num_classes):
        # Features from class c
        embeddings_c = embeddings[labels == c]
        
        # Class mean
        mu_c = embeddings_c.mean(axis=0)
        
        # Scatter matrix
        scatter = (embeddings_c - mu_c).T @ (embeddings_c - mu_c)
        
        # Frobenius norm (variance measure)
        nc1 = np.linalg.norm(scatter, 'fro')
        nc1_values.append(nc1)
    
    return np.mean(nc1_values)  # Average across classes
```

**Why it matters:** Signals that features have "finished learning" class-specific structure.

#### **NC2: Features Form Equiangular Tight Frame (ETF)**

Class means approximate vertices of a regular simplex:

```python
def measure_nc2(embeddings, labels, num_classes):
    """Measure ETF residual."""
    
    # Compute class means
    class_means = []
    for c in range(num_classes):
        mean = embeddings[labels == c].mean(axis=0)
        class_means.append(mean)
    
    # Stack as rows of matrix
    M = np.array(class_means)  # (num_classes, embedding_dim)
    
    # ETF has property: M @ M.T is nearly constant diagonal
    # All off-diagonals should be equal
    G = M @ M.T / np.linalg.norm(M[0])  # Gram matrix
    
    # Expected value for ETF
    diag = np.diag(G)
    off_diag = G[np.where(~np.eye(num_classes, dtype=bool))]
    
    # If ETF: all off-diag should be  ≈ -1/(K-1)
    expected_off_diag = -1.0 / (num_classes - 1)
    
    nc2 = np.sum((off_diag - expected_off_diag)**2) ** 0.5
    
    return nc2
```

**Visualization:**
```
For K=3 classes, ETF is simplex:
         ↗ Class 1
       ╱   \
    ╱       \ ↘ Class 2
  └─────────→
    Class 3

All edges equal length, balanced angles.
```

#### **NC3: Classifier Weight Norms Align with Class Means**

The classifier weights W become parallel to class means:

```python
def measure_nc3(model, embeddings, labels, num_classes):
    """Measure classifier weight-mean alignment."""
    
    # Extract classifier weights
    W = model.classifier.weight.data  # (num_classes, embedding_dim)
    
    # Class means
    class_means = []
    for c in range(num_classes):
        mean = embeddings[labels == c].mean(axis=0)
        class_means.append(mean)
    M = np.array(class_means)
    
    # Normalize both
    W_norm = W / np.linalg.norm(W, axis=1, keepdims=True)
    M_norm = M / np.linalg.norm(M, axis=1, keepdims=True)
    
    # Cosine similarity (should be close to 1)
    alignment = np.mean(np.diag(W_norm @ M_norm.T))
    
    return alignment  # ≈ 1 means aligned
```

#### **NC4: Nearest Class-Mean Classifier Accuracy**

Classify by proximity to class means (no softmax weights needed):

```python
def measure_nc4(embeddings, labels, num_classes):
    """Nearest class-mean classification accuracy."""
    
    # Compute class means
    class_means = []
    for c in range(num_classes):
        mean = embeddings[labels == c].mean(axis=0)
        class_means.append(mean)
    M = np.array(class_means)
    
    # Classify each point by nearest class mean
    distances = np.linalg.norm(embeddings[:, np.newaxis, :] - M[np.newaxis, :, :], axis=2)
    predictions = np.argmin(distances, axis=1)
    
    accuracy = (predictions == labels).mean()
    
    return accuracy
```

**Why all 4 matter:** Together they indicate convergence to a geometric regime where:
- Features cluster by class
- Classifier becomes redundant (geometry does the work)
- Model has "learned" all it can

---

## 5. Gradient Noise Scale: Finding Optimal Batch Size

From McCandlish et al. (2018):

$$\mathbb{E}[\|\nabla L\|^2] = \|\mathbb{E}[\nabla L]\|^2 + \frac{\text{tr}(\Sigma)}{B}$$

where:
- Left side: squared gradient magnitude
- First term: signal (same for all B)
- Second term: noise (decreases with batch size B)
- Σ: gradient covariance matrix

### Critical Batch Size

$B_{\text{noise}}$ is where signal = noise:

$$B_{\text{noise}} = \frac{\text{tr}(\Sigma)}{\|\mathbb{E}[\nabla L]\|^2}$$

**Practical interpretation:**
- Below B_noise: larger batches give linear speedup (noise-dominated)
- Above B_noise: larger batches have diminishing returns (signal-dominated)

### Estimation Algorithm

```python
def gradient_noise_scale(model, loss_fn, x, y, B_small=16, B_large=None, n_samples=10):
    """Estimate B_noise, g_signal, g_noise."""
    
    N = len(x)
    if B_large is None:
        B_large = min(N, B_small * 8)
    
    g_small_norms = []
    g_large_norms = []
    
    for _ in range(n_samples):
        # Small batch
        idx_s = np.random.choice(N, B_small, replace=False)
        model.zero_grad()
        logits = model(Tensor(x[idx_s]))
        loss = loss_fn(logits, y[idx_s])
        loss.backward()
        g_s = flatten_grads(model)
        g_small_norms.append(np.dot(g_s, g_s))  # ||g||²
        
        # Large batch
        idx_l = np.random.choice(N, B_large, replace=False)
        model.zero_grad()
        logits = model(Tensor(x[idx_l]))
        loss = loss_fn(logits, y[idx_l])
        loss.backward()
        g_l = flatten_grads(model)
        g_large_norms.append(np.dot(g_l, g_l))  # ||g||²
    
    E_gs_sq = np.mean(g_small_norms)  # E[||g_B_small||²]
    E_gl_sq = np.mean(g_large_norms)  # E[||g_B_large||²]
    
    # From formula: E[||g_B||²] = ||G||² + tr(Σ)/B
    # So: ||G||² = (B_large*E_gl - B_small*E_gs) / (B_large - B_small)
    #     tr(Σ) = B_s*B_l*(E_gs - E_gl) / (B_l - B_s)
    
    g_signal_sq = (B_large * E_gl_sq - B_small * E_gs_sq) / (B_large - B_small)
    g_noise = B_small * B_large * (E_gs_sq - E_gl_sq) / (B_large - B_small)
    
    b_noise = g_noise / g_signal_sq
    
    return b_noise, g_signal_sq, g_noise
```

### Application: Optimal Scaling

Once you know B_noise:

```
If B_noise = 2000 samples:
  - Current batch size B = 128
  - Can scale to ≈ 2000 with linear speedup
  - Beyond 2000: diminishing returns
```

**Example from paper:**
- ResNet on ImageNet: B_noise ≈ 450
- With 256 GPUs (batch size 32K): operates far above B_noise
- Threading/pipelining becomes critical

---

## 6. Attention Head Analysis: What Do Heads Learn?

```python
def analyze_attention_head(q, k, v, d_k):
    """Analyze a single attention head."""
    
    # Scaled dot-product attention
    scores = (q @ k.T) / np.sqrt(d_k)  # (T, T)
    attn = softmax(scores, axis=-1)    # (T, T)
    output = attn @ v                   # (T, d_k)
    
    # Metrics
    
    # 1. Entropy: How concentrated?
    entropy = -np.sum(attn * np.log(attn + 1e-10))  # Sum over all positions
    # Low entropy = focused on few positions
    # High entropy = distributed attention
    
    # 2. Sparsity: How many positions get weight?
    sparsity = np.sum(attn > 0.1) / attn.size
    
    # 3. Singular value decomposition of attention
    U, S, Vt = np.linalg.svd(attn, full_matrices=False)
    
    # Effective rank
    normalized_s = S / S.sum()
    effective_rank = np.exp(-np.sum(normalized_s * np.log(normalized_s)))
    
    # 4. Head importance: How much does this head contribute?
    # Measured by output norm or gradient importance
    importance = np.linalg.norm(output)
    
    return {
        'entropy': entropy,
        'sparsity': sparsity,
        'singular_values': S,
        'effective_rank': effective_rank,
        'importance': importance
    }
```

**Findings from Vision Transformers:**
- Early heads: broad, distributed attention (global context)
- Middle heads: spatially localized (e.g., 3×3 neighborhoods)
- Late heads: class token focused (preparing for classification)

---

## Summary of Advanced Topics

| Component | Purpose | Key Insight |
|-----------|---------|------------|
| **Reverse-mode AD** | Auto-compute gradients | Topological sort + chain rule traversal |
| **SAM** | Find flat minima | 2-step: perturb to worst point, descend |
| **Hessian Analysis** | Measure loss landscape | HVP via finite diff (cheap!) |
| **Neural Collapse** | Detect convergence mode | 4 phenomena (variance, ETF, alignment, accuracy) |
| **Gradient Noise Scale** | Optimal batch size | Signal vs noise crossover point |
| **Attention Analysis** | Interpretability | Entropy, sparsity, effective rank per head |

All of these are **non-obvious** techniques that distinguish research-grade code from tutorials.

