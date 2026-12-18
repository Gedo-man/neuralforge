# NeuralForge — Full Code Walkthrough

This document walks through **every major component** of the project so you understand what each file does and how it fits together. At the end, there’s a short assessment of whether this is a “decent” ML project.

---

## 1. What This Project Is

**NeuralForge** is a **from-scratch deep learning framework** in Python + NumPy. It is **not** a thin wrapper around PyTorch or TensorFlow. It implements:

- **Reverse-mode automatic differentiation** (autograd)
- **Neural network layers** (Linear, Conv2d, BatchNorm, LayerNorm, Attention, Transformer)
- **Optimizers** (SGD, Adam, AdamW, **SAM**)
- **Second-order / research tools**: Hessian analysis, neural collapse, gradient noise scale, sharpness studies

So it’s both an **educational** “build your own PyTorch” and a **research platform** for loss-landscape and optimization experiments.

---

## 2. Project Layout (High Level)

```
neuralforge/
  tensor.py       # Tensor + autograd engine
  ops.py          # All differentiable ops (forward + backward)
  nn/             # Layers (Linear, Conv, Norm, Attention, etc.)
  optim/          # SGD, Adam, AdamW, SAM, schedulers
  data/           # DataLoader, MNIST/CIFAR-10/Shakespeare loaders
  analysis/       # Hessian, neural collapse, gradient flow, etc.
  viz/            # Plotting (training curves, research plots)
  bridge/         # PyTorch interop (export/import weights, parity tests)
  experiments/    # Scripts: sharpness study, depth study
examples/         # train_mnist.py, train_cifar10.py, train_shakespeare.py
tests/            # Gradient checks, PyTorch parity
```

---

## 3. Core: `tensor.py` — The Tensor and Autograd Engine

**Purpose:** A multi-dimensional array that **remembers** how it was computed so we can compute gradients with respect to its inputs.

**Important fields:**

- `data` — NumPy array (the actual values).
- `requires_grad` — Whether to track this tensor for gradients.
- `grad` — After `backward()`, holds ∂(scalar_output)/∂(this_tensor).
- `_parents` — Tensors that were used to compute this one (for the graph).
- `_backward_fn` — Function to call in the backward pass to propagate gradients to parents.

**Backward pass (`backward`):**

1. **Topological sort** of the computation graph (so we visit nodes after their dependents).
2. Walk nodes in **reverse order** and call each node’s `_backward_fn()`.
3. Each backward function uses `out.grad` and the chain rule to add gradients into `parent.grad`.

So: **every operation** that creates a tensor must register a `_backward_fn` that implements the chain rule for that op. Those backward functions live in `ops.py`.

**Operator overloads:** `__add__`, `__mul__`, `__matmul__`, etc. delegate to `ops.add`, `ops.mul`, `ops.matmul`, so you can write `a + b`, `a @ b` and still build the graph.

---

## 4. Core: `ops.py` — Differentiable Operations

**Purpose:** Every differentiable operation has a **forward** (compute output tensor) and a **backward** (given `out.grad`, add the right amount into each input’s `grad`).

**Helpers:**

- `_ensure_tensor(x)` — Turn Python/NumPy into `Tensor` so all ops work on Tensors.
- `_unbroadcast(grad, shape)` — After an operation that broadcasts (e.g. `a + b` with different shapes), gradients must be **summed** over the broadcast dimensions so the gradient has the same shape as the parameter. This does that.

**Categories of ops:**

| Category   | Examples | Backward idea |
|-----------|----------|----------------|
| Arithmetic| add, mul, sub, div, neg, power | Chain rule: e.g. ∂(a+b)/∂a = 1, so pass `out.grad` to both; for mul, pass `out.grad * b` to a and `out.grad * a` to b. |
| Reductions| sum_op, mean_op, max_op | Expand gradient back to input shape (and for mean divide by count). |
| Shape     | reshape, transpose, flatten, slice_op, concatenate | reshape backward = reshape(grad); transpose backward = transpose with inverse perm; slice backward = scatter grad into full-size tensor. |
| Activations | exp, log, tanh, relu, gelu, sigmoid, softmax, log_softmax | Standard derivatives (e.g. relu: gradient only where x>0). |
| Conv / pool | conv2d_forward, max_pool2d | Implemented via im2col + matmul for conv; backward uses col2im and stored argmax indices for max pool. |
| Embedding | embedding_lookup | Forward: index into weight matrix; backward: scatter grad into weight. |

**Why it matters:** The project claims 25+ hand-derived backward ops and gradient checks. So the **entire** training pipeline (including Conv2d, LayerNorm, attention) is implemented and verified here.

---

## 5. Neural Network: `nn/module.py` — Base Class

**Purpose:** Mirrors PyTorch’s `nn.Module`.

- **Parameter** — A `Tensor` subclass. When you assign a `Parameter` to an attribute (e.g. `self.weight = Parameter(...)`), `__setattr__` registers it in `_parameters` so `parameters()` and `named_parameters()` can collect all trainable weights.
- **Module** — Same idea for submodules: assigning a `Module` registers it in `_modules`. So `parameters()` recurses into children.
- **forward** — Subclasses implement `forward(x)`; `__call__` just calls `forward`.
- **train() / eval()** — Sets `self.training` (used e.g. by Dropout, BatchNorm).
- **zero_grad()** — Sets `p.grad = None` for every parameter.
- **Sequential** — A list of modules; `forward` is “run each module in order”.

---

## 6. Neural Network: Key Layers

**`nn/linear.py` — Linear**

- `y = x @ W^T + b`. Weights initialized with Kaiming-style uniform (scale `1/sqrt(in_features)`).

**`nn/conv.py` — Conv2d**

- Uses `ops.conv2d_forward`, which is implemented via **im2col**: unfold image patches into columns, then one big matrix multiply. Backward in `ops.py` uses `col2im` to scatter gradients back. Kaiming-He init for weights.

**`nn/attention.py` — MultiHeadAttention**

- Q, K, V = three Linear layers on input.
- Reshape to (B, n_heads, T, d_k), then scores = (Q @ K^T) / sqrt(d_k), optional mask, softmax, then @ V.
- Output projection with another Linear. Causal mask is applied by adding -1e9 to future positions before softmax.

**`nn/transformer.py` — TransformerBlock**

- Pre-norm: `x + attention(LayerNorm(x))`, then `x + FFN(LayerNorm(x))`.
- FFN = Linear → GELU → Linear with 4× hidden size. Optional dropout.

**`nn/loss.py`**

- **CrossEntropyLoss**: numerically stable = `log_softmax` then NLL (index into the right class and negate, mean).
- **MSELoss**: mean squared error.

Other files in `nn/` (activations, normalization, dropout, pooling, embedding) follow the same pattern: wrap the corresponding `ops` and register parameters where needed.

---

## 7. Optimizers: `optim/`

**SGD** — Classic update: `p.data = p.data - lr * (grad + weight_decay * p.data)`. Optional momentum: maintain a velocity vector and use it in the update.

**Adam** — First and second moment estimates `m`, `v`; bias correction with `1 - beta^t`; update: `p -= lr * m_hat / (sqrt(v_hat) + eps)`. Weight decay is added to the gradient (L2 regularization style).

**AdamW** — Same as Adam but **decoupled weight decay**: apply `p *= (1 - lr * weight_decay)` before the Adam step, instead of adding to the gradient. Often generalizes better.

**SAM (Sharpness-Aware Minimization)** — Two-step process:

1. **first_step()**: After a normal forward/backward, compute perturbation ε ∝ gradient (scaled so ||ε|| ≈ ρ), then **perturb params**: θ → θ + ε.
2. Second forward + backward at **θ + ε**.
3. **second_step()**: Move params back from θ+ε to θ, then apply the actual optimizer step (SGD with momentum) using the gradient at θ+ε.

So the update is based on the gradient at a “worst-case” nearby point, which pushes the optimizer toward **flatter** minima. This is the ICLR 2021 SAM paper.

**Schedulers** (e.g. in `optim/scheduler.py`) — CosineAnnealing, WarmupCosine, etc. adjust the learning rate over time.

---

## 8. Data: `data/dataloader.py` and `data/datasets.py`

**DataLoader** — Wraps one or more NumPy arrays that share the first dimension. Each iteration:

- Optionally shuffle indices.
- Slice out a batch (e.g. `x[batch_idx]`, `y[batch_idx]`) and yield.

No batching of variable-length sequences; it’s simple and sufficient for MNIST/CIFAR/Shakespeare (with fixed-length sequences).

**Datasets** — `load_mnist()`, `load_cifar10()`, `load_shakespeare()` load data (e.g. from the web or disk) and return NumPy arrays (and vocab for Shakespeare). So the framework is self-contained for the examples.

---

## 9. Analysis: Second-Order and Research Metrics

**`analysis/hessian.py`**

- **HVP (Hessian–vector product)** — Implemented by finite differences: `(∇L(θ+εv) − ∇L(θ−εv)) / (2ε)`. No need for second-order autograd; just two backward passes.
- **top_hessian_eigenvalue** — Power iteration using HVP: repeatedly apply H to a vector and normalize; the Rayleigh quotient gives the largest eigenvalue (max curvature).
- **hessian_spectrum** — Lanczos iteration with HVP to get a tridiagonal matrix whose eigenvalues approximate the extremal eigenvalues of the Hessian.
- **hutchinson_trace** — Estimate tr(H) = E[z^T H z] with Rademacher z; unbiased and only needs HVP.
- **epsilon_sharpness** — Sample random directions in an ε-ball around θ, compute max loss increase; higher = sharper minimum (Keskar et al.).
- **HessianAnalyzer** — Runs the above and returns a report (λ_max, spectrum, trace, sharpness).

**`analysis/research_metrics.py`**

- **gradient_noise_scale** — Estimates the “critical batch size” B_noise from McCandlish et al.: compare gradient norms at small vs larger batch sizes to get signal vs noise; B_noise = noise / signal². Tells you where larger batches stop helping linearly.
- **neural_collapse_metrics** — NC1–NC4 (Papyan et al.): within-class variability collapse, class means forming a simplex ETF, classifier-feature alignment, agreement with nearest-class-mean. Uses penultimate-layer features and last-layer weights.
- **effective_rank** — Shannon entropy of normalized singular values of a matrix; measures “how many dimensions matter.”

**`analysis/attention.py`** — Introspection for attention: per-head entropy, sparsity, SVD of QK^T, effective rank, head importance. Useful for interpreting transformers.

**`analysis/gradient_flow.py`, `training_monitor.py`, `profiler.py`** — Gradient statistics, per-step tracking, timing. Support debugging and benchmarking.

---

## 10. Bridge: `bridge/pytorch_bridge.py`

**Purpose:** Interoperability with PyTorch for validation and deployment.

- **to_pytorch(nf_model, pt_model)** — Copy NeuralForge parameter `.data` into a PyTorch model (by matching `named_parameters()`).
- **from_pytorch(pt_model, nf_model)** — Copy PyTorch → NeuralForge.
- **compare_forward** — Same input through both models; compare outputs (e.g. atol=1e-6).
- **compare_backward** — Same input, same loss; run backward on both; compare parameter gradients.

So you can build a PyTorch model with the same architecture, copy weights from NeuralForge, and check that forward and backward match. The README claims &lt; 1e-15 forward and &lt; 1e-10 backward; tests in `tests/test_parity.py` enforce this.

---

## 11. Examples: What Actually Runs

**`examples/train_mnist.py`**

- Loads MNIST, builds MLP 784→256→10 (ReLU), SGD(lr=0.1, momentum=0.9), CrossEntropyLoss.
- Each epoch: for each batch, `logits = model(xb)`, `loss = criterion(logits, yb)`, `loss.backward()`, `optimizer.step()`.
- Evaluates on test set (no grad, argmax of logits). Target: &gt;97% in 10 epochs.

**`examples/train_cifar10.py`**

- ResNet-18–style model (Conv blocks, BatchNorm, shortcut connections, AdaptiveAvgPool, Linear head).
- Adam + CosineAnnealing. Target: &gt;85% on CIFAR-10 (training on CPU/NumPy is slow).

**`examples/train_shakespeare.py`**

- **MiniGPT**: token + position embeddings, stack of TransformerBlocks, LayerNorm, Linear head. Causal mask so each position only attends to the past.
- AdamW + warmup–cosine schedule. Gets batches of (B, context_length) token indices; labels are shifted by 1 (next-token prediction).
- Can generate text by sampling from the model’s output distribution. Target: loss &lt; 1.5 and recognizable English.

---

## 12. Experiments and Tests

**`experiments/sharpness_study.py`** — Train the same model with SGD, Adam, AdamW, SAM; at convergence, measure ε-sharpness (and optionally λ_max). Compare: SAM should give flatter minima.

**`experiments/depth_study.py`** — Deeper MLPs with and without LayerNorm; measure gradient norms through the network. Shows vanishing gradients without norm, and stabilization with LayerNorm.

**`tests/test_ops.py`** — Finite-difference gradient checks for the ops (perturb each input, compare numerical gradient to backprop gradient).

**`tests/test_parity.py`** — Forward and backward vs PyTorch for Linear, softmax, log_softmax, ReLU, sigmoid, GELU, CrossEntropy. Ensures the implementation matches a reference.

---

## 13. How It All Fits Together

1. **User** builds a model from `nn.*` (e.g. Sequential(Linear, ReLU, Linear)), an optimizer (e.g. SGD), and a loss (CrossEntropyLoss).
2. **Data** comes as NumPy; DataLoader yields batches.
3. **Forward:** Input is wrapped as `Tensor(..., requires_grad=False)`. Each layer uses `ops` (matmul, relu, etc.), which build a graph of Tensors with `_parents` and `_backward_fn`.
4. **Loss** is a scalar Tensor (e.g. mean over batch). User calls `loss.backward()`. Tensor’s backward does topological sort and runs all `_backward_fn`s; parameter Tensors get `.grad` filled.
5. **Optimizer** reads `p.grad` and updates `p.data` (and for SAM, does the two-step perturb-then-update).
6. **Analysis** (Hessian, neural collapse, etc.) uses the same model and loss; it may run extra forward/backward passes (e.g. for HVP) or extract features/weights and compute metrics.

So: one coherent stack from Tensor → ops → nn → optim → data → analysis, with PyTorch used only as a **reference** for correctness.

---

## 14. Is This a “Decent” ML Project?

**Short answer: Yes — it’s a strong, research-oriented ML/systems project.**

**Why it’s good:**

1. **Correctness** — Autograd and 25+ ops with gradient checks; parity tests with PyTorch. So the math is taken seriously.
2. **Breadth** — Not just an MLP: Conv2d, BatchNorm, LayerNorm, multi-head attention, full transformer block, ResNet-style CIFAR model, language model. That’s real systems work.
3. **Research layer** — Hessian (HVP, power iteration, Lanczos, Hutchinson, sharpness), neural collapse (NC1–NC4), gradient noise scale, SAM, depth/vanishing-gradient studies, attention introspection. These are topics from real papers (ICLR, NeurIPS, etc.), not toy exercises.
4. **Documentation** — README, DERIVATIONS.md (math for AD, Adam, Hutchinson, SAM, etc.), CONTRIBUTING, docstrings. Shows you can derive and explain, not just code.
5. **Engineering** — CI (lint, typecheck, tests, benchmarks), Docker, Makefile, optional MLflow. Reproducible and professional.
6. **No black boxes** — Everything is in Python/NumPy; you can read every backward and every layer. Great for learning and for trust in experiments.

**Caveats:**

- **Speed** — NumPy + Python is much slower than PyTorch/JAX on GPU. So “real” large-scale training would use PyTorch; this project is for understanding, teaching, and CPU-friendly research (e.g. sharpness, neural collapse on smaller nets).
- **Scope** — No distributed training, no automatic mixed precision, no exotic ops. That’s intentional: it’s a clean, single-machine, from-scratch framework.

**Summary:** If you want to understand “every bit” of a deep learning stack — from autograd to transformers to second-order analysis — this codebase is an excellent place to do it. It’s more than “decent”; it’s the kind of project that demonstrates deep learning systems and research literacy.

---

*End of walkthrough. For mathematical details (AD, Adam bias correction, Hutchinson, SAM, etc.), see `docs/DERIVATIONS.md`.*
