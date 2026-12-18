# Project 1: NeuralForge -- Automatic Differentiation Engine & Deep Learning Framework

**Difficulty**: 1/5 (Easiest entry point -- pure Python + NumPy, zero external services)
**Estimated Build Time**: 3-4 weeks
**Prerequisites**: Python, NumPy, basic calculus and linear algebra

## Abstract

This project implements a reverse-mode autograd engine and modular deep learning library from first principles **so you have full control over training dynamics and scaling**—useful for debugging, custom ops, and research. It supports arbitrary computation graphs, standard layers (Linear, Conv2d, BatchNorm, LayerNorm, MultiHeadAttention), and optimizers (SGD, Adam); correctness is validated by gradient checks and PyTorch parity on MLP (MNIST >97%), ResNet-18 (CIFAR-10 >85%), and a small Transformer (Shakespeare). Reproducibility (configs, seeds, CI) is there **so experiments are trustworthy** and improvable.

## Research Context

Automatic differentiation is the computational backbone of modern deep learning. Understanding its implementation -- computation graph construction, topological ordering, chain rule application -- is essential for debugging gradient pathologies (vanishing/exploding gradients, NaN propagation), designing custom operations, and contributing to ML framework development. This project follows the algorithmic approach described in Baydin et al., "Automatic Differentiation in Machine Learning: A Survey" (JMLR, 2018).

## Scope & Deliverables

1. **Tensor class** with NumPy backend, gradient accumulation, and computation graph tracking
2. **Operations library**: arithmetic (add, mul, matmul, pow), shape (reshape, transpose, broadcast, slice), reductions (sum, mean, max), activations (ReLU, GELU, sigmoid, softmax, log_softmax)
3. **Backward engine**: topological sort of computation DAG, reverse-mode chain rule traversal
4. **nn.Module system**: parameter registration, recursive traversal, train/eval modes
5. **Layers**: Linear, Conv2d (im2col), BatchNorm, LayerNorm, Dropout, MultiHeadAttention, Embedding
6. **Optimizers**: SGD with momentum, Adam/AdamW with bias correction
7. **Training infrastructure**: DataLoader, CrossEntropyLoss, MSELoss, learning rate schedulers
8. **Three trained models** with published accuracy and PyTorch parity benchmarks
9. **Gradient checking suite**: numerical finite-difference validation for every operation

## Architecture

```mermaid
flowchart TB
    subgraph engine [Autograd Engine]
        Tensor[Tensor - data + grad + graph]
        CompGraph[Computation Graph Builder]
        Backward[Backward Pass - topological sort + chain rule]
        Tensor --> CompGraph
        CompGraph --> Backward
    end

    subgraph ops [Operations Library]
        MathOps[Math - add / mul / matmul / pow]
        ShapeOps[Shape - reshape / transpose / slice / broadcast]
        ReduceOps[Reduce - sum / mean / max]
        ActivationOps[Activations - relu / gelu / sigmoid / softmax]
    end

    subgraph nn [Neural Network Library]
        Module[nn.Module - parameter tracking]
        Linear[nn.Linear]
        Conv2d[nn.Conv2d - im2col]
        Norm[nn.BatchNorm / LayerNorm]
        Attention[nn.MultiHeadAttention]
        Loss[CrossEntropyLoss / MSELoss]
    end

    subgraph training [Training Infrastructure]
        DataLoader[DataLoader - batching / shuffling]
        Optimizer[Optimizers - SGD / Adam]
        Scheduler[LR Schedulers - cosine / warmup]
        Trainer[Training Loop]
    end

    subgraph models [Trained Models]
        MLP[MLP on MNIST - 97%+]
        ResNet[ResNet-18 on CIFAR-10 - 85%+]
        MiniGPT[Mini GPT on Shakespeare]
    end

    engine --> ops
    ops --> nn
    nn --> training
    training --> models
```

## Tech Stack

- **Python 3.10+** -- core language
- **NumPy** -- tensor operations backend
- **SciPy** (minimal, for im2col utilities if needed)
- **PyTorch** -- reference implementation for gradient checking and parity tests
- **matplotlib** -- training curves and visualization
- **pytest** -- test suite
- No Docker, no databases, no APIs, no cloud -- pure algorithmic code

## Implementation Roadmap

### Phase 1: Autograd Engine + MLP (Days 1-10)

**File structure**:
```
neuralforge/
    tensor.py          # Tensor class with autograd
    ops.py             # Forward/backward for each operation
    nn/
        module.py      # nn.Module base class
        linear.py      # nn.Linear
        activations.py # ReLU, GELU, Sigmoid, Softmax
        loss.py        # CrossEntropyLoss, MSELoss
    optim/
        sgd.py         # SGD with momentum
        adam.py        # Adam with bias correction
    data/
        dataloader.py  # Batching + shuffling
    tests/
        test_ops.py    # Gradient checking for every op
        test_parity.py # PyTorch parity checks
    examples/
        train_mnist.py
```

**Step-by-step**:
1. Implement `Tensor` class: wraps `np.ndarray`, has `.data`, `.grad`, `.requires_grad`, `._backward_fn`, `._parents`
2. Implement `add`: forward returns new Tensor with `_parents = (a, b)` and `_backward_fn` that distributes gradient to both parents
3. Implement `mul`, `matmul`, `pow`, `sum`, `mean`, `reshape`, `transpose` with correct backward functions
4. Implement `backward()`: build set of all ancestor nodes (DFS), topological sort (Kahn's algorithm), iterate in reverse calling each `_backward_fn`
5. **Test**: numerical gradient check for every operation. For each op, compute `(f(x+h) - f(x-h)) / 2h` and compare to autograd gradient. Assert relative error < 1e-5 for float64
6. Implement `nn.Module`: `parameters()` returns all `Tensor` objects with `requires_grad=True`, recursively traverses child modules
7. Implement `nn.Linear`: `W @ x + b` with proper initialization (Kaiming/Xavier)
8. Implement `ReLU`: forward `max(0, x)`, backward `grad * (x > 0)`
9. Implement `SGD`: `param.data -= lr * param.grad`
10. Implement `CrossEntropyLoss`: numerically stable `log_softmax` + `nll_loss`
11. Implement `DataLoader`: accepts numpy arrays, yields batches, shuffles per epoch
12. **Train MLP on MNIST**: 2 layers, 784 -> 256 -> 10, ReLU activation, SGD lr=0.01. Target: >97% accuracy in 10 epochs
13. **Validate**: Run same architecture in PyTorch, confirm matching accuracy within 0.5%

### Phase 2: CNN + ResNet (Days 10-20)

14. Implement `im2col`: unfold image patches into columns matrix. For Conv2d(in_channels=C, out_channels=F, kernel=K): input (N,C,H,W) -> patches matrix (N*H_out*W_out, C*K*K). Weight matrix: (F, C*K*K). Output = patches @ weight.T -> reshape to (N,F,H_out,W_out)
15. Implement `col2im` for backward pass (scatter gradients back to spatial locations)
16. Implement `Conv2d` layer wrapping im2col/col2im
17. Implement `BatchNorm`: running mean/var during training, fixed stats during eval. Backward through the normalization
18. Implement `MaxPool2d`: forward takes max in each window, backward sends gradient only to max position
19. Implement `Adam` optimizer: first moment (mean), second moment (variance), bias correction
20. Build `ResNet-18`: follow the exact PyTorch architecture. BasicBlock: Conv -> BN -> ReLU -> Conv -> BN + skip connection. 4 stages of [2,2,2,2] blocks. Global average pool -> Linear(512, 10)
21. **Train on CIFAR-10**: Adam lr=0.001, batch_size=128, 50 epochs, basic augmentation (random crop, horizontal flip via numpy). Target: >85% accuracy
22. **Validate**: Compare training curves against PyTorch implementation

### Phase 3: Transformer + Language Model (Days 20-28)

23. Implement `Embedding`: lookup table, backward scatters gradients to selected rows
24. Implement positional encoding (sinusoidal, fixed)
25. Implement `scaled_dot_product_attention`: Q @ K.T / sqrt(d_k), apply causal mask (set future positions to -inf before softmax), softmax, @ V
26. Implement `MultiHeadAttention`: split into heads, parallel attention, concatenate, project
27. Implement `TransformerBlock`: LayerNorm -> MultiHeadAttention -> residual -> LayerNorm -> FFN (Linear -> GELU -> Linear) -> residual
28. Build mini-GPT: Embedding + N TransformerBlocks + LayerNorm + Linear head. Config: 4 layers, 4 heads, d_model=128, context_length=256
29. **Train on Tiny Shakespeare**: character-level tokenization, predict next character. Train until loss < 1.5 and generated text is recognizably English
30. Generate samples and include in README

## Key Algorithms (with implementation notes)

- **Reverse-mode autodiff**: Each op creates a closure capturing its inputs. `backward()` visits nodes in reverse topological order. Gradients are accumulated (not replaced) to handle fan-out correctly (same tensor used multiple times).
- **Im2col convolution**: The key insight is that convolution is matrix multiplication in disguise. This approach is simpler to implement correctly than sliding-window loops and uses optimized BLAS routines via NumPy.
- **Numerically stable log-softmax**: Compute `x - max(x) - log(sum(exp(x - max(x))))`. Never compute `exp(x)` for large x directly.
- **Adam bias correction**: Without correction, the first few steps use severely underestimated moments (initialized to zero). `m_corrected = m / (1 - beta1^t)`.

## Evaluation Criteria

| Benchmark | Target | Validation Method |
|-----------|--------|-------------------|
| Gradient checking (all ops) | Relative error < 1e-5 | Finite differences vs. autograd |
| MNIST MLP | Accuracy > 97% | Compare to PyTorch (within 0.5%) |
| CIFAR-10 ResNet-18 | Accuracy > 85% | Compare to PyTorch (within 1%) |
| Shakespeare LM | Loss < 1.5, coherent text | Manual inspection + perplexity |
| Forward pass parity | Max abs diff < 1e-6 | Layer-by-layer comparison with PyTorch |
| Backward pass parity | Max abs diff < 1e-5 | Gradient comparison with PyTorch |

## What This Demonstrates

- Implementation-level understanding of automatic differentiation (not just API usage)
- Correct implementation of CNN, BatchNorm, Attention from mathematical definitions
- Ability to train real models to published benchmark accuracy
- Engineering rigor: comprehensive gradient checking, cross-framework validation
- Software design: clean modular architecture mirroring PyTorch's design

## Resource Plan & Deployment

**Development**: Personal PC (any OS, no GPU needed)
**Training**: University supercomputer for CIFAR-10 ResNet-18 and mini-GPT (faster, but CPU works in ~6-10 hours)
**Web Demo**: Not required -- this is a code library. Deliverables are:
- GitHub repo with code, tests, benchmark tables
- Jupyter notebooks (can host on Google Colab links in README for free)
- Training curves and accuracy tables in README

**Cost: $0** -- Pure Python + NumPy. MNIST, CIFAR-10, Tiny Shakespeare are all free public datasets.

**All dependencies are free and open-source**:
- Python, NumPy, SciPy, matplotlib, pytest
- PyTorch (reference only, for gradient checking validation)
- No APIs, no cloud, no Docker, no databases

## Job-Market Alignment Upgrades

1. Add a **model systems benchmark harness** that compares NeuralForge and PyTorch on throughput, memory, and numerical stability under mixed precision.
2. Add a **paper replication track**: replicate one modern training trick (e.g., cosine warm restarts, label smoothing, flash-attn style approximation note) and report gains.
3. Add a **C++ inference extension (optional)** for one model path to demonstrate Python + C/C++ interoperability expected in systems roles.
4. Add reproducibility artifacts: fixed seeds, config files, and benchmark scripts for CI smoke tests.

## Rewrite Scope (Approved Direction)

**Primary application**: a publishable DL systems lab used to benchmark optimization and architecture decisions before production model training.

**In scope**:
- Optimization dynamics experiments (SGD vs AdamW vs custom variants)
- Architecture-level tests (CNN/Transformer) with controlled scaling studies
- Reproducible benchmark suite and report-ready figures

**Out of scope**:
- Product UI, chat agent behavior, retrieval systems, or ROS integration

**Acceptance criteria**:
- Full reproducibility from a single config set
- Benchmark report with statistical comparison and confidence intervals
- At least one systems-level insight not obvious from default PyTorch usage

## Skills Covered
`Deep Learning` `Automatic Differentiation` `Backpropagation` `CNN` `Transformer` `Attention` `NumPy` `Linear Algebra` `Software Architecture` `Python` `Optimization` `Numerical Computing`
