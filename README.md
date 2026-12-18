# NeuralForge v0.3.0

A reverse-mode automatic differentiation engine and a small neural-network library in Python and NumPy.

Status, 2026-09-29: the autograd, modules, and tests are the project. The research-findings table that used to sit here is removed. Those rows were not backed by a committed log. Parent notes under `Disecting_DL/` that say MNIST 97% or CIFAR-10 85% was achieved are wrong; those figures are targets in `examples/train_mnist.py` and `examples/train_cifar10.py`. Parity tests cover a subset of operations, not every layer. MLflow is a compose sidecar, not a call from the training scripts. There is no public GitHub remote yet, so do not treat CI badges as a published pipeline.

Python 3.10 or newer. Create a virtual environment and `pip install -r requirements.txt`. Do not commit `.venv`, `.env`, or coverage reports.

## What the code contains

### First-order infrastructure
- Autograd with hand-derived backward ops and finite-difference checks in `tests/test_ops.py`
- `nn.Module` pieces: Linear, Conv2d, BatchNorm, LayerNorm, Dropout, MultiHeadAttention, TransformerBlock
- Optimizers: SGD, Adam, AdamW, and SAM (Foret et al., ICLR 2021)
- PyTorch parity tests in `tests/test_parity.py` for linear layers and cross-entropy, not for convolution, attention, or SAM

### Second-order analysis (the research)

1. **Hessian Analysis** — Hessian-vector products via finite differences, power iteration for λ_max, Lanczos algorithm for spectral approximation, Hutchinson's stochastic trace estimator, ε-sharpness (Keskar et al., 2017)

2. **SAM Optimizer** — Sharpness-Aware Minimization (Foret et al., ICLR 2021). The optimizer is implemented. A sharpness comparison is not a checked-in result until `experiments/sharpness_study.py` writes a log.

3. **Neural Collapse** (Papyan et al., 2020) — Measures NC1-NC4: within-class variability collapse, simplex ETF convergence, classifier-feature alignment, nearest class-mean agreement.

4. **Gradient Noise Scale** (McCandlish et al., 2018) — Estimates B_noise, the critical batch size where gradient noise transitions from dominating to negligible. Determines optimal parallelism.

5. **Depth Study** — `experiments/depth_study.py` measures gradient-norm ratios across depths. A numeric vanishing-gradient claim is not a checked-in result.

6. **Attention Introspection** — Per-head entropy, sparsity, QK^T singular value decomposition, effective rank, head importance estimation.

7. **Effective Rank** (Roy & Vetterli, 2007) — Shannon-entropy-based rank of weight matrices. Detects low-rank degeneration.

### Formal derivations

**[docs/DERIVATIONS.md](docs/DERIVATIONS.md)** — Self-contained derivations for:

- Reverse-mode AD and fan-out correctness; complexity \(O(|V|+|E|)\)
- Adam bias correction (why \(\hat{m}_t = m_t/(1-\beta_1^t)\))
- Hutchinson trace estimator unbiasedness \(\mathbb{E}[z^\top H z] = \operatorname{tr}(H)\)
- HVP by finite differences \(Hv \approx (\nabla L(\theta+\varepsilon v) - \nabla L(\theta-\varepsilon v))/(2\varepsilon)\)
- Why SAM approximates \(\min_\theta \max_{\|\varepsilon\|\leq\rho} L(\theta+\varepsilon)\)
- Neural collapse and ETF geometry; gradient decay in deep ReLU nets; gradient noise scale \(B_{\text{noise}}\); attention scaling by \(1/\sqrt{d_k}\)

These back the “real test”: if you can derive them, the project reflects deep understanding.

## Project structure

```
neuralforge/
    tensor.py              Tensor class with reverse-mode autograd
    ops.py                 25+ differentiable ops (hand-derived backward)
    nn/                    Module system, layers, losses
    optim/                 SGD, Adam, AdamW, SAM, LR schedulers
    data/                  DataLoader, MNIST/CIFAR-10/Shakespeare
    analysis/
        gradient_flow.py     Gradient stats, health check, SNR
        profiler.py          Layer timing and memory profiling
        training_monitor.py  Per-step tracking + anomaly detection
        hessian.py           HVP, eigenvalues, spectrum, trace, sharpness
        research_metrics.py  Gradient noise scale, neural collapse, effective rank
        attention.py         Entropy, sparsity, QK^T SVD, head importance
    viz/
        plots.py             Standard training visualizations
        research_plots.py    Hessian spectrum, sharpness comparison,
                             neural collapse, effective rank, noise scale
    bridge/                PyTorch interop and parity tests
    experiments/
        sharpness_study.py   SGD vs Adam vs SAM: sharpness at convergence
        depth_study.py       Gradient flow vs depth ± normalization
```

## 🚀 Quick Start

### Option 1: Local Setup (Recommended for Development)

```bash
# Clone the repository
git clone <repo-url>
cd AIModelCore__Autograd-Transformer-Optimization

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt

# Run tests to verify installation
pytest tests/ -v

# Train MLP on MNIST. The script's target is >97% in 10 epochs.
# That number is a goal in the file header, not a result checked into this repo.
python examples/train_mnist.py
```

### Option 2: Docker (Recommended for Reproducibility)

```bash
# Build and run with docker-compose
docker-compose up -d

# Access Jupyter notebook at http://localhost:8888
# Access MLflow UI at http://localhost:5000

# Run tests in container
docker-compose exec neuralforge pytest tests/ -v

# Train models in container
docker-compose exec neuralforge python examples/train_mnist.py
```

### Option 3: Using Makefile

```bash
# Install dependencies
make install

# Run all tests with coverage
make test

# Run benchmarks
make benchmark

# Train MNIST
make train-mnist

# Start MLflow tracking server
make mlflow
```

### Quick Examples

```bash
# Run gradient checks and parity tests
pytest tests/ -v

# Train ResNet on CIFAR-10
python examples/train_cifar10.py

# Train mini-GPT on Shakespeare
python examples/train_shakespeare.py

# Run the full research walkthrough
python NeuralForge_Deep_Dive.py

# Or open the notebook
jupyter notebook NeuralForge_Deep_Dive.ipynb
```

## Usage: Research Analysis

### Hessian Analysis

```python
from neuralforge.analysis import HessianAnalyzer

analyzer = HessianAnalyzer(model, loss_fn)
report = analyzer.full_report(x_batch, y_batch)
# report contains: top_eigenvalue, spectrum, trace, sharpness
```

### SAM Optimizer

```python
from neuralforge.optim import SAM

optimizer = SAM(model.parameters(), lr=0.1, rho=0.05)

def closure():
    optimizer.zero_grad()
    loss = criterion(model(Tensor(x)), y)
    loss.backward()
    return loss.item()

loss = optimizer.step_full(closure)
```

### Neural Collapse

```python
from neuralforge.analysis import neural_collapse_metrics

nc = neural_collapse_metrics(model, x, y, n_classes=10)
# nc contains: NC1-NC4, class mean cosine matrix, accuracies
```

### Gradient Noise Scale

```python
from neuralforge.analysis import gradient_noise_scale

b_noise, g_signal, g_noise = gradient_noise_scale(
    model, loss_fn, x_train, y_train,
    small_batch=16, large_batch=256
)
# b_noise = critical batch size for linear scaling
```

### Sharpness Study (full experiment)

```python
from neuralforge.experiments import run_sharpness_study

results = run_sharpness_study(
    x_train, y_train, x_test, y_test,
    model_fn=lambda: MLP(), n_epochs=5
)
# Trains SGD/Adam/AdamW/SAM, measures sharpness at convergence
```

## References

- Foret et al., "Sharpness-Aware Minimization for Efficiently Improving Generalization", ICLR 2021
- Papyan et al., "Prevalence of Neural Collapse during the terminal phase of deep learning training", 2020
- McCandlish et al., "An Empirical Model of Large-Batch Training", 2018
- Keskar et al., "On Large-Batch Training for Deep Learning: Generalization Gap and Sharp Minima", ICLR 2017
- Ghorbani et al., "An Investigation into Neural Net Optimization via Hessian Eigenvalue Density", 2019
- Roy & Vetterli, "The Effective Rank: A Measure of Effective Dimensionality", 2007
- Voita et al., "Analyzing Multi-Head Self-Attention: Specialized Heads Do the Heavy Lifting", ACL 2019

## Tech Stack

- **Python 3.10+** — core language
- **NumPy** — tensor operations backend (same BLAS as PyTorch CPU)
- **SciPy** — numerical utilities
- **matplotlib** — publication-quality visualization
- **PyTorch** — reference for validation and comparison
- **pytest** — test suite

## 🔬 MLOps & Experiment Tracking

NeuralForge integrates with MLflow for experiment tracking:

```python
import mlflow
from neuralforge import nn, optim

# Start MLflow run
with mlflow.start_run():
    model = nn.Sequential([nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10)])
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    
    for epoch in range(10):
        loss = train_epoch(model, optimizer, train_loader)
        mlflow.log_metric("train_loss", loss, step=epoch)
    
    mlflow.log_params({"lr": 1e-3, "architecture": "MLP"})
```

Access MLflow UI:
```bash
make mlflow  # Open http://localhost:5000
```

## 🚢 Deployment & CI/CD

### Docker Deployment

```bash
docker build -t neuralforge:latest .
docker run -it neuralforge:latest
```

### CI/CD Pipeline

Automated on every push/PR:
- ✅ Linting (Ruff, Black, isort)
- ✅ Type checking (mypy)
- ✅ Testing with coverage (80%+)
- ✅ Performance benchmarks
- ✅ Docker build

```bash
# Run CI locally
make lint && make test && make docker-build
```

## 🤝 Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup and guidelines.

```bash
make install-dev
make pre-commit-install
# ... make changes ...
make format && make lint && make test
```

## 📄 License

MIT License

---

**Last Updated**: February 2026
