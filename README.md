# NeuralForge

**Live website:** https://gedo-man.github.io/neuralforge/

A reverse-mode automatic differentiation engine and a small neural-network library, written from scratch in Python and NumPy.

It does what `loss.backward()` does in PyTorch, with every gradient derived by hand, so the whole training stack can be read and checked line by line.

> **Status: being rebuilt.** The autograd core, layers, optimizers and Hessian tools are tested. The other analysis tools, the plots, the data loaders and the example scripts mostly are not. Results from the MNIST optimizer runs and the depth study are in `results/`. Any accuracy number in an example script is a target, not a measurement.

## What is in it

| Part | Files | What it does |
| --- | --- | --- |
| Autograd | `neuralforge/tensor.py` | `Tensor` records how it was computed; `backward()` applies the chain rule in reverse |
| Operations | `neuralforge/ops.py` | 25+ ops with hand-written gradients: arithmetic, reductions, reshapes, activations, softmax, conv (im2col), pooling, embedding |
| Layers | `neuralforge/nn/` | `Module`, Linear, Conv2d, BatchNorm, LayerNorm, Dropout, Embedding, MultiHeadAttention, TransformerBlock, losses |
| Optimizers | `neuralforge/optim/` | SGD (momentum), Adam, AdamW, SAM, learning-rate schedulers |
| Analysis | `neuralforge/analysis/` | Hessian eigenvalues and trace, sharpness, gradient flow, neural collapse, attention statistics |
| Data | `neuralforge/data/` | DataLoader and MNIST / CIFAR-10 / Shakespeare downloaders |

How each part works, from first principles: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md). The maths behind each gradient and estimator: [docs/DERIVATIONS.md](docs/DERIVATIONS.md).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,viz]"
pytest -q
```

```python
import numpy as np
from neuralforge import Tensor

x = Tensor(np.array([2.0, 3.0]), requires_grad=True)
y = (x * x).sum()      # y = x0^2 + x1^2
y.backward()
print(x.grad)          # [4. 6.]  (dy/dx = 2x)
```

## How correctness is checked

- **Gradient checks** (`tests/test_ops.py`): every tested op's hand-written gradient is compared with a finite-difference estimate.
- **PyTorch parity** (`tests/test_parity.py`, `tests/test_nn.py`): outputs and gradients of linear, convolution, pooling, BatchNorm, LayerNorm and attention layers, cross-entropy, softmax and GELU match PyTorch. ReLU and sigmoid are compared on outputs.
- **Optimizers** (`tests/test_optim.py`): SGD, Adam and AdamW match PyTorch over 10 steps. SAM and the schedulers are checked against hand-worked values.
- **Curvature** (`tests/test_hessian.py`): eigenvalues and trace are checked on linear regression, where the Hessian is known exactly.
- **Whole stack** (`tests/test_training.py`): a small network learns XOR.

## License

[MIT](LICENSE)
