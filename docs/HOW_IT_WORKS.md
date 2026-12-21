# How NeuralForge works

This guide explains the library from first principles, in the order the code runs: a tensor is created, operations build a graph, `backward()` walks the graph, layers group parameters, and an optimizer updates them.

## 1. The problem autograd solves

Training a network means changing its weights to lower a loss. To know which way to change each weight you need the derivative of the loss with respect to that weight. A network has thousands to billions of weights, and the loss is a long chain of simple operations. Writing those derivatives by hand for every model is impossible, so frameworks compute them automatically.

The trick is the chain rule. If `y = f(u)` and `u = g(x)`, then `dy/dx = dy/du * du/dx`. Every operation only needs to know its own local derivative. The framework chains them together.

## 2. `Tensor`: a number that remembers where it came from

`neuralforge/tensor.py`

A `Tensor` wraps a NumPy array (`.data`) and adds four fields:

| Field | Meaning |
| --- | --- |
| `requires_grad` | whether gradients should flow to this tensor |
| `grad` | the accumulated gradient, filled in by `backward()` |
| `_parents` | the tensors this one was computed from |
| `_backward_fn` | a function that pushes this tensor's gradient to its parents |

Operator overloads (`+`, `*`, `@`, `**`, ...) call functions in `ops.py`, so ordinary arithmetic on tensors builds a graph without the user noticing.

## 3. Operations: forward value plus local gradient

`neuralforge/ops.py`

Every op follows the same pattern. Here is `mul`, simplified:

```python
def mul(a, b):
    out = Tensor(a.data * b.data, requires_grad=..., _parents=(a, b))

    def _backward():
        a.grad += out.grad * b.data   # d(a*b)/da = b
        b.grad += out.grad * a.data   # d(a*b)/db = a

    out._backward_fn = _backward
    return out
```

Three details matter:

- **Gradients accumulate (`+=`).** If a tensor is used twice, for example `x * x`, it receives gradient from both uses. Overwriting instead of adding is the most common autograd bug.
- **Broadcasting is undone.** NumPy lets a `(3,)` bias be added to a `(4, 3)` batch. In the backward pass the `(4, 3)` gradient must be summed back down to `(3,)`. `_unbroadcast` does this.
- **Convolution uses im2col.** `im2col` copies every image patch into a row of a matrix, so a convolution becomes one matrix multiply, whose gradient is already known. `col2im` scatters the gradient back to the image.

## 4. `backward()`: running the chain rule in reverse

`Tensor.backward` in `neuralforge/tensor.py`

1. Start at the loss, a single number, and set its gradient to 1.
2. **Topological sort.** Visit the graph depth-first and list every tensor after all of its inputs. This uses a loop with its own stack, so very deep graphs do not hit Python's recursion limit.
3. Walk that list **in reverse**, calling each `_backward_fn`. When a tensor's function runs, its own gradient is already complete, because everything that used it came later in the forward order and has already run.

This is reverse-mode automatic differentiation. One backward pass costs about the same as one forward pass and yields the gradient for every parameter at once.

A slow walkthrough with a worked example: [BACKWARD.md](BACKWARD.md).

## 5. Layers: `Module` and `Parameter`

`neuralforge/nn/module.py`

`Parameter` is a `Tensor` with `requires_grad=True`. `Module.__setattr__` notices when you assign a `Parameter` or a child `Module` to an attribute and records it. `parameters()` then walks the tree and returns every weight, which is what an optimizer needs. This mirrors `torch.nn.Module`.

Most layers in `nn/` are compositions of ops: `Linear` is `x @ W^T + b`, and `MultiHeadAttention` is matrix multiplies, a scaled softmax and a reshape into heads. These need no backward code of their own. `BatchNorm`, `LayerNorm` and `Dropout` do: their gradients are written by hand in the layer.

## 6. Optimizers: turning gradients into updates

`neuralforge/optim/`

- **SGD with momentum:** keep a running average of past gradients and step along it. Smooths noisy updates.
- **Adam / AdamW:** keep running averages of the gradient and of its square; divide the first by the square root of the second, so each weight gets its own step size. AdamW applies weight decay directly to the weights instead of through the gradient.
- **SAM (Sharpness-Aware Minimization):** first step a small distance *uphill* along the gradient, compute the gradient there, then return and step *downhill* using that gradient. The aim is to end in a flatter region of the loss. Its authors report better generalization; that has not been measured here. Each step costs two forward-backward passes.

## 7. Analysis: measuring the shape of the loss

`neuralforge/analysis/`

The Hessian is the matrix of second derivatives: it describes the curvature of the loss around the current weights. A large top eigenvalue means a sharp minimum. The full Hessian is too large to store, so the code only ever multiplies it by a vector:

- **Hessian-vector product** (`hvp_finite_diff`): `Hv ≈ (∇L(θ + εv) − ∇L(θ − εv)) / 2ε`, two gradient computations.
- **Power iteration** (`top_hessian_eigenvalue`): repeat `v ← Hv / |Hv|`; it converges to the direction of largest curvature.
- **Lanczos** (`hessian_spectrum`): builds a small tridiagonal matrix whose eigenvalues approximate the Hessian's extreme eigenvalues.
- **Hutchinson trace** (`hutchinson_trace`): the average of `zᵀHz` over random ±1 vectors `z` equals the trace, the total curvature.

Other modules measure gradient flow per layer, neural collapse (whether last-layer features cluster tightly by class), gradient noise scale and attention-head statistics. They are tools: none has a logged experiment behind it yet.

## 8. How the pieces connect in one training step

```text
batch ──► model(x)          builds the graph: Linear → ReLU → Linear → logits
       ──► loss_fn(logits)  one scalar Tensor
       ──► loss.backward()  topological sort, then every _backward_fn in reverse
       ──► optimizer.step() reads p.grad for each Parameter and updates p.data
       ──► zero the grads   so the next batch starts from zero
```

## 9. Known limits

- CPU only and float64 by default, so it is far slower than PyTorch. It is meant for understanding, not speed.
- No double-backward, so Hessian products use finite differences rather than exact second derivatives.
- PyTorch parity tests cover linear layers, cross-entropy, softmax, ReLU, sigmoid and GELU only.
- Optimizers, normalization, pooling, dropout, attention layers and most analysis tools have no tests of their numbers yet.
