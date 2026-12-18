"""Differentiable operations with forward and backward implementations."""

import numpy as np
from .tensor import Tensor


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _ensure_tensor(x):
    """Convert scalars / lists / ndarrays to Tensor."""
    if isinstance(x, Tensor):
        return x
    return Tensor(np.array(x, dtype=np.float64))


def _unbroadcast(grad, shape):
    """Sum gradient over broadcast dimensions to match *shape*."""
    if shape == ():
        return np.sum(grad)
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for i in range(len(shape)):
        if shape[i] == 1 and grad.shape[i] != 1:
            grad = grad.sum(axis=i, keepdims=True)
    return grad


# ---------------------------------------------------------------------------
# Arithmetic
# ---------------------------------------------------------------------------

def add(a, b):
    a, b = _ensure_tensor(a), _ensure_tensor(b)
    out = Tensor(a.data + b.data,
                 requires_grad=a.requires_grad or b.requires_grad,
                 _parents=(a, b), _op="add")

    def _backward():
        if a.requires_grad:
            g = _unbroadcast(out.grad, a.shape)
            a.grad = g if a.grad is None else a.grad + g
        if b.requires_grad:
            g = _unbroadcast(out.grad, b.shape)
            b.grad = g if b.grad is None else b.grad + g

    if out.requires_grad:
        out._backward_fn = _backward
    return out


def mul(a, b):
    a, b = _ensure_tensor(a), _ensure_tensor(b)
    out = Tensor(a.data * b.data,
                 requires_grad=a.requires_grad or b.requires_grad,
                 _parents=(a, b), _op="mul")

    def _backward():
        if a.requires_grad:
            g = _unbroadcast(out.grad * b.data, a.shape)
            a.grad = g if a.grad is None else a.grad + g
        if b.requires_grad:
            g = _unbroadcast(out.grad * a.data, b.shape)
            b.grad = g if b.grad is None else b.grad + g

    if out.requires_grad:
        out._backward_fn = _backward
    return out


def matmul(a, b):
    a, b = _ensure_tensor(a), _ensure_tensor(b)
    out = Tensor(a.data @ b.data,
                 requires_grad=a.requires_grad or b.requires_grad,
                 _parents=(a, b), _op="matmul")

    def _backward():
        ad, bd, g = a.data, b.data, out.grad
        a_1d, b_1d = (ad.ndim == 1), (bd.ndim == 1)

        if a_1d and b_1d:
            if a.requires_grad:
                ga = g * bd
                a.grad = ga if a.grad is None else a.grad + ga
            if b.requires_grad:
                gb = g * ad
                b.grad = gb if b.grad is None else b.grad + gb
            return

        # promote 1-D operands so the 2-D formula works uniformly
        if a_1d:
            ad = ad[np.newaxis, :]
            g = np.expand_dims(g, axis=-2)
        if b_1d:
            bd = bd[:, np.newaxis]
            g = np.expand_dims(g, axis=-1)

        if a.requires_grad:
            ga = g @ np.swapaxes(bd, -2, -1)
            if a_1d:
                ga = ga.squeeze(-2)
            ga = _unbroadcast(ga, a.shape)
            a.grad = ga if a.grad is None else a.grad + ga

        if b.requires_grad:
            gb = np.swapaxes(ad, -2, -1) @ g
            if b_1d:
                gb = gb.squeeze(-1)
            gb = _unbroadcast(gb, b.shape)
            b.grad = gb if b.grad is None else b.grad + gb

    if out.requires_grad:
        out._backward_fn = _backward
    return out


def power(a, n):
    a = _ensure_tensor(a)
    n_val = n.data if isinstance(n, Tensor) else n
    out = Tensor(a.data ** n_val,
                 requires_grad=a.requires_grad,
                 _parents=(a,), _op="pow")

    def _backward():
        if a.requires_grad:
            g = out.grad * n_val * (a.data ** (n_val - 1))
            g = _unbroadcast(g, a.shape)
            a.grad = g if a.grad is None else a.grad + g

    if out.requires_grad:
        out._backward_fn = _backward
    return out


def neg(a):
    a = _ensure_tensor(a)
    out = Tensor(-a.data, requires_grad=a.requires_grad,
                 _parents=(a,), _op="neg")

    def _backward():
        if a.requires_grad:
            g = -out.grad
            a.grad = g if a.grad is None else a.grad + g

    if out.requires_grad:
        out._backward_fn = _backward
    return out


def sub(a, b):
    a, b = _ensure_tensor(a), _ensure_tensor(b)
    out = Tensor(a.data - b.data,
                 requires_grad=a.requires_grad or b.requires_grad,
                 _parents=(a, b), _op="sub")

    def _backward():
        if a.requires_grad:
            g = _unbroadcast(out.grad, a.shape)
            a.grad = g if a.grad is None else a.grad + g
        if b.requires_grad:
            g = _unbroadcast(-out.grad, b.shape)
            b.grad = g if b.grad is None else b.grad + g

    if out.requires_grad:
        out._backward_fn = _backward
    return out


def div(a, b):
    a, b = _ensure_tensor(a), _ensure_tensor(b)
    out = Tensor(a.data / b.data,
                 requires_grad=a.requires_grad or b.requires_grad,
                 _parents=(a, b), _op="div")

    def _backward():
        if a.requires_grad:
            g = _unbroadcast(out.grad / b.data, a.shape)
            a.grad = g if a.grad is None else a.grad + g
        if b.requires_grad:
            g = _unbroadcast(out.grad * (-a.data / (b.data ** 2)), b.shape)
            b.grad = g if b.grad is None else b.grad + g

    if out.requires_grad:
        out._backward_fn = _backward
    return out


# ---------------------------------------------------------------------------
# Reductions
# ---------------------------------------------------------------------------

def sum_op(a, axis=None, keepdims=False):
    out_data = np.sum(a.data, axis=axis, keepdims=keepdims)
    out = Tensor(out_data, requires_grad=a.requires_grad,
                 _parents=(a,), _op="sum")

    def _backward():
        if a.requires_grad:
            g = out.grad
            if axis is not None and not keepdims:
                if isinstance(axis, int):
                    g = np.expand_dims(g, axis=axis)
                else:
                    for ax in sorted(axis):
                        g = np.expand_dims(g, axis=ax)
            ga = np.ones_like(a.data) * g
            a.grad = ga if a.grad is None else a.grad + ga

    if out.requires_grad:
        out._backward_fn = _backward
    return out


def mean_op(a, axis=None, keepdims=False):
    out_data = np.mean(a.data, axis=axis, keepdims=keepdims)
    out = Tensor(out_data, requires_grad=a.requires_grad,
                 _parents=(a,), _op="mean")

    def _backward():
        if a.requires_grad:
            g = out.grad
            if axis is not None and not keepdims:
                if isinstance(axis, int):
                    g = np.expand_dims(g, axis=axis)
                else:
                    for ax in sorted(axis):
                        g = np.expand_dims(g, axis=ax)
            if axis is None:
                count = a.data.size
            elif isinstance(axis, int):
                count = a.data.shape[axis]
            else:
                count = 1
                for ax in axis:
                    count *= a.data.shape[ax]
            ga = np.ones_like(a.data) * g / count
            a.grad = ga if a.grad is None else a.grad + ga

    if out.requires_grad:
        out._backward_fn = _backward
    return out


def max_op(a, axis=None, keepdims=False):
    out_data = np.max(a.data, axis=axis, keepdims=keepdims)
    out = Tensor(out_data, requires_grad=a.requires_grad,
                 _parents=(a,), _op="max")

    def _backward():
        if a.requires_grad:
            if axis is None:
                mask = (a.data == out_data).astype(np.float64)
                mask /= mask.sum()
                ga = out.grad * mask
            else:
                max_exp = np.expand_dims(out_data, axis=axis) if not keepdims else out_data
                mask = (a.data == max_exp).astype(np.float64)
                mask /= mask.sum(axis=axis, keepdims=True)
                g = np.expand_dims(out.grad, axis=axis) if not keepdims else out.grad
                ga = g * mask
            a.grad = ga if a.grad is None else a.grad + ga

    if out.requires_grad:
        out._backward_fn = _backward
    return out


# ---------------------------------------------------------------------------
# Shape ops
# ---------------------------------------------------------------------------

def reshape(a, shape):
    out = Tensor(a.data.reshape(shape), requires_grad=a.requires_grad,
                 _parents=(a,), _op="reshape")

    def _backward():
        if a.requires_grad:
            ga = out.grad.reshape(a.shape)
            a.grad = ga if a.grad is None else a.grad + ga

    if out.requires_grad:
        out._backward_fn = _backward
    return out


def transpose(a, axes=None):
    out = Tensor(np.transpose(a.data, axes=axes), requires_grad=a.requires_grad,
                 _parents=(a,), _op="transpose")

    def _backward():
        if a.requires_grad:
            if axes is None:
                ga = np.transpose(out.grad)
            else:
                inv = [0] * len(axes)
                for i, ax in enumerate(axes):
                    inv[ax] = i
                ga = np.transpose(out.grad, inv)
            a.grad = ga if a.grad is None else a.grad + ga

    if out.requires_grad:
        out._backward_fn = _backward
    return out


def flatten(a, start_dim=0, end_dim=-1):
    shape = a.shape
    if end_dim < 0:
        end_dim = len(shape) + end_dim
    new_shape = list(shape[:start_dim])
    flat = 1
    for i in range(start_dim, end_dim + 1):
        flat *= shape[i]
    new_shape.append(flat)
    new_shape.extend(shape[end_dim + 1:])
    return reshape(a, tuple(new_shape))


def slice_op(a, idx):
    out_data = a.data[idx]
    out = Tensor(out_data, requires_grad=a.requires_grad,
                 _parents=(a,), _op="slice")

    def _backward():
        if a.requires_grad:
            ga = np.zeros_like(a.data)
            np.add.at(ga, idx, out.grad)
            a.grad = ga if a.grad is None else a.grad + ga

    if out.requires_grad:
        out._backward_fn = _backward
    return out


def concatenate(tensors, axis=0):
    data_list = [t.data for t in tensors]
    out_data = np.concatenate(data_list, axis=axis)
    rg = any(t.requires_grad for t in tensors)
    out = Tensor(out_data, requires_grad=rg,
                 _parents=tuple(tensors), _op="concat")

    def _backward():
        splits = np.cumsum([t.shape[axis] for t in tensors[:-1]])
        grads = np.split(out.grad, splits, axis=axis)
        for t, g in zip(tensors, grads):
            if t.requires_grad:
                t.grad = g if t.grad is None else t.grad + g

    if out.requires_grad:
        out._backward_fn = _backward
    return out


# ---------------------------------------------------------------------------
# Elementwise / activation ops
# ---------------------------------------------------------------------------

def exp(a):
    out_data = np.exp(a.data)
    out = Tensor(out_data, requires_grad=a.requires_grad,
                 _parents=(a,), _op="exp")

    def _backward():
        if a.requires_grad:
            ga = out.grad * out_data
            a.grad = ga if a.grad is None else a.grad + ga

    if out.requires_grad:
        out._backward_fn = _backward
    return out


def log(a):
    out_data = np.log(a.data)
    out = Tensor(out_data, requires_grad=a.requires_grad,
                 _parents=(a,), _op="log")

    def _backward():
        if a.requires_grad:
            ga = out.grad / a.data
            a.grad = ga if a.grad is None else a.grad + ga

    if out.requires_grad:
        out._backward_fn = _backward
    return out


def tanh(a):
    out_data = np.tanh(a.data)
    out = Tensor(out_data, requires_grad=a.requires_grad,
                 _parents=(a,), _op="tanh")

    def _backward():
        if a.requires_grad:
            ga = out.grad * (1.0 - out_data ** 2)
            a.grad = ga if a.grad is None else a.grad + ga

    if out.requires_grad:
        out._backward_fn = _backward
    return out


def relu(a):
    out_data = np.maximum(0, a.data)
    out = Tensor(out_data, requires_grad=a.requires_grad,
                 _parents=(a,), _op="relu")

    def _backward():
        if a.requires_grad:
            ga = out.grad * (a.data > 0).astype(a.data.dtype)
            a.grad = ga if a.grad is None else a.grad + ga

    if out.requires_grad:
        out._backward_fn = _backward
    return out


def gelu(a):
    """GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715*x^3)))."""
    sqrt_2_pi = np.sqrt(2.0 / np.pi)
    x = a.data
    cubic = x + 0.044715 * x ** 3
    inner = sqrt_2_pi * cubic
    tanh_inner = np.tanh(inner)
    out_data = 0.5 * x * (1.0 + tanh_inner)
    out = Tensor(out_data, requires_grad=a.requires_grad,
                 _parents=(a,), _op="gelu")

    def _backward():
        if a.requires_grad:
            sech2 = 1.0 - tanh_inner ** 2
            d_inner = sqrt_2_pi * (1.0 + 3.0 * 0.044715 * x ** 2)
            ga = out.grad * (0.5 * (1.0 + tanh_inner) + 0.5 * x * sech2 * d_inner)
            a.grad = ga if a.grad is None else a.grad + ga

    if out.requires_grad:
        out._backward_fn = _backward
    return out


def sigmoid(a):
    out_data = 1.0 / (1.0 + np.exp(-a.data))
    out = Tensor(out_data, requires_grad=a.requires_grad,
                 _parents=(a,), _op="sigmoid")

    def _backward():
        if a.requires_grad:
            ga = out.grad * out_data * (1.0 - out_data)
            a.grad = ga if a.grad is None else a.grad + ga

    if out.requires_grad:
        out._backward_fn = _backward
    return out


def softmax(a, axis=-1):
    x = a.data
    shifted = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(shifted)
    out_data = e / np.sum(e, axis=axis, keepdims=True)
    out = Tensor(out_data, requires_grad=a.requires_grad,
                 _parents=(a,), _op="softmax")

    def _backward():
        if a.requires_grad:
            s = out_data
            ds = out.grad
            ga = s * (ds - np.sum(ds * s, axis=axis, keepdims=True))
            a.grad = ga if a.grad is None else a.grad + ga

    if out.requires_grad:
        out._backward_fn = _backward
    return out


def log_softmax(a, axis=-1):
    x = a.data
    x_max = np.max(x, axis=axis, keepdims=True)
    shifted = x - x_max
    lse = np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    out_data = shifted - lse
    out = Tensor(out_data, requires_grad=a.requires_grad,
                 _parents=(a,), _op="log_softmax")

    def _backward():
        if a.requires_grad:
            sm = np.exp(out_data)
            ga = out.grad - sm * np.sum(out.grad, axis=axis, keepdims=True)
            a.grad = ga if a.grad is None else a.grad + ga

    if out.requires_grad:
        out._backward_fn = _backward
    return out


# ---------------------------------------------------------------------------
# Convolution helpers
# ---------------------------------------------------------------------------

def im2col(input_data, kernel_h, kernel_w, stride=1, padding=0):
    """Unfold image patches into a column matrix."""
    N, C, H, W = input_data.shape
    if padding > 0:
        input_data = np.pad(input_data,
                            ((0, 0), (0, 0), (padding, padding), (padding, padding)),
                            mode="constant")
    _, _, Hp, Wp = input_data.shape
    H_out = (Hp - kernel_h) // stride + 1
    W_out = (Wp - kernel_w) // stride + 1

    cols = np.zeros((N, C, kernel_h, kernel_w, H_out, W_out), dtype=input_data.dtype)
    for y in range(kernel_h):
        y_end = y + stride * H_out
        for x in range(kernel_w):
            x_end = x + stride * W_out
            cols[:, :, y, x, :, :] = input_data[:, :, y:y_end:stride, x:x_end:stride]

    cols = cols.reshape(N, C * kernel_h * kernel_w, H_out * W_out)
    return cols, H_out, W_out


def col2im(cols, input_shape, kernel_h, kernel_w, stride=1, padding=0):
    """Scatter columns back to spatial input (inverse of im2col)."""
    N, C, H, W = input_shape
    Hp, Wp = H + 2 * padding, W + 2 * padding
    H_out = (Hp - kernel_h) // stride + 1
    W_out = (Wp - kernel_w) // stride + 1

    output = np.zeros((N, C, Hp, Wp), dtype=cols.dtype)
    cols_r = cols.reshape(N, C, kernel_h, kernel_w, H_out, W_out)

    for y in range(kernel_h):
        y_end = y + stride * H_out
        for x in range(kernel_w):
            x_end = x + stride * W_out
            output[:, :, y:y_end:stride, x:x_end:stride] += cols_r[:, :, y, x, :, :]

    if padding > 0:
        output = output[:, :, padding:-padding, padding:-padding]
    return output


def conv2d_forward(x, weight, bias, stride=1, padding=0):
    """Conv2d forward via im2col + matmul."""
    N, C_in, H, W = x.data.shape
    F, _, KH, KW = weight.data.shape

    cols, H_out, W_out = im2col(x.data, KH, KW, stride, padding)
    w_flat = weight.data.reshape(F, -1)                         # (F, C*KH*KW)
    out_data = np.einsum("ij,njk->nik", w_flat, cols)           # (N, F, H_out*W_out)
    if bias is not None:
        out_data += bias.data.reshape(1, F, 1)
    out_data = out_data.reshape(N, F, H_out, W_out)

    parents = (x, weight) + ((bias,) if bias is not None else ())
    rg = x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
    out = Tensor(out_data, requires_grad=rg, _parents=parents, _op="conv2d")

    def _backward():
        g = out.grad.reshape(N, F, -1)                          # (N, F, P)
        if weight.requires_grad:
            gw = np.einsum("nfp,ncp->fc", g, cols).reshape(weight.shape)
            weight.grad = gw if weight.grad is None else weight.grad + gw
        if bias is not None and bias.requires_grad:
            gb = out.grad.sum(axis=(0, 2, 3))
            bias.grad = gb if bias.grad is None else bias.grad + gb
        if x.requires_grad:
            gc = np.einsum("fc,nfp->ncp", w_flat, g)
            gx = col2im(gc, x.data.shape, KH, KW, stride, padding)
            x.grad = gx if x.grad is None else x.grad + gx

    if out.requires_grad:
        out._backward_fn = _backward
    return out


def max_pool2d(x_tensor, kernel_size, stride=None, padding=0):
    """2-D max pooling."""
    if stride is None:
        stride = kernel_size
    KH = KW = kernel_size if isinstance(kernel_size, int) else kernel_size[0]
    SH = SW = stride if isinstance(stride, int) else stride[0]

    x_data = x_tensor.data
    if padding > 0:
        x_data = np.pad(x_data,
                        ((0, 0), (0, 0), (padding, padding), (padding, padding)),
                        mode="constant", constant_values=-np.inf)
    N, C, H, W = x_data.shape
    H_out = (H - KH) // SH + 1
    W_out = (W - KW) // SW + 1

    out_data = np.zeros((N, C, H_out, W_out), dtype=x_data.dtype)
    max_idx = np.zeros((N, C, H_out, W_out, 2), dtype=np.intp)

    for i in range(H_out):
        for j in range(W_out):
            patch = x_data[:, :, i * SH:i * SH + KH, j * SW:j * SW + KW]
            flat = patch.reshape(N, C, -1)
            idx = np.argmax(flat, axis=2)
            out_data[:, :, i, j] = np.take_along_axis(flat, idx[:, :, np.newaxis], axis=2).squeeze(2)
            max_idx[:, :, i, j, 0] = idx // KW
            max_idx[:, :, i, j, 1] = idx % KW

    out = Tensor(out_data, requires_grad=x_tensor.requires_grad,
                 _parents=(x_tensor,), _op="maxpool2d")

    def _backward():
        if x_tensor.requires_grad:
            gx = np.zeros_like(x_data)
            for i in range(H_out):
                for j in range(W_out):
                    for n in range(N):
                        for c in range(C):
                            mi, mj = max_idx[n, c, i, j]
                            gx[n, c, i * SH + mi, j * SW + mj] += out.grad[n, c, i, j]
            if padding > 0:
                gx = gx[:, :, padding:-padding, padding:-padding]
            x_tensor.grad = gx if x_tensor.grad is None else x_tensor.grad + gx

    if out.requires_grad:
        out._backward_fn = _backward
    return out


# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------

def embedding_lookup(weight, indices):
    """Look up rows from an embedding table; backward scatters gradients."""
    out_data = weight.data[indices]
    out = Tensor(out_data, requires_grad=weight.requires_grad,
                 _parents=(weight,), _op="embedding")

    def _backward():
        if weight.requires_grad:
            gw = np.zeros_like(weight.data)
            np.add.at(gw, indices, out.grad)
            weight.grad = gw if weight.grad is None else weight.grad + gw

    if out.requires_grad:
        out._backward_fn = _backward
    return out
