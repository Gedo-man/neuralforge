"""Tensor class with automatic differentiation support."""

import numpy as np


class Tensor:
    """Multi-dimensional array with reverse-mode automatic differentiation.

    Wraps a NumPy ndarray and tracks computation history for gradient computation.
    """

    def __init__(self, data, requires_grad=False, _parents=(), _op=""):
        if isinstance(data, (int, float)):
            data = np.array(data, dtype=np.float64)
        elif isinstance(data, (list, tuple)):
            data = np.array(data, dtype=np.float64)
        elif isinstance(data, np.ndarray):
            if data.dtype not in (np.float32, np.float64):
                data = data.astype(np.float64)
        else:
            raise TypeError(f"Unsupported data type: {type(data)}")

        self.data = data
        self.requires_grad = requires_grad
        self.grad = None
        self._backward_fn = None
        self._parents = _parents
        self._op = _op

    # ---- properties ----

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return self.data.ndim

    @property
    def dtype(self):
        return self.data.dtype

    @property
    def T(self):
        return self.transpose()

    def __len__(self):
        return len(self.data)

    def __repr__(self):
        grad_info = f", requires_grad={self.requires_grad}" if self.requires_grad else ""
        return f"Tensor({self.data}{grad_info})"

    def size(self, dim=None):
        if dim is not None:
            return self.data.shape[dim]
        return self.data.shape

    def numel(self):
        return self.data.size

    def item(self):
        return self.data.item()

    def numpy(self):
        return self.data.copy()

    def detach(self):
        return Tensor(self.data.copy(), requires_grad=False)

    def zero_grad(self):
        self.grad = None

    # ---- backward pass ----

    def backward(self, grad=None):
        """Reverse-mode autodiff: topological sort then chain-rule traversal."""
        if not self.requires_grad:
            raise RuntimeError("Cannot call backward on a tensor that doesn't require grad")

        if grad is None:
            if self.data.size == 1:
                grad = np.ones_like(self.data)
            else:
                raise RuntimeError("grad must be specified for non-scalar outputs")

        self.grad = grad if self.grad is None else self.grad + grad

        # Depth-first post-order walk with an explicit stack, so graph depth is
        # limited by memory rather than Python's recursion limit.
        topo = []
        visited = {id(self)}
        stack = [(self, iter(self._parents))]
        while stack:
            tensor, parents = stack[-1]
            for parent in parents:
                if id(parent) not in visited:
                    visited.add(id(parent))
                    stack.append((parent, iter(parent._parents)))
                    break
            else:
                # Every parent is already in topo, so this tensor can follow them.
                topo.append(tensor)
                stack.pop()

        for tensor in reversed(topo):
            if tensor._backward_fn is not None:
                tensor._backward_fn()

    # ---- operator overloads ----

    def __add__(self, other):
        from . import ops

        return ops.add(self, other)

    def __radd__(self, other):
        from . import ops

        return ops.add(other, self)

    def __mul__(self, other):
        from . import ops

        return ops.mul(self, other)

    def __rmul__(self, other):
        from . import ops

        return ops.mul(other, self)

    def __matmul__(self, other):
        from . import ops

        return ops.matmul(self, other)

    def __pow__(self, exponent):
        from . import ops

        return ops.power(self, exponent)

    def __neg__(self):
        from . import ops

        return ops.neg(self)

    def __sub__(self, other):
        from . import ops

        return ops.sub(self, other)

    def __rsub__(self, other):
        from . import ops

        return ops.sub(other, self)

    def __truediv__(self, other):
        from . import ops

        return ops.div(self, other)

    def __rtruediv__(self, other):
        from . import ops

        return ops.div(other, self)

    def __getitem__(self, idx):
        from . import ops

        return ops.slice_op(self, idx)

    # ---- reduction ops ----

    def sum(self, axis=None, keepdims=False):
        from . import ops

        return ops.sum_op(self, axis=axis, keepdims=keepdims)

    def mean(self, axis=None, keepdims=False):
        from . import ops

        return ops.mean_op(self, axis=axis, keepdims=keepdims)

    def max(self, axis=None, keepdims=False):
        from . import ops

        return ops.max_op(self, axis=axis, keepdims=keepdims)

    # ---- shape ops ----

    def reshape(self, *shape):
        from . import ops

        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = shape[0]
        return ops.reshape(self, shape)

    def view(self, *shape):
        return self.reshape(*shape)

    def transpose(self, *axes):
        from . import ops

        if len(axes) == 0:
            axes = None
        elif len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = axes[0]
        return ops.transpose(self, axes)

    def flatten(self, start_dim=0, end_dim=-1):
        from . import ops

        return ops.flatten(self, start_dim, end_dim)

    def unsqueeze(self, dim):
        shape = list(self.shape)
        shape.insert(dim, 1)
        return self.reshape(shape)

    def squeeze(self, dim=None):
        if dim is not None:
            if self.shape[dim] == 1:
                shape = list(self.shape)
                shape.pop(dim)
                return self.reshape(shape)
            return self
        shape = [s for s in self.shape if s != 1]
        if not shape:
            shape = [1]
        return self.reshape(shape)

    # ---- activation / elementwise ops ----

    def exp(self):
        from . import ops

        return ops.exp(self)

    def log(self):
        from . import ops

        return ops.log(self)

    def tanh(self):
        from . import ops

        return ops.tanh(self)

    def relu(self):
        from . import ops

        return ops.relu(self)

    def gelu(self):
        from . import ops

        return ops.gelu(self)

    def sigmoid(self):
        from . import ops

        return ops.sigmoid(self)

    def softmax(self, axis=-1):
        from . import ops

        return ops.softmax(self, axis=axis)

    def log_softmax(self, axis=-1):
        from . import ops

        return ops.log_softmax(self, axis=axis)

    # ---- static constructors ----

    @staticmethod
    def zeros(*shape, requires_grad=False):
        return Tensor(np.zeros(shape), requires_grad=requires_grad)

    @staticmethod
    def ones(*shape, requires_grad=False):
        return Tensor(np.ones(shape), requires_grad=requires_grad)

    @staticmethod
    def randn(*shape, requires_grad=False):
        return Tensor(np.random.randn(*shape), requires_grad=requires_grad)

    @staticmethod
    def rand(*shape, requires_grad=False):
        return Tensor(np.random.rand(*shape), requires_grad=requires_grad)

    @staticmethod
    def from_numpy(arr, requires_grad=False):
        return Tensor(arr.copy(), requires_grad=requires_grad)

    @staticmethod
    def eye(n, requires_grad=False):
        return Tensor(np.eye(n), requires_grad=requires_grad)

    @staticmethod
    def arange(start, stop=None, step=1, requires_grad=False):
        if stop is None:
            start, stop = 0, start
        return Tensor(np.arange(start, stop, step, dtype=np.float64), requires_grad=requires_grad)
