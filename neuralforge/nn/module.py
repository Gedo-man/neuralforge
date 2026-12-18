"""Base Module, Parameter, and Sequential container."""

import numpy as np

from ..tensor import Tensor


class Parameter(Tensor):
    """Tensor subclass that is automatically registered as a module parameter."""

    def __init__(self, data, requires_grad=True):
        if isinstance(data, Tensor):
            super().__init__(data.data.copy(), requires_grad=requires_grad)
        elif isinstance(data, np.ndarray):
            super().__init__(data.copy(), requires_grad=requires_grad)
        else:
            super().__init__(data, requires_grad=requires_grad)


class Module:
    """Base class for all neural network modules (mirrors torch.nn.Module)."""

    def __init__(self):
        self._parameters: dict[str, Parameter] = {}
        self._modules: dict[str, "Module"] = {}
        self.training = True

    def __setattr__(self, name, value):
        if isinstance(value, Parameter):
            self.__dict__[name] = value
            if "_parameters" in self.__dict__:
                self._parameters[name] = value
        elif isinstance(value, Module):
            self.__dict__[name] = value
            if "_modules" in self.__dict__:
                self._modules[name] = value
        else:
            self.__dict__[name] = value

    # ---- parameter introspection ----

    def parameters(self):
        """Return all Parameters, recursively through child modules."""
        params = list(self._parameters.values())
        for mod in self._modules.values():
            params.extend(mod.parameters())
        return params

    def named_parameters(self, prefix=""):
        """Yield (name, Parameter) pairs recursively."""
        for name, p in self._parameters.items():
            yield f"{prefix}{name}", p
        for mod_name, mod in self._modules.items():
            yield from mod.named_parameters(prefix=f"{prefix}{mod_name}.")

    def num_parameters(self):
        return sum(p.numel() for p in self.parameters())

    # ---- forward / call ----

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError

    # ---- train / eval ----

    def train(self, mode=True):
        self.training = mode
        for mod in self._modules.values():
            mod.train(mode)
        return self

    def eval(self):
        return self.train(False)

    # ---- zero grad ----

    def zero_grad(self):
        for p in self.parameters():
            p.grad = None

    # ---- repr ----

    def __repr__(self):
        lines = [self.__class__.__name__ + "("]
        for name, mod in self._modules.items():
            mod_str = repr(mod).replace("\n", "\n  ")
            lines.append(f"  ({name}): {mod_str}")
        for name, param in self._parameters.items():
            lines.append(f"  ({name}): Parameter{param.shape}")
        lines.append(")")
        return "\n".join(lines)


class Sequential(Module):
    """A sequential container that chains modules in order."""

    def __init__(self, *modules):
        super().__init__()
        self._seq_modules = list(modules)
        for i, mod in enumerate(modules):
            setattr(self, f"_{i}", mod)

    def forward(self, x):
        for mod in self._seq_modules:
            x = mod(x)
        return x
