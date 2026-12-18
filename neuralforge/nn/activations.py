"""Activation function modules (thin wrappers around ops)."""

from .module import Module


class ReLU(Module):
    def forward(self, x):
        return x.relu()

    def __repr__(self):
        return "ReLU()"


class GELU(Module):
    def forward(self, x):
        return x.gelu()

    def __repr__(self):
        return "GELU()"


class Sigmoid(Module):
    def forward(self, x):
        return x.sigmoid()

    def __repr__(self):
        return "Sigmoid()"


class Softmax(Module):
    def __init__(self, axis=-1):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        return x.softmax(axis=self.axis)

    def __repr__(self):
        return f"Softmax(axis={self.axis})"


class LogSoftmax(Module):
    def __init__(self, axis=-1):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        return x.log_softmax(axis=self.axis)

    def __repr__(self):
        return f"LogSoftmax(axis={self.axis})"
