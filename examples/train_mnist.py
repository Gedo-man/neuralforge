#!/usr/bin/env python3
"""Train a 2-layer MLP on MNIST using NeuralForge.

Architecture : 784 -> 256 -> 10  (ReLU activation)
Optimizer    : SGD  lr=0.01  momentum=0.9
Target       : > 97 % test accuracy in 10 epochs
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from neuralforge.data import DataLoader, load_mnist
from neuralforge.nn import CrossEntropyLoss, Linear, Module, ReLU, Sequential
from neuralforge.optim import SGD
from neuralforge.tensor import Tensor

# ---- model ----


class MLP(Module):
    def __init__(self):
        super().__init__()
        self.net = Sequential(
            Linear(784, 256),
            ReLU(),
            Linear(256, 10),
        )

    def forward(self, x):
        return self.net(x)


# ---- helpers ----


def accuracy(model, x, y, batch_size=512):
    model.eval()
    correct = 0
    loader = DataLoader(x, y, batch_size=batch_size, shuffle=False)
    for xb, yb in loader:
        logits = model(Tensor(xb))
        preds = np.argmax(logits.data, axis=1)
        correct += (preds == yb).sum()
    model.train()
    return correct / len(y)


# ---- main ----


def main():
    np.random.seed(42)
    print("Loading MNIST ...")
    x_train, y_train, x_test, y_test = load_mnist()
    print(f"  train: {x_train.shape}  test: {x_test.shape}")

    model = MLP()
    criterion = CrossEntropyLoss()
    optimizer = SGD(model.parameters(), lr=0.1, momentum=0.9)
    loader = DataLoader(x_train, y_train, batch_size=128, shuffle=True)

    print(f"Parameters: {model.num_parameters():,}")
    print()

    epochs = 10
    for epoch in range(1, epochs + 1):
        epoch_loss = 0.0
        n_batches = 0
        t0 = time.time()

        for xb, yb in loader:
            xb = Tensor(xb, requires_grad=False)
            logits = model(xb)
            loss = criterion(logits, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n_batches += 1

        dt = time.time() - t0
        avg_loss = epoch_loss / n_batches
        test_acc = accuracy(model, x_test, y_test)
        print(
            f"Epoch {epoch:2d}/{epochs}  loss={avg_loss:.4f}  "
            f"test_acc={test_acc:.4f}  time={dt:.1f}s"
        )

    print(f"\nFinal test accuracy: {accuracy(model, x_test, y_test):.4f}")


if __name__ == "__main__":
    main()
