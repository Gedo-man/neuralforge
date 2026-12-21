#!/usr/bin/env python3
"""Train the same MLP on MNIST with SGD, SGD with momentum, Adam and AdamW.

One seed (42), five epochs and one fixed learning rate per optimizer, so it shows
these settings only and does not rank the optimizers. Plots go to
benchmarks/figures/, which is not tracked by Git.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from neuralforge.analysis import TrainingMonitor
from neuralforge.data import DataLoader, load_mnist
from neuralforge.nn import CrossEntropyLoss, Linear, Module, ReLU, Sequential
from neuralforge.optim import SGD, Adam, AdamW
from neuralforge.tensor import Tensor
from neuralforge.viz import plot_gradient_flow, plot_optimizer_comparison


class MLP(Module):
    def __init__(self, seed=42):
        super().__init__()
        np.random.seed(seed)
        self.net = Sequential(Linear(784, 256), ReLU(), Linear(256, 10))

    def forward(self, x):
        return self.net(x)


def train_with_optimizer(
    opt_class, opt_kwargs, x_train, y_train, x_test, y_test, epochs=5, batch_size=128, seed=42
):
    """Train and return the recorded metrics, test accuracy per epoch and the model."""
    np.random.seed(seed)
    model = MLP(seed=seed)
    criterion = CrossEntropyLoss()
    optimizer = opt_class(model.parameters(), **opt_kwargs)
    monitor = TrainingMonitor(model)
    loader = DataLoader(x_train, y_train, batch_size=batch_size, shuffle=True)

    test_accs = []

    for epoch in range(1, epochs + 1):
        for xb, yb in loader:
            logits = model(Tensor(xb))
            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            monitor.step(loss=loss.item(), lr=optimizer.lr)
            optimizer.step()

        # test accuracy
        model.eval()
        correct = 0
        for txb, tyb in DataLoader(x_test, y_test, batch_size=512, shuffle=False):
            preds = np.argmax(model(Tensor(txb)).data, axis=1)
            correct += (preds == tyb).sum()
        acc = correct / len(y_test)
        test_accs.append(acc)
        model.train()
        print(f"  Epoch {epoch}: loss={monitor.records['loss'][-1]:.4f}  acc={acc:.4f}")

    return monitor.export(), test_accs, model


def main():
    os.makedirs("benchmarks/figures", exist_ok=True)

    print("Loading MNIST ...")
    x_train, y_train, x_test, y_test = load_mnist()

    configs = {
        "SGD (lr=0.01)": (SGD, {"lr": 0.01, "momentum": 0.0}),
        "SGD+Momentum (lr=0.1)": (SGD, {"lr": 0.1, "momentum": 0.9}),
        "Adam (lr=0.001)": (Adam, {"lr": 0.001}),
        "AdamW (lr=0.001)": (AdamW, {"lr": 0.001, "weight_decay": 0.01}),
    }

    all_results = {}
    all_models = {}

    for name, (opt_cls, opt_kw) in configs.items():
        print(f"\n{'=' * 50}")
        print(f"Training with {name}")
        print(f"{'=' * 50}")
        data, accs, model = train_with_optimizer(
            opt_cls, opt_kw, x_train, y_train, x_test, y_test, epochs=5, seed=42
        )
        all_results[name] = {"loss": data["loss"], "acc": accs}
        all_models[name] = model

    # ---- Generate figures ----
    print("\n\nGenerating figures ...")

    # 1. Optimizer comparison
    plot_optimizer_comparison(
        all_results,
        title="Optimizer Comparison on MNIST (MLP 784→256→10)",
        save_path="benchmarks/figures/optimizer_comparison.png",
    )

    # 2. Gradient flow for each optimizer
    for name, model in all_models.items():
        safe = name.replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
        # Run one forward+backward to get fresh gradients
        xb, yb = x_train[:128], y_train[:128]
        model.train()
        logits = model(Tensor(xb))
        loss = CrossEntropyLoss()(logits, yb)
        model.zero_grad()
        loss.backward()
        plot_gradient_flow(
            model,
            title=f"Gradient Flow — {name}",
            save_path=f"benchmarks/figures/grad_flow_{safe}.png",
        )

    # 3. Summary table
    print("\n" + "=" * 70)
    print(f"{'Optimizer':<30s} {'Final Loss':>12s} {'Final Acc':>12s}")
    print("-" * 70)
    for name, data in all_results.items():
        fl = data["loss"][-1] if data["loss"] else 0
        fa = data["acc"][-1] if data["acc"] else 0
        print(f"{name:<30s} {fl:12.4f} {fa:12.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
