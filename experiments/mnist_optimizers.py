"""Compare SGD, momentum, Adam, AdamW and SAM on MNIST with one small network.

Protocol
  - The 60,000 training images are split once into 55,000 train and 5,000 validation.
  - Each optimizer gets four learning rates, tried on a separate seed. The one with the
    best final validation accuracy is kept.
  - That setting is then trained with five new seeds. The test set is used once per run,
    after the last epoch.
  - The top Hessian eigenvalue is measured at the end on 2,000 training images.

Writes results/mnist_tuning.csv, results/mnist_epochs.csv and results/mnist_runs.csv,
and the weights of one run to results/mnist_weights.bin (used by the website's demo).

Usage: python experiments/mnist_optimizers.py [--workers 10]
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from neuralforge.analysis import top_hessian_eigenvalue
from neuralforge.data import DataLoader, load_mnist
from neuralforge.nn import CrossEntropyLoss, Linear, ReLU, Sequential
from neuralforge.optim import SAM, SGD, Adam, AdamW
from neuralforge.tensor import Tensor

RESULTS = Path(__file__).resolve().parent.parent / "results"
EPOCHS, BATCH = 10, 128
SPLIT_SEED, TUNING_SEED, SEEDS = 2026, 100, range(5)
OPTIMIZERS = {
    "sgd": (SGD, {}, [0.1, 0.3, 1.0, 3.0]),
    "momentum": (SGD, {"momentum": 0.9}, [0.01, 0.03, 0.1, 0.3]),
    "adam": (Adam, {}, [0.0003, 0.001, 0.003, 0.01]),
    "adamw": (AdamW, {"weight_decay": 0.01}, [0.0003, 0.001, 0.003, 0.01]),
    "sam": (SAM, {"momentum": 0.9, "rho": 0.05}, [0.01, 0.03, 0.1, 0.3]),
}


def load_split():
    x, y, x_test, y_test = load_mnist()
    order = np.random.default_rng(SPLIT_SEED).permutation(len(x))
    val, train = order[:5000], order[5000:]
    return (x[train], y[train]), (x[val], y[val]), (x_test, y_test)


def evaluate(model, x, y):
    """Mean loss and accuracy."""
    loss, correct = 0.0, 0
    for xb, yb in DataLoader(x, y, batch_size=1000, shuffle=False):
        logits = model(Tensor(xb))
        loss += CrossEntropyLoss()(logits, yb).item() * len(yb)
        correct += int((logits.data.argmax(axis=1) == yb).sum())
    return loss / len(y), correct / len(y)


def run(job):
    name, lr, seed, final = job
    (x, y), val, test = load_split()
    np.random.seed(seed)
    model = Sequential(Linear(784, 256), ReLU(), Linear(256, 10))
    make, options, _ = OPTIMIZERS[name]
    optimizer, criterion = make(model.parameters(), lr=lr, **options), CrossEntropyLoss()

    epochs, seconds = [], 0.0
    for epoch in range(1, EPOCHS + 1):
        started, total = time.perf_counter(), 0.0
        for xb, yb in DataLoader(x, y, batch_size=BATCH):

            def closure(xb=xb, yb=yb):
                optimizer.zero_grad()
                loss = criterion(model(Tensor(xb)), yb)
                loss.backward()
                return loss.item()

            if name == "sam":
                loss = optimizer.step_full(closure)
            else:
                loss = closure()
                optimizer.step()
            total += loss * len(yb)
        seconds += time.perf_counter() - started
        val_loss, val_accuracy = evaluate(model, *val)
        epochs.append(
            {
                "optimizer": name,
                "lr": lr,
                "seed": seed,
                "epoch": epoch,
                "train_loss": total / len(y),
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }
        )
    result = {"optimizer": name, "lr": lr, "seed": seed, "val_accuracy": val_accuracy}
    if final:
        result["test_loss"], result["test_accuracy"] = evaluate(model, *test)
        result["train_loss"], result["train_accuracy"] = evaluate(model, x, y)
        result["train_seconds"] = seconds
        top, _, history = top_hessian_eigenvalue(
            model, criterion, x[:2000], y[:2000], n_iter=200, tol=1e-4
        )
        result["top_eigenvalue"], result["power_iterations"] = top, len(history)
    weights = [p.data for p in model.parameters()] if (final and seed == 0) else None
    return result, epochs, weights


def save_weights(weights, name, result):
    """Store each array as int8 with one scale, and check what rounding costs."""
    scales = [float(np.abs(w).max() / 127) for w in weights]
    rounded = [np.round(w / s).astype(np.int8) for w, s in zip(weights, scales)]
    (RESULTS / "mnist_weights.bin").write_bytes(b"".join(r.tobytes() for r in rounded))
    model = Sequential(Linear(784, 256), ReLU(), Linear(256, 10))
    for p, r, s in zip(model.parameters(), rounded, scales):
        p.data = r.astype(np.float64) * s
    (x_test, y_test) = load_split()[2]
    info = {
        "optimizer": name,
        "seed": 0,
        "shapes": [list(w.shape) for w in weights],
        "scales": scales,
        "test_accuracy": result["test_accuracy"],
        "test_accuracy_int8": evaluate(model, x_test, y_test)[1],
    }
    (RESULTS / "mnist_weights.json").write_text(json.dumps(info, indent=2) + "\n")


def write_csv(name, rows):
    with open(RESULTS / name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=10)
    workers = parser.parse_args().workers
    RESULTS.mkdir(exist_ok=True)
    load_mnist()  # download once, before the workers start

    with ProcessPoolExecutor(workers) as pool:
        jobs = [(n, lr, TUNING_SEED, False) for n, (_, _, lrs) in OPTIMIZERS.items() for lr in lrs]
        tuning = [result for result, _, _ in pool.map(run, jobs)]
        write_csv("mnist_tuning.csv", tuning)
        best = {
            n: max((r for r in tuning if r["optimizer"] == n), key=lambda r: r["val_accuracy"])[
                "lr"
            ]
            for n in OPTIMIZERS
        }
        print("learning rates chosen on validation:", best, flush=True)
        finals = list(pool.map(run, [(n, best[n], s, True) for n in OPTIMIZERS for s in SEEDS]))

    write_csv("mnist_runs.csv", [result for result, _, _ in finals])
    write_csv("mnist_epochs.csv", [row for _, epochs, _ in finals for row in epochs])
    for result, _, weights in finals:
        if weights and result["optimizer"] == "momentum":
            save_weights(weights, "momentum", result)
    for name in OPTIMIZERS:
        runs = [r for r, _, _ in finals if r["optimizer"] == name]
        accuracy = [r["test_accuracy"] for r in runs]
        top = [r["top_eigenvalue"] for r in runs]
        print(
            f"{name:9s} test {np.mean(accuracy):.4f} ± {np.std(accuracy, ddof=1):.4f}"
            f"  top eigenvalue {np.mean(top):.2f} ± {np.std(top, ddof=1):.2f}"
        )


if __name__ == "__main__":
    main()
