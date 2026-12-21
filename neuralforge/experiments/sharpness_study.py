"""Compare SGD, Adam, AdamW and SAM on test accuracy and sharpness.

Each optimizer trains the same architecture from the same initial weights
(seed 42) for a fixed number of epochs. Afterwards it measures test accuracy,
epsilon-sharpness, the top Hessian eigenvalue and the Hessian trace.

Limits: one seed, untuned learning rates, no convergence check, and sharpness is
measured on a batch of test images, not on the training loss. No results are saved.
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


def run_sharpness_study(
    x_train,
    y_train,
    x_test,
    y_test,
    model_fn,
    n_epochs=5,
    batch_size=128,
    hessian_batch_size=200,
    verbose=True,
):
    """Run the full sharpness study.

    Parameters
    ----------
    x_train, y_train, x_test, y_test : numpy arrays
    model_fn : callable() -> nn.Module (creates a fresh model)
    n_epochs : int
    batch_size : int
    hessian_batch_size : int — batch size for Hessian computation
    verbose : bool

    Returns
    -------
    results : dict of {optimizer_name: {accuracy, sharpness, top_eigenvalue, trace,
                                         loss_history, ...}}
    """
    from ..analysis.hessian import epsilon_sharpness, hutchinson_trace, top_hessian_eigenvalue
    from ..data import DataLoader
    from ..nn import CrossEntropyLoss
    from ..optim import SGD, Adam, AdamW
    from ..optim.sam import SAM
    from ..tensor import Tensor

    criterion = CrossEntropyLoss()

    configs = {
        "SGD (lr=0.1, mom=0.9)": ("sgd", {"lr": 0.1, "momentum": 0.9}),
        "Adam (lr=0.001)": ("adam", {"lr": 0.001}),
        "AdamW (lr=0.001, wd=0.01)": ("adamw", {"lr": 0.001, "weight_decay": 0.01}),
        "SAM (lr=0.1, ρ=0.05)": ("sam", {"lr": 0.1, "rho": 0.05}),
    }

    results = {}

    for name, (opt_type, opt_kwargs) in configs.items():
        if verbose:
            print(f"\n{'=' * 60}")
            print(f"  Training: {name}")
            print(f"{'=' * 60}")

        np.random.seed(42)
        model = model_fn()

        if opt_type == "sgd":
            optimizer = SGD(model.parameters(), **opt_kwargs)
        elif opt_type == "adam":
            optimizer = Adam(model.parameters(), **opt_kwargs)
        elif opt_type == "adamw":
            optimizer = AdamW(model.parameters(), **opt_kwargs)
        elif opt_type == "sam":
            optimizer = SAM(model.parameters(), **opt_kwargs)

        loader = DataLoader(x_train, y_train, batch_size=batch_size, shuffle=True)
        loss_history = []

        t0 = time.time()
        for epoch in range(1, n_epochs + 1):
            epoch_loss = 0.0
            n_batches = 0
            for xb, yb in loader:
                if opt_type == "sam":

                    def closure():
                        optimizer.zero_grad()
                        logits = model(Tensor(xb))
                        loss = criterion(logits, yb)
                        loss.backward()
                        return loss.item()

                    loss_val = optimizer.step_full(closure)
                else:
                    logits = model(Tensor(xb))
                    loss = criterion(logits, yb)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    loss_val = loss.item()

                loss_history.append(loss_val)
                epoch_loss += loss_val
                n_batches += 1

            if verbose:
                print(f"  Epoch {epoch}/{n_epochs}  loss={epoch_loss / n_batches:.4f}")

        train_time = time.time() - t0

        # Evaluate
        model.eval()
        correct = 0
        for txb, tyb in DataLoader(x_test, y_test, batch_size=512, shuffle=False):
            preds = np.argmax(model(Tensor(txb)).data, axis=1)
            correct += (preds == tyb).sum()
        accuracy = correct / len(y_test)

        if verbose:
            print(f"  Test accuracy: {accuracy:.4f}  ({train_time:.1f}s)")

        # --- Hessian analysis after training ---
        if verbose:
            print("  Computing sharpness metrics...")

        x_hess = x_test[:hessian_batch_size]
        y_hess = y_test[:hessian_batch_size]

        sharp, loss_0, _ = epsilon_sharpness(
            model, criterion, x_hess, y_hess, epsilon=1e-3, n_directions=20
        )

        lam_max, _, _ = top_hessian_eigenvalue(model, criterion, x_hess, y_hess, n_iter=30)

        trace, trace_std = hutchinson_trace(model, criterion, x_hess, y_hess, n_samples=10)

        n_params = sum(p.data.size for p in model.parameters())

        results[name] = {
            "accuracy": accuracy,
            "sharpness": sharp,
            "top_eigenvalue": lam_max,
            "trace": trace,
            "trace_per_param": trace / n_params,
            "loss": loss_history,
            "train_time": train_time,
            "n_params": n_params,
        }

        if verbose:
            print(f"  ε-sharpness:  {sharp:.6f}")
            print(f"  λ_max:        {lam_max:.4f}")
            print(f"  tr(H)/n:      {trace / n_params:.6f}")

    if verbose:
        print(f"\n{'=' * 70}")
        print(f"{'SHARPNESS STUDY RESULTS':^70s}")
        print(f"{'=' * 70}")
        print(f"{'Optimizer':<30s} {'Acc':>7s} {'Sharp':>10s} {'λ_max':>10s} {'tr(H)/n':>10s}")
        print(f"{'-' * 70}")
        for name, data in results.items():
            print(
                f"{name:<30s} {data['accuracy']:6.4f} "
                f"{data['sharpness']:10.6f} "
                f"{data['top_eigenvalue']:10.4f} "
                f"{data['trace_per_param']:10.6f}"
            )
        print(f"{'=' * 70}")
        print()
        sharpest = max(results.items(), key=lambda x: x[1]["sharpness"])
        flattest = min(results.items(), key=lambda x: x[1]["sharpness"])
        print(f"  Highest sharpness: {sharpest[0]} (sharpness={sharpest[1]['sharpness']:.6f})")
        print(f"  Lowest sharpness:  {flattest[0]} (sharpness={flattest[1]['sharpness']:.6f})")
        best_acc = max(results.items(), key=lambda x: x[1]["accuracy"])
        print(f"  Best accuracy:     {best_acc[0]} ({best_acc[1]['accuracy']:.4f})")

    return results
