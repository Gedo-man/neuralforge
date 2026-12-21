"""Optimizers compared with PyTorch over several steps, and SAM checked by hand."""

import numpy as np
import pytest

from neuralforge.nn import Parameter
from neuralforge.optim import (
    SAM,
    SGD,
    Adam,
    AdamW,
    CosineAnnealingLR,
    StepLR,
    WarmupCosineScheduler,
)

torch = pytest.importorskip("torch")


@pytest.mark.parametrize(
    "ours, theirs, options",
    [
        (SGD, torch.optim.SGD, {"lr": 0.1}),
        (SGD, torch.optim.SGD, {"lr": 0.1, "momentum": 0.9, "weight_decay": 0.01}),
        (Adam, torch.optim.Adam, {"lr": 0.01, "weight_decay": 0.01}),
        (AdamW, torch.optim.AdamW, {"lr": 0.01, "weight_decay": 0.1}),
    ],
    ids=["SGD", "SGD-momentum", "Adam", "AdamW"],
)
def test_optimizer_matches_pytorch(ours, theirs, options):
    start = np.random.randn(4, 3)
    a, b = Parameter(start), torch.tensor(start, requires_grad=True)
    optimizer, reference = ours([a], **options), theirs([b], **options)
    for _ in range(10):
        grad = np.random.randn(4, 3)
        a.grad, b.grad = grad.copy(), torch.tensor(grad)
        optimizer.step()
        reference.step()
    np.testing.assert_allclose(a.data, b.detach().numpy(), atol=1e-10)


@pytest.mark.parametrize("weight_decay", [0.0, 0.1])
def test_sam_step(weight_decay):
    """On f(w) = sum(c * w^2) / 2 the gradient is c * w, so the step is easy to write out."""
    c, start, lr, rho = np.array([1.0, 10.0]), np.array([1.0, -2.0]), 0.1, 0.05
    w = Parameter(start)
    optimizer = SAM([w], lr=lr, rho=rho, momentum=0.0, weight_decay=weight_decay)

    w.grad = c * w.data
    optimizer.first_step()
    offset = w.data - start
    np.testing.assert_allclose(np.linalg.norm(offset), rho)
    np.testing.assert_allclose(offset, rho * c * start / np.linalg.norm(c * start))

    w.grad = c * w.data
    optimizer.second_step()
    expected = start - lr * (c * (start + offset) + weight_decay * start)
    np.testing.assert_allclose(w.data, expected)


def learning_rates(make_scheduler, steps):
    optimizer = SGD([Parameter(np.zeros(1))], lr=1.0)
    scheduler = make_scheduler(optimizer)
    rates = []
    for _ in range(steps):
        scheduler.step()
        rates.append(optimizer.lr)
    return rates


def test_schedulers():
    np.testing.assert_allclose(
        learning_rates(lambda o: StepLR(o, step_size=2), 4), [1.0, 0.1, 0.1, 0.01]
    )
    np.testing.assert_allclose(
        learning_rates(lambda o: CosineAnnealingLR(o, T_max=2), 2), [0.5, 0.0], atol=1e-12
    )
    np.testing.assert_allclose(
        learning_rates(lambda o: WarmupCosineScheduler(o, warmup_steps=2, total_steps=4), 4),
        [0.5, 1.0, 0.5, 0.0],
        atol=1e-12,
    )
