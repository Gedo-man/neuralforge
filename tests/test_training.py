"""One small end-to-end run: the whole stack has to learn XOR."""

import numpy as np

from neuralforge.nn import CrossEntropyLoss, Linear, ReLU, Sequential
from neuralforge.optim import Adam
from neuralforge.tensor import Tensor


def test_network_learns_xor():
    x = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([0, 1, 1, 0])
    model = Sequential(Linear(2, 16), ReLU(), Linear(16, 2))
    optimizer, criterion = Adam(model.parameters(), lr=0.05), CrossEntropyLoss()
    for _ in range(200):
        optimizer.zero_grad()
        loss = criterion(model(Tensor(x)), y)
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05
    np.testing.assert_array_equal(model(Tensor(x)).data.argmax(axis=1), y)
