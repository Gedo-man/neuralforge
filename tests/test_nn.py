"""Layers compared with PyTorch: outputs and gradients must match."""

import numpy as np
import pytest

from neuralforge import nn
from neuralforge.tensor import Tensor

torch = pytest.importorskip("torch")


def copy_weights(ours, theirs):
    theirs = dict(theirs.named_parameters())
    for name, param in ours.named_parameters():
        param.data = np.random.randn(*param.shape)
        theirs[name].data = torch.tensor(param.data)


def assert_same(ours, theirs, x):
    """Compare the output and every gradient, using a random weighted sum as the loss."""
    a, b = Tensor(x, requires_grad=True), torch.tensor(x, requires_grad=True)
    out, expected = ours(a), theirs(b)
    np.testing.assert_allclose(out.data, expected.detach().numpy(), atol=1e-9)
    weights = np.random.randn(*out.shape)
    (out * Tensor(weights)).sum().backward()
    (expected * torch.tensor(weights)).sum().backward()
    np.testing.assert_allclose(a.grad, b.grad.numpy(), atol=1e-9)
    theirs_params = dict(theirs.named_parameters())
    for name, param in ours.named_parameters():
        np.testing.assert_allclose(param.grad, theirs_params[name].grad.numpy(), atol=1e-9)


@pytest.mark.parametrize(
    "ours, theirs, shape",
    [
        (lambda: nn.Linear(4, 3), lambda: torch.nn.Linear(4, 3), (5, 4)),
        (lambda: nn.LayerNorm(6), lambda: torch.nn.LayerNorm(6), (2, 5, 6)),
        (
            lambda: nn.Conv2d(2, 3, 3, stride=2, padding=1),
            lambda: torch.nn.Conv2d(2, 3, 3, stride=2, padding=1),
            (2, 2, 7, 7),
        ),
        (lambda: nn.MaxPool2d(2), lambda: torch.nn.MaxPool2d(2), (2, 3, 6, 6)),
        (lambda: nn.AdaptiveAvgPool2d(1), lambda: torch.nn.AdaptiveAvgPool2d(1), (2, 3, 4, 4)),
    ],
    ids=["Linear", "LayerNorm", "Conv2d", "MaxPool2d", "AdaptiveAvgPool2d"],
)
def test_layer_matches_pytorch(ours, theirs, shape):
    ours, theirs = ours(), theirs().double()
    copy_weights(ours, theirs)
    assert_same(ours, theirs, np.random.randn(*shape))


@pytest.mark.parametrize("name, shape", [("BatchNorm1d", (8, 3)), ("BatchNorm2d", (4, 3, 5, 5))])
def test_batchnorm_training_gradients_match_pytorch(name, shape):
    ours, theirs = getattr(nn, name)(3), getattr(torch.nn, name)(3).double()
    copy_weights(ours, theirs)
    assert_same(ours, theirs, np.random.randn(*shape))


@pytest.mark.parametrize("name, shape", [("BatchNorm1d", (8, 3)), ("BatchNorm2d", (4, 3, 5, 5))])
def test_batchnorm_eval_matches_pytorch(name, shape):
    ours, theirs = getattr(nn, name)(3), getattr(torch.nn, name)(3).double()
    copy_weights(ours, theirs)
    for _ in range(3):
        x = np.random.randn(*shape) * 2 + 1
        ours(Tensor(x))
        theirs(torch.tensor(x))
    ours.eval()
    theirs.eval()
    assert_same(ours, theirs, np.random.randn(*shape))


def test_attention_with_a_causal_mask_matches_pytorch():
    d, heads, steps = 8, 2, 5
    ours = nn.MultiHeadAttention(d, heads)
    x = np.random.randn(3, steps, d)
    mask = np.triu(np.ones((steps, steps)), k=1) * -1e9
    a, b = Tensor(x, requires_grad=True), torch.tensor(x, requires_grad=True)
    params = {n: torch.tensor(p.data, requires_grad=True) for n, p in ours.named_parameters()}

    def project(name, value):
        return torch.nn.functional.linear(value, params[f"{name}.weight"], params[f"{name}.bias"])

    q, k, v = (
        project(n, b).view(3, steps, heads, -1).transpose(1, 2) for n in ("W_q", "W_k", "W_v")
    )
    attended = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    expected = project("W_o", attended.transpose(1, 2).reshape(3, steps, d))
    out = ours(a, mask=mask)
    np.testing.assert_allclose(out.data, expected.detach().numpy(), atol=1e-9)

    weights = np.random.randn(*out.shape)
    (out * Tensor(weights)).sum().backward()
    (expected * torch.tensor(weights)).sum().backward()
    np.testing.assert_allclose(a.grad, b.grad.numpy(), atol=1e-9)
    for name, param in ours.named_parameters():
        np.testing.assert_allclose(param.grad, params[name].grad.numpy(), atol=1e-9)


def test_dropout():
    layer = nn.Dropout(0.25)
    x = Tensor(np.ones((200, 200)), requires_grad=True)
    out = layer(x)
    out.sum().backward()
    kept = out.data != 0
    assert abs(kept.mean() - 0.75) < 0.01
    np.testing.assert_allclose(out.data[kept], 1 / 0.75)
    np.testing.assert_allclose(x.grad, out.data)  # x is all ones, so gradient == output
    layer.eval()
    np.testing.assert_array_equal(layer(x).data, x.data)
