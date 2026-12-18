#!/usr/bin/env python3
"""Train ResNet-18 on CIFAR-10 using NeuralForge.

Architecture : CIFAR-adapted ResNet-18 (initial 3x3 conv, no maxpool)
Optimizer    : Adam  lr=0.001
Target       : > 85 % test accuracy in 50 epochs

NOTE: Training on CPU with NumPy is slow (~minutes per epoch depending on
hardware).  Reduce epochs or batch size for a quick smoke test.
"""

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from neuralforge.data import DataLoader, load_cifar10
from neuralforge.nn import (
    AdaptiveAvgPool2d,
    BatchNorm2d,
    Conv2d,
    CrossEntropyLoss,
    Linear,
    Module,
    Sequential,
)
from neuralforge.optim import Adam
from neuralforge.optim.scheduler import CosineAnnealingLR
from neuralforge.tensor import Tensor

# ---- ResNet building blocks ----


class BasicBlock(Module):
    def __init__(self, in_ch, out_ch, stride=1):
        super().__init__()
        self.conv1 = Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = BatchNorm2d(out_ch)
        self.conv2 = Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = BatchNorm2d(out_ch)

        self.use_shortcut = stride != 1 or in_ch != out_ch
        if self.use_shortcut:
            self.sc_conv = Conv2d(in_ch, out_ch, 1, stride=stride, bias=False)
            self.sc_bn = BatchNorm2d(out_ch)

    def forward(self, x):
        identity = x
        out = self.bn1(self.conv1(x)).relu()
        out = self.bn2(self.conv2(out))
        if self.use_shortcut:
            identity = self.sc_bn(self.sc_conv(x))
        out = (out + identity).relu()
        return out


class ResNet18(Module):
    """CIFAR-10 adapted ResNet-18."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.conv1 = Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1 = BatchNorm2d(64)

        self.layer1 = self._make_layer(64, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)

        self.pool = AdaptiveAvgPool2d(1)
        self.fc = Linear(512, num_classes)

    def _make_layer(self, in_ch, out_ch, n_blocks, stride):
        layers = [BasicBlock(in_ch, out_ch, stride)]
        for _ in range(1, n_blocks):
            layers.append(BasicBlock(out_ch, out_ch, 1))
        return Sequential(*layers)

    def forward(self, x):
        x = self.bn1(self.conv1(x)).relu()
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x)  # (N, 512, 1, 1)
        x = x.reshape(x.shape[0], -1)  # (N, 512)
        return self.fc(x)


# ---- data augmentation ----


def augment(images):
    """Random horizontal flip + random crop with 4-pixel padding."""
    N, C, H, W = images.shape
    padded = np.pad(images, ((0, 0), (0, 0), (4, 4), (4, 4)), mode="constant")
    out = np.empty_like(images)
    for i in range(N):
        y = np.random.randint(0, 9)
        x = np.random.randint(0, 9)
        crop = padded[i, :, y : y + H, x : x + W]
        if np.random.rand() > 0.5:
            crop = crop[:, :, ::-1].copy()
        out[i] = crop
    return out


# ---- helpers ----


def accuracy(model, x, y, batch_size=256):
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
    print("Loading CIFAR-10 ...")
    x_train, y_train, x_test, y_test = load_cifar10()
    # per-channel normalisation
    mean = x_train.mean(axis=(0, 2, 3), keepdims=True)
    std = x_train.std(axis=(0, 2, 3), keepdims=True) + 1e-8
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std
    print(f"  train: {x_train.shape}  test: {x_test.shape}")

    model = ResNet18(num_classes=10)
    criterion = CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=1e-3)
    scheduler = CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-5)

    print(f"Parameters: {model.num_parameters():,}")
    print()

    epochs = 50
    batch_size = 128
    for epoch in range(1, epochs + 1):
        epoch_loss, n = 0.0, 0
        t0 = time.time()

        x_aug = augment(x_train)
        loader = DataLoader(x_aug, y_train, batch_size=batch_size, shuffle=True)

        for xb, yb in loader:
            logits = model(Tensor(xb))
            loss = criterion(logits, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            n += 1

        scheduler.step()
        dt = time.time() - t0
        avg_loss = epoch_loss / n

        if epoch % 5 == 0 or epoch == 1:
            test_acc = accuracy(model, x_test, y_test)
            print(
                f"Epoch {epoch:3d}/{epochs}  loss={avg_loss:.4f}  "
                f"test_acc={test_acc:.4f}  lr={optimizer.lr:.6f}  time={dt:.1f}s"
            )
        else:
            print(
                f"Epoch {epoch:3d}/{epochs}  loss={avg_loss:.4f}  "
                f"lr={optimizer.lr:.6f}  time={dt:.1f}s"
            )

    final_acc = accuracy(model, x_test, y_test)
    print(f"\nFinal test accuracy: {final_acc:.4f}")


if __name__ == "__main__":
    main()
