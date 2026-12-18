"""Dataset downloaders for MNIST, CIFAR-10, and Tiny Shakespeare."""

import gzip
import hashlib
import os
import pickle
import struct
import tarfile
import urllib.request

import numpy as np

_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data_cache")


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def _download(url, dest):
    if os.path.exists(dest):
        return
    _ensure_dir(os.path.dirname(dest))
    print(f"Downloading {url} ...")
    urllib.request.urlretrieve(url, dest)


# ---- MNIST ----

_MNIST_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
_MNIST_FILES = {
    "train_images": "train-images-idx3-ubyte.gz",
    "train_labels": "train-labels-idx1-ubyte.gz",
    "test_images":  "t10k-images-idx3-ubyte.gz",
    "test_labels":  "t10k-labels-idx1-ubyte.gz",
}


def _read_idx_images(path):
    with gzip.open(path, "rb") as f:
        _, n, rows, cols = struct.unpack(">IIII", f.read(16))
        data = np.frombuffer(f.read(), dtype=np.uint8).reshape(n, rows * cols)
    return data.astype(np.float64) / 255.0


def _read_idx_labels(path):
    with gzip.open(path, "rb") as f:
        struct.unpack(">II", f.read(8))
        return np.frombuffer(f.read(), dtype=np.uint8)


def load_mnist(data_dir=None):
    """Return (x_train, y_train, x_test, y_test) normalised to [0, 1].

    x shapes: (N, 784) float64.  y shapes: (N,) int.
    """
    data_dir = data_dir or os.path.join(_DATA_DIR, "mnist")
    _ensure_dir(data_dir)

    for key, fname in _MNIST_FILES.items():
        _download(_MNIST_URL + fname, os.path.join(data_dir, fname))

    x_train = _read_idx_images(os.path.join(data_dir, _MNIST_FILES["train_images"]))
    y_train = _read_idx_labels(os.path.join(data_dir, _MNIST_FILES["train_labels"]))
    x_test  = _read_idx_images(os.path.join(data_dir, _MNIST_FILES["test_images"]))
    y_test  = _read_idx_labels(os.path.join(data_dir, _MNIST_FILES["test_labels"]))
    return x_train, y_train, x_test, y_test


# ---- CIFAR-10 ----

_CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"


def load_cifar10(data_dir=None):
    """Return (x_train, y_train, x_test, y_test).

    x shapes: (N, 3, 32, 32) float64 in [0, 1].  y shapes: (N,) int.
    """
    data_dir = data_dir or os.path.join(_DATA_DIR, "cifar10")
    _ensure_dir(data_dir)
    tar_path = os.path.join(data_dir, "cifar-10-python.tar.gz")
    _download(_CIFAR10_URL, tar_path)

    extract_dir = os.path.join(data_dir, "cifar-10-batches-py")
    if not os.path.isdir(extract_dir):
        print("Extracting CIFAR-10 ...")
        with tarfile.open(tar_path, "r:gz") as tar:
            tar.extractall(data_dir)

    def _load_batch(path):
        with open(path, "rb") as f:
            d = pickle.load(f, encoding="bytes")
        return d[b"data"].astype(np.float64) / 255.0, np.array(d[b"labels"], dtype=np.int64)

    xs, ys = [], []
    for i in range(1, 6):
        x, y = _load_batch(os.path.join(extract_dir, f"data_batch_{i}"))
        xs.append(x)
        ys.append(y)
    x_train = np.concatenate(xs).reshape(-1, 3, 32, 32)
    y_train = np.concatenate(ys)
    x_test, y_test = _load_batch(os.path.join(extract_dir, "test_batch"))
    x_test = x_test.reshape(-1, 3, 32, 32)

    return x_train, y_train, x_test, y_test


# ---- Tiny Shakespeare ----

_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
)


def load_shakespeare(data_dir=None):
    """Return the raw text of Tiny Shakespeare as a string."""
    data_dir = data_dir or os.path.join(_DATA_DIR, "shakespeare")
    _ensure_dir(data_dir)
    path = os.path.join(data_dir, "input.txt")
    _download(_SHAKESPEARE_URL, path)
    with open(path, "r") as f:
        return f.read()
