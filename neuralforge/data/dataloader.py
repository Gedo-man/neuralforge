"""Mini-batch data loader with shuffling."""

import numpy as np


class DataLoader:
    """Yields mini-batches from numpy arrays, with optional shuffling.

    Parameters
    ----------
    *arrays : one or more np.ndarray (must share the first dimension)
    batch_size : int
    shuffle : bool
    """

    def __init__(self, *arrays, batch_size=32, shuffle=True):
        assert len(arrays) > 0, "Provide at least one array"
        self.n = arrays[0].shape[0]
        for a in arrays:
            assert a.shape[0] == self.n, "All arrays must have the same length"
        self.arrays = arrays
        self.batch_size = batch_size
        self.shuffle = shuffle

    def __len__(self):
        return int(np.ceil(self.n / self.batch_size))

    def __iter__(self):
        idx = np.arange(self.n)
        if self.shuffle:
            np.random.shuffle(idx)
        for start in range(0, self.n, self.batch_size):
            end = min(start + self.batch_size, self.n)
            batch_idx = idx[start:end]
            if len(self.arrays) == 1:
                yield self.arrays[0][batch_idx]
            else:
                yield tuple(a[batch_idx] for a in self.arrays)
