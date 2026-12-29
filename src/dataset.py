"""Torch Dataset + deterministic train/val/test split shared by all stages."""
import numpy as np
import torch
from torch.utils.data import Dataset

import config as C


class WindowDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.as_tensor(X, dtype=torch.long)
        self.y = torch.as_tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.X[i], self.y[i]


def load_splits(dataset):
    """Return (train, val, test) WindowDatasets and vocab size."""
    d = np.load(C.PROC / f"{dataset}_windows.npz")
    X, y, vocab = d["X"], d["y"], int(d["vocab"])
    rng = np.random.default_rng(C.SEED)
    idx = rng.permutation(len(y))
    n_test = int(len(y) * C.TEST_FRAC)
    n_val = int(len(y) * C.VAL_FRAC)
    te, va, tr = idx[:n_test], idx[n_test:n_test + n_val], idx[n_test + n_val:]
    mk = lambda s: WindowDataset(X[s], y[s])
    return mk(tr), mk(va), mk(te), vocab


def class_weights(ds):
    """Inverse-frequency weights to counter anomaly-class imbalance."""
    y = ds.y.numpy()
    pos = max(1, int(y.sum()))
    neg = max(1, len(y) - pos)
    w = torch.tensor([1.0 / neg, 1.0 / pos], dtype=torch.float)
    return (w / w.sum() * 2.0)
