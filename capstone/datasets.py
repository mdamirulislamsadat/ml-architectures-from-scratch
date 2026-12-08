"""Small offline datasets for the capstone projects (no downloads needed)."""
import glob
import os
import numpy as np


def spiral(n_per_class=100, classes=3, seed=0):
    """The classic 2-D spiral: not linearly separable."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for c in range(classes):
        r = np.linspace(0.0, 1, n_per_class)
        t = np.linspace(c * 4, (c + 1) * 4, n_per_class) + rng.normal(0, 0.2, n_per_class)
        X.append(np.c_[r * np.sin(t), r * np.cos(t)]); y.append(np.full(n_per_class, c))
    return np.concatenate(X), np.concatenate(y)


def bars(n, size=12, noise=0.3, seed=0):
    """Images with one line: 0 = horizontal, 1 = vertical, 2 = diagonal. Random position, Gaussian noise."""
    rng = np.random.default_rng(seed)
    X = rng.normal(0, noise, (n, 1, size, size)); y = rng.integers(0, 3, n); L = size // 2
    for i in range(n):
        r, c = rng.integers(0, size - L + 1, 2)
        for t in range(L):
            if y[i] == 0: X[i, 0, r, c + t] += 1
            elif y[i] == 1: X[i, 0, r + t, c] += 1
            else: X[i, 0, r + t, c + t] += 1
    return X, y


def text():
    """Concatenate this repo's own .py files as a training text (always available offline)."""
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.normpath(os.path.join(here, ".."))                # repo root
    files = sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True))
    return "\n".join(open(f, encoding="utf-8").read() for f in files)
