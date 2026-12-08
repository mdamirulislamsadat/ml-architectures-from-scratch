"""Draws docs/spiral-decision-boundary.png: a linear classifier vs the hand-written NumPy MLP (P1) on the spiral.

Run from the repo root:  python docs/make_figure.py   (needs matplotlib)
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "capstone"))
from datasets import spiral
from p1_autograd_and_mlp import cross_entropy

X, y = spiral()
rng = np.random.default_rng(0)

# Same training loop as capstone/p1_autograd_and_mlp.py, Part B
W1 = rng.normal(0, 1.0, (2, 100)); b1 = np.zeros(100)
W2 = rng.normal(0, np.sqrt(2 / 100), (100, 3)); b2 = np.zeros(3)
lam, lr = 1e-3, 1.0
for _ in range(5000):
    h = np.maximum(0, X @ W1 + b1)
    _, dl = cross_entropy(h @ W2 + b2, y)
    dW2 = h.T @ dl + lam * W2; db2 = dl.sum(0)
    dh = dl @ W2.T * (h > 0)
    dW1 = X.T @ dh + lam * W1; db1 = dh.sum(0)
    W1 -= lr * dW1; b1 -= lr * db1; W2 -= lr * dW2; b2 -= lr * db2
Wl = rng.normal(0, 0.01, (2, 3)); bl = np.zeros(3)
for _ in range(3000):
    _, dl = cross_entropy(X @ Wl + bl, y); Wl -= X.T @ dl; bl -= dl.sum(0)

mlp = lambda P: (np.maximum(0, P @ W1 + b1) @ W2 + b2).argmax(1)
lin = lambda P: (P @ Wl + bl).argmax(1)

g = np.linspace(-1.2, 1.2, 400)
xx, yy = np.meshgrid(g, g)
grid = np.c_[xx.ravel(), yy.ravel()]
colors = ["#e45756", "#4c78a8", "#54a24b"]
fig, axes = plt.subplots(1, 2, figsize=(10, 5), facecolor="#0d1117")
for ax, f, name in [(axes[0], lin, "Linear classifier"), (axes[1], mlp, "NumPy MLP (hand-written backprop)")]:
    acc = np.mean(f(X) == y)
    ax.set_facecolor("#0d1117")
    ax.contourf(xx, yy, f(grid).reshape(xx.shape), levels=[-.5, .5, 1.5, 2.5], colors=colors, alpha=.35)
    ax.scatter(X[:, 0], X[:, 1], c=[colors[k] for k in y], s=14, edgecolors="none")
    ax.set_title(f"{name}\ntraining accuracy {acc:.0%}", color="white", fontsize=12)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color("#30363d")
plt.tight_layout()
plt.savefig(os.path.join(HERE, "spiral-decision-boundary.png"), dpi=110, facecolor=fig.get_facecolor())
