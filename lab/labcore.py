"""Shared helpers for the architecture lab (NumPy only, CPU, no GPU needed)."""
import numpy as np

np.set_printoptions(precision=4, suppress=True)


def softmax(x, axis=-1):
    """Numerically stable softmax: subtracting the max does not change the result."""
    x = np.asarray(x, dtype=float)
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def gelu(x):
    """Exact GELU = x * Phi(x), via erf (no SciPy needed)."""
    from math import erf, sqrt
    v = np.vectorize(lambda t: 0.5 * t * (1.0 + erf(t / sqrt(2.0))))
    return v(np.asarray(x, dtype=float))


def silu(x):  # also called Swish with beta = 1
    return x * sigmoid(x)


ACTS = {
    "relu": lambda x: np.maximum(0, x),
    "tanh": np.tanh,
    "sigmoid": sigmoid,
    "gelu": gelu,
    "silu": silu,
    "identity": lambda x: x,
}


def num_grad(f, x, eps=1e-6):
    """Central-difference gradient of scalar f at array x (used to CHECK hand-derived backprop)."""
    x = np.array(x, dtype=float)
    g = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps; fp = f(x)
        x[i] = old - eps; fm = f(x)
        x[i] = old
        g[i] = (fp - fm) / (2 * eps)
    return g


def rel_err(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.max(np.abs(a - b) / np.maximum(1e-12, np.abs(a) + np.abs(b))))


def header(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def bar(values, labels=None, width=40):
    """Tiny ASCII bar chart so you can 'see' attention weights in the terminal."""
    values = np.asarray(values, float)
    m = max(1e-12, values.max())
    for i, v in enumerate(values):
        lab = labels[i] if labels else str(i)
        print(f"  {lab:>8} {v:7.4f} " + "#" * int(round(width * v / m)))
