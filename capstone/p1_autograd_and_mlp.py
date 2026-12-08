"""P1 reference.
 Part A: a tiny scalar autograd engine (the idea behind Karpathy's micrograd, written from scratch here).
 Part B: a vectorised NumPy MLP (2 -> 100 ReLU -> 3 softmax) trained on the 3-class spiral.
Run:  py p1_autograd_and_mlp.py
"""
import math
import numpy as np
from np_layers import cross_entropy
from datasets import spiral


class Value:
    """A number that remembers how it was computed, so it can send gradients back."""
    def __init__(self, data, parents=(), op=""):
        self.data, self.grad, self._parents, self._op = float(data), 0.0, parents, op
        self._backward = lambda: None

    def __add__(self, o):
        o = o if isinstance(o, Value) else Value(o)
        out = Value(self.data + o.data, (self, o), "+")
        def bw():
            self.grad += out.grad; o.grad += out.grad           # d(a+b)/da = 1
        out._backward = bw; return out

    def __mul__(self, o):
        o = o if isinstance(o, Value) else Value(o)
        out = Value(self.data * o.data, (self, o), "*")
        def bw():
            self.grad += o.data * out.grad; o.grad += self.data * out.grad
        out._backward = bw; return out

    def __pow__(self, k):
        out = Value(self.data ** k, (self,), f"**{k}")
        def bw():
            self.grad += k * self.data ** (k - 1) * out.grad
        out._backward = bw; return out

    def tanh(self):
        t = math.tanh(self.data); out = Value(t, (self,), "tanh")
        def bw():
            self.grad += (1 - t * t) * out.grad
        out._backward = bw; return out

    def exp(self):
        e = math.exp(self.data); out = Value(e, (self,), "exp")
        def bw():
            self.grad += e * out.grad
        out._backward = bw; return out

    __radd__ = __add__; __rmul__ = __mul__
    def __neg__(self): return self * -1
    def __sub__(self, o): return self + (-o)
    def __truediv__(self, o): return self * (o if isinstance(o, Value) else Value(o)) ** -1
    def __rtruediv__(self, o): return Value(o) * self ** -1
    def __rsub__(self, o): return Value(o) + (-self)

    def backward(self):
        order, seen = [], set()
        def visit(v):                                         # topological order: parents before children
            if v not in seen:
                seen.add(v)
                for p in v._parents: visit(p)
                order.append(v)
        visit(self); self.grad = 1.0
        for v in reversed(order): v._backward()


if __name__ == "__main__":
    # ---- Part A: check the engine on note 01's neuron and on a messy expression
    w, b = Value(0.5), Value(-1.0)
    L = (1 / (1 + (-(w * 2 + b)).exp()) - 1) ** 2             # (sigmoid(w*x+b) - y)^2 with x=2, y=1
    L.backward()
    print(f"Part A  note-01 neuron: L={L.data:.4f}  dL/dw={w.grad:.4f}  dL/db={b.grad:.4f}  (expected 0.25, -0.5, -0.25)")
    a, c = Value(1.3), Value(-0.7)
    f = lambda a_, c_: ((a_ * c_).tanh() + a_ ** 3 / (c_ * c_ + 1)).exp()
    out = f(a, c); out.backward()
    h = 1e-6
    num_a = (f(Value(1.3 + h), Value(-0.7)).data - f(Value(1.3 - h), Value(-0.7)).data) / (2 * h)
    print(f"        messy expression: autograd d/da = {a.grad:.6f}, numerical = {num_a:.6f}")

    # ---- Part B: vectorised MLP on the spiral
    X, y = spiral()
    rng = np.random.default_rng(0)
    W1 = rng.normal(0, np.sqrt(2 / 2), (2, 100)); b1 = np.zeros(100)
    W2 = rng.normal(0, np.sqrt(2 / 100), (100, 3)); b2 = np.zeros(3)
    lam, lr = 1e-3, 1.0
    lin = lambda: (W1, b1, W2, b2)
    for step in range(1, 5001):
        hdn = np.maximum(0, X @ W1 + b1); logits = hdn @ W2 + b2
        loss, dl = cross_entropy(logits, y)
        loss += 0.5 * lam * (np.sum(W1 ** 2) + np.sum(W2 ** 2))      # L2 regularisation
        dW2 = hdn.T @ dl + lam * W2; db2 = dl.sum(0)
        dh = dl @ W2.T * (hdn > 0)
        dW1 = X.T @ dh + lam * W1; db1 = dh.sum(0)
        W1 -= lr * dW1; b1 -= lr * db1; W2 -= lr * dW2; b2 -= lr * db2
        if step % 1000 == 0:
            acc = np.mean((np.maximum(0, X @ W1 + b1) @ W2 + b2).argmax(1) == y)
            print(f"Part B  step {step}: loss {loss:.4f}, training accuracy {acc:.3f}")
    Wl = rng.normal(0, 0.01, (2, 3)); bl = np.zeros(3)
    for _ in range(3000):
        loss, dl = cross_entropy(X @ Wl + bl, y); Wl -= 1.0 * X.T @ dl; bl -= 1.0 * dl.sum(0)
    print(f"        for comparison, a LINEAR softmax classifier reaches {np.mean((X @ Wl + bl).argmax(1) == y):.3f}")
