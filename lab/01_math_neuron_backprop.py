"""Days 1-2: vectors, softmax, one neuron, backprop by hand, and a 2-layer MLP that learns XOR.

Run:  py 01_math_neuron_backprop.py            (default activation tanh)
      py 01_math_neuron_backprop.py relu       (try: relu, sigmoid, gelu, silu)
"""
import sys
import numpy as np
from labcore import softmax, sigmoid, ACTS, num_grad, rel_err, header

header("L1-1  dot product and cosine")
a, b = np.array([1, 2, 3.]), np.array([4, -1, 2.])
dot = a @ b
cos = dot / (np.linalg.norm(a) * np.linalg.norm(b))
print("a.b =", dot, "| |a| =", round(np.linalg.norm(a), 4), "| |b| =", round(np.linalg.norm(b), 4), "| cos =", round(cos, 4))
assert dot == 8

header("L1-2  softmax([2,1,0]) and shift invariance")
p = softmax([2, 1, 0])
print("softmax =", p, " sum =", p.sum())
print("softmax([102,101,100]) =", softmax([102, 101, 100]), "(same: adding a constant changes nothing)")

header("L1-3  matrix shapes")
print("(2x3)@(3x4) ->", (np.ones((2, 3)) @ np.ones((3, 4))).shape)
try:
    np.ones((4, 3)) @ np.ones((4, 3))
except ValueError as e:
    print("(4x3)@(4x3) -> error:", str(e)[:60], "...")

header("L1-4  one neuron x=[1,2], w=[0.5,-1], b=1")
x, w, bb = np.array([1, 2.]), np.array([0.5, -1.]), 1.0
z = w @ x + bb
print("z =", z, "| relu =", max(0, z), "| sigmoid =", round(float(sigmoid(z)), 4), "| tanh =", round(float(np.tanh(z)), 4))

header("L2-5  backprop by hand: L = (sigmoid(w*x+b) - y)^2, x=2, w=0.5, b=-1, y=1")
x, w, bb, y = 2.0, 0.5, -1.0, 1.0
z = w * x + bb; a_ = sigmoid(z); L = (a_ - y) ** 2
dL_da = 2 * (a_ - y); da_dz = a_ * (1 - a_)
dL_dw = dL_da * da_dz * x; dL_db = dL_da * da_dz
print(f"forward: z={z}, a={a_:.4f}, L={L:.4f}")
print(f"backward: dL/da={dL_da:.4f}, da/dz={da_dz:.4f}, dL/dw={dL_dw:.4f}, dL/db={dL_db:.4f}")
f = lambda p_: (sigmoid(p_[0] * x + p_[1]) - y) ** 2
print("numerical check:", num_grad(f, [w, bb]))
w2, b2 = w - 1.0 * dL_dw, bb - 1.0 * dL_db
L2 = (sigmoid(w2 * x + b2) - y) ** 2
print(f"after one GD step (lr=1): w={w2}, b={b2}, z={w2*x+b2}, a={sigmoid(w2*x+b2):.4f}, L={L2:.4f}  (loss went down)")

header("L2-6  softmax + cross-entropy gradient = p - y")
logits = np.array([2, 1, 0.]); target = 0
ce = lambda z_: -np.log(softmax(z_)[target])
p = softmax(logits); yv = np.eye(3)[target]
print("loss =", round(float(ce(logits)), 4), "| p - y =", p - yv, "| numerical =", num_grad(ce, logits))

# ---------------------------------------------------------------- XOR MLP
header("L2-8  2-layer MLP learns XOR (manual backprop, checked numerically)")
act_name = sys.argv[1] if len(sys.argv) > 1 else "tanh"
act = ACTS[act_name]
dact = {
    "tanh": lambda z_: 1 - np.tanh(z_) ** 2,
    "relu": lambda z_: (z_ > 0).astype(float),
    "sigmoid": lambda z_: sigmoid(z_) * (1 - sigmoid(z_)),
    "silu": lambda z_: sigmoid(z_) * (1 + z_ * (1 - sigmoid(z_))),
    "gelu": lambda z_: (act(z_ + 1e-5) - act(z_ - 1e-5)) / 2e-5,
}[act_name]

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1.]]); Y = np.array([[0], [1], [1], [0.]])
rng = np.random.default_rng(0)
H = 8
P = {"W1": rng.normal(0, 1, (2, H)), "b1": np.zeros(H), "W2": rng.normal(0, 1, (H, 1)), "b2": np.zeros(1)}


def forward(P):
    z1 = X @ P["W1"] + P["b1"]; h = act(z1)
    z2 = h @ P["W2"] + P["b2"]; out = sigmoid(z2)
    loss = np.mean((out - Y) ** 2)
    return loss, (z1, h, z2, out)


def backward(P, cache):
    z1, h, z2, out = cache
    n = X.shape[0]
    d_out = 2 * (out - Y) / n               # dL/dout
    d_z2 = d_out * out * (1 - out)          # through sigmoid
    g = {"W2": h.T @ d_z2, "b2": d_z2.sum(0)}
    d_h = d_z2 @ P["W2"].T                  # back through W2
    d_z1 = d_h * dact(z1)                   # through the hidden activation
    g["W1"] = X.T @ d_z1; g["b1"] = d_z1.sum(0)
    return g


loss, cache = forward(P); g = backward(P, cache)
for k in P:
    def f_k(v, k=k):
        Q = dict(P); Q[k] = v
        return forward(Q)[0]
    print(f"grad check {k}: relative error = {rel_err(g[k], num_grad(f_k, P[k])):.2e}")

for step in range(5001):
    loss, cache = forward(P); g = backward(P, cache)
    for k in P:
        P[k] -= 2.0 * g[k]
    if step % 1000 == 0:
        print(f"step {step:5d}  loss {loss:.5f}")
print("predictions:", forward(P)[1][3].ravel().round(3), " target:", Y.ravel())
