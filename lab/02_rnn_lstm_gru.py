"""Days 3-4: vanilla RNN forward, BPTT by hand, vanishing/exploding gradients, LSTM and GRU cells.

Run:  py 02_rnn_lstm_gru.py
"""
import numpy as np
from labcore import sigmoid, num_grad, rel_err, header

# ------------------------------------------------------------------ scalar RNN
header("L1-1  scalar RNN: h_t = tanh(w_h*h_{t-1} + w_x*x_t), w_h=0.5, w_x=1, h0=0, x=[1,0,0]")
w_h, w_x = 0.5, 1.0
xs = [1.0, 0.0, 0.0]
h = [0.0]
for x in xs:
    h.append(np.tanh(w_h * h[-1] + w_x * x))
print("h1, h2, h3 =", np.round(h[1:], 4), "  <- the input '1' fades step by step")

header("L1-2  parameter count: input 10, hidden 20, output 5")
d_in, d_h, d_out = 10, 20, 5
rnn = d_h * d_in + d_h * d_h + d_h
print("RNN cell  W_xh + W_hh + b =", d_h * d_in, "+", d_h * d_h, "+", d_h, "=", rnn)
print("plus output layer W_hy + b_y =", d_out * d_h + d_out, " -> total", rnn + d_out * d_h + d_out)
print("LSTM (4 gates, one bias each) =", 4 * rnn, "| GRU (3 gates) =", 3 * rnn)
print("PyTorch convention (two bias vectors per gate): LSTM =", 4 * (rnn + d_h), "| GRU =", 3 * (rnn + d_h))

header("L2-3  how much does h3 still depend on h1?  dh3/dh1 = prod w_h*(1-h_t^2)")
d = (w_h * (1 - h[2] ** 2)) * (w_h * (1 - h[3] ** 2))
print("dh3/dh1 =", round(d, 4))
print("upper bound after 20 steps with w_h=0.5 (tanh' <= 1): 0.5^20 =", f"{0.5**20:.2e}")
print("linear RNN with w_h=2 after 20 steps: 2^20 =", 2 ** 20, " <- exploding")

header("L2-4  BPTT by hand: L = 0.5*(h2 - 1)^2, find dL/dw_h")
def loss_wh(p):
    wh = p[0]; hh = 0.0
    for x in xs[:2]:
        hh = np.tanh(wh * hh + w_x * x)
    return 0.5 * (hh - 1.0) ** 2
h1, h2 = h[1], h[2]
dL_dh2 = h2 - 1.0
dh1_dwh = (1 - h1 ** 2) * 0.0            # h0 = 0, so w_h had no effect at step 1
dh2_dwh = (1 - h2 ** 2) * (h1 + w_h * dh1_dwh)
print(f"dL/dh2 = {dL_dh2:.4f}, (1-h2^2) = {1-h2**2:.4f}, h1 = {h1:.4f}")
print("dL/dw_h (hand) =", round(dL_dh2 * dh2_dwh, 4), "| numerical =", np.round(num_grad(loss_wh, [w_h]), 4))

# ------------------------------------------------------------------ vector RNN + full BPTT with check
header("L2-5  vector RNN, full BPTT, gradient check")
rng = np.random.default_rng(1)
D_in, D_h, T = 3, 4, 5
Wx = rng.normal(0, 0.5, (D_h, D_in)); Wh = rng.normal(0, 0.5, (D_h, D_h)); b = np.zeros(D_h)
X = rng.normal(0, 1, (T, D_in)); target = rng.normal(0, 1, D_h)


def run(Wx, Wh, b):
    hs = [np.zeros(D_h)]
    for t in range(T):
        hs.append(np.tanh(Wx @ X[t] + Wh @ hs[-1] + b))
    return hs, 0.5 * np.sum((hs[-1] - target) ** 2)


hs, L = run(Wx, Wh, b)
gWx, gWh, gb = np.zeros_like(Wx), np.zeros_like(Wh), np.zeros_like(b)
dh = hs[-1] - target                         # dL/dh_T
for t in reversed(range(T)):                 # walk back through time
    dz = dh * (1 - hs[t + 1] ** 2)           # through tanh
    gWx += np.outer(dz, X[t]); gWh += np.outer(dz, hs[t]); gb += dz
    dh = Wh.T @ dz                           # pass to h_{t-1}
print("rel. error Wh:", f"{rel_err(gWh, num_grad(lambda W: run(Wx, W, b)[1], Wh)):.1e}",
      "| Wx:", f"{rel_err(gWx, num_grad(lambda W: run(W, Wh, b)[1], Wx)):.1e}",
      "| b:", f"{rel_err(gb, num_grad(lambda v: run(Wx, Wh, v)[1], b)):.1e}")

header("Thought experiment: gradient norm ||dh_T/dh_t|| as we go back in time (T=50, hidden 32)")
T2, D = 50, 32
for name, scale in [("small W (0.5/sqrt(D))", 0.5), ("medium W (1.0/sqrt(D))", 1.0), ("large W (2.0/sqrt(D))", 2.0)]:
    W = rng.normal(0, scale / np.sqrt(D), (D, D))
    hh = np.zeros(D); Hs = []
    for t in range(T2):
        hh = np.tanh(W @ hh + rng.normal(0, 1, D)); Hs.append(hh)
    J = np.eye(D); norms = []
    for t in reversed(range(T2)):
        J = J @ np.diag(1 - Hs[t] ** 2) @ W      # one more step of the chain rule
        norms.append(np.linalg.norm(J, 2))
    print(f"  {name:24s} steps back 1,10,30,49: " + ", ".join(f"{norms[k]:.1e}" for k in [0, 9, 29, 48]))

# ------------------------------------------------------------------ LSTM and GRU
header("L1-6  LSTM cell with gates given: c_prev=2, f=0.9, i=0.5, g=0.4, o=0.8")
c_prev, f, i_, g, o = 2.0, 0.9, 0.5, 0.4, 0.8
c = f * c_prev + i_ * g; hL = o * np.tanh(c)
print(f"c_t = f*c_prev + i*g = {c:.4f} | h_t = o*tanh(c_t) = {hL:.4f}")
print(f"dc_t/dc_prev = f = {f}; over 20 steps with f=0.9: {f**20:.4f}  (vs RNN bound 0.5^20 = {0.5**20:.1e})")


def lstm_step(x, h, c, W, U, b):
    """W: (4H, D), U: (4H, H). Gate order: i, f, g, o."""
    H = h.shape[0]
    z = W @ x + U @ h + b
    i = sigmoid(z[:H]); f = sigmoid(z[H:2 * H]); g = np.tanh(z[2 * H:3 * H]); o = sigmoid(z[3 * H:])
    c = f * c + i * g
    return o * np.tanh(c), c


def gru_step(x, h, Wz, Uz, Wr, Ur, Wh_, Uh_, bz=0.0):
    """Cho et al. 2014 form: h_t = z*h_{t-1} + (1-z)*h_tilde (d2l uses the same form)."""
    z = sigmoid(Wz @ x + Uz @ h + bz)          # z close to 1 = keep the old state
    r = sigmoid(Wr @ x + Ur @ h)
    h_tilde = np.tanh(Wh_ @ x + Uh_ @ (r * h))
    return z * h + (1 - z) * h_tilde


header("L2-7  memory test: feed a 1 at t=0, then zeros for 30 steps; how much survives in h?")
H, Dx = 8, 1
rng = np.random.default_rng(2)
W = rng.normal(0, 0.5, (4 * H, Dx)); U = rng.normal(0, 0.3, (4 * H, H))
b = np.zeros(4 * H); b[H:2 * H] = 3.0          # forget-gate bias = 3 -> f close to sigmoid(3) = 0.95
Wr = rng.normal(0, 0.5, (H, Dx)); Ur = rng.normal(0, 0.3, (H, H))
seqs = {"RNN": None, "LSTM": None, "GRU": None}
for name in seqs:
    h = np.zeros(H); c = np.zeros(H); h_first = None
    Wrnn = rng.normal(0, 0.3, (H, H))
    for t in range(31):
        x = np.array([1.0 if t == 0 else 0.0])
        if name == "RNN":
            h = np.tanh(Wrnn @ h + W[:H] @ x)
        elif name == "LSTM":
            h, c = lstm_step(x, h, c, W, U, b)
        else:
            h = gru_step(x, h, W[:H], U[:H], Wr, Ur, W[2 * H:3 * H], U[2 * H:3 * H], bz=3.0)
        if t == 0:
            h_first = np.linalg.norm(h)
    print(f"  {name:4s}  ||h_0|| = {h_first:.3f}   ||h_30|| = {np.linalg.norm(h):.2e}")
print("  (random weights, no training. LSTM forget bias = 3 and GRU update bias = 3 both mean 'mostly keep'.)")
print("  Try: set both biases to 0 and rerun -> the gated cells forget much faster too.")
