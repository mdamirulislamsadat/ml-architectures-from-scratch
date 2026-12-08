"""Days 8-9: scaled dot-product attention, causal mask, multi-head attention, sinusoidal PE, RoPE.

Run:  py 05_self_attention.py
"""
import numpy as np
from labcore import softmax, header, bar


def attention(Q, K, V, mask=None):
    """softmax(Q K^T / sqrt(d_k)) V.  mask: True where attention is NOT allowed."""
    d_k = Q.shape[-1]
    S = Q @ K.swapaxes(-1, -2) / np.sqrt(d_k)
    if mask is not None:
        S = np.where(mask, -np.inf, S)
    A = softmax(S, axis=-1)
    return A @ V, A, S


X = np.array([[1, 0], [0, 1], [1, 1.]])        # 3 tokens, d = 2; W_Q = W_K = W_V = I

header("L1-1  self-attention by hand (Q = K = V = X)")
out, A, S = attention(X, X, X)
print("Q K^T =\n", X @ X.T, "\nscaled by 1/sqrt(2) =\n", S, "\nweights A (rows sum to 1) =\n", A, "\noutput = A V =\n", out)

header("L1-2  causal mask (token t may look only at tokens <= t)")
causal = np.triu(np.ones((3, 3), bool), k=1)
out_m, A_m, _ = attention(X, X, X, causal)
print("mask (True = blocked)\n", causal.astype(int), "\nweights\n", A_m, "\noutput\n", out_m)

header("L1-3  multi-head attention parameter count, d_model = 512, h = 8")
d, h = 512, 8
print("  d_k = d_model/h =", d // h, "| W_Q,W_K,W_V,W_O each 512x512 ->", 4 * d * d, "weights +", 4 * d, "biases =", 4 * d * d + 4 * d)

header("L2-4  why divide by sqrt(d_k)?  Var(q.k) = d_k for unit-variance entries")
rng = np.random.default_rng(0)
for dk in [4, 64, 512]:
    q = rng.normal(0, 1, (20000, dk)); k = rng.normal(0, 1, (20000, dk))
    dots = np.sum(q * k, 1)
    logits = rng.normal(0, 1, (2000, 10, dk)) @ rng.normal(0, 1, dk)
    p_raw = softmax(logits, -1).max(-1).mean(); p_sc = softmax(logits / np.sqrt(dk), -1).max(-1).mean()
    print(f"  d_k={dk:3d}: var(q.k)={dots.var():7.1f} | mean max-weight over 10 keys: unscaled {p_raw:.3f}, scaled {p_sc:.3f}")
print("  -> unscaled, softmax becomes nearly one-hot as d_k grows (tiny gradients); scaling keeps it soft.")

header("L2-5  two heads by hand: d_model=4, head 1 = dims 0-1, head 2 = dims 2-3, all W = I")
X2 = np.array([[1, 0, 1, 0], [0, 1, 1, 1.]])
heads = []
for hd, sl in enumerate([slice(0, 2), slice(2, 4)]):
    o, a, _ = attention(X2[:, sl], X2[:, sl], X2[:, sl])
    print(f"  head {hd+1}: weights\n", a, "\n  output\n", o)
    heads.append(o)
print("  concat (W_O = I):\n", np.concatenate(heads, 1))
print("  -> each head made its own attention pattern from its own slice of the features.")

header("L2-6  sinusoidal positional encoding, d_model = 4")
def sinusoid_pe(n_pos, d_model):
    pos = np.arange(n_pos)[:, None]; i = np.arange(0, d_model, 2)[None]
    ang = pos / (10000 ** (i / d_model))
    pe = np.zeros((n_pos, d_model)); pe[:, 0::2] = np.sin(ang); pe[:, 1::2] = np.cos(ang)
    return pe
print(sinusoid_pe(3, 4), "\n  (row = position 0,1,2; columns = sin, cos, sin, cos at frequencies 1 and 1/100)")

header("L2-7  RoPE: rotate q at position m and k at position n; the dot product depends only on m - n")
def rope2(v, pos, theta=0.5):
    c, s = np.cos(pos * theta), np.sin(pos * theta)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])
q = np.array([1., 0.]); k = np.array([1., 0.])
for m, n in [(3, 1), (5, 3), (10, 8), (4, 1)]:
    print(f"  m={m:2d}, n={n}: q_m . k_n = {rope2(q, m) @ rope2(k, n):.4f}   (m-n = {m-n}, cos((m-n)*0.5) = {np.cos((m-n)*0.5):.4f})")

header("Thought experiment: without positions, self-attention is permutation-equivariant")
rng = np.random.default_rng(1)
Z = rng.normal(0, 1, (5, 8)); Wq, Wk, Wv = (rng.normal(0, .3, (8, 8)) for _ in range(3))
perm = np.array([3, 0, 4, 1, 2])
o1 = attention(Z @ Wq, Z @ Wk, Z @ Wv)[0]; o2 = attention(Z[perm] @ Wq, Z[perm] @ Wk, Z[perm] @ Wv)[0]
print("  shuffle tokens -> outputs shuffle the same way:", np.allclose(o1[perm], o2), "('dog bites man' = 'man bites dog' without PE)")

header("Visualise: the attention row of token 3 in L1-1")
bar(A[2], ["tok1", "tok2", "tok3"])
