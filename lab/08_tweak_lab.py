"""Day 14 and later: the TWEAK LAB. Change one thing at a time and watch what happens.

  T1  similarity: dot vs scaled dot vs cosine (with temperature) vs negative distance vs additive
  T2  activations: how a signal survives 30 layers with relu / tanh / sigmoid / gelu / silu
  T3  activation inside an RNN: tanh vs relu vs identity (gradient through time)
  T4  complex numbers: RoPE as complex multiplication; a unitary (complex) RNN keeps norms
  T5  feature-map ("linear") attention: an RNN-like form of attention

Run:  py 08_tweak_lab.py
No training here: every experiment is a forward pass or a gradient computation you can reason about.
For training-based comparisons, see the README (Google Colab + PyTorch).
"""
import numpy as np
from labcore import softmax, ACTS, header, bar

rng = np.random.default_rng(0)


def entropy(p):
    p = np.clip(p, 1e-12, 1); return float(-(p * np.log(p)).sum(-1).mean())


# ---------------------------------------------------------------- T1
header("T1-a  the same query/keys from Day 5, five similarity functions")
Hs = np.array([[1, 0], [0, 1], [1, 1.]]); s = np.array([2, 1.])
cos = (Hs @ s) / (np.linalg.norm(Hs, axis=1) * np.linalg.norm(s))
sims = {
    "dot": Hs @ s,
    "scaled dot (/sqrt 2)": Hs @ s / np.sqrt(2),
    "cosine (tau=1)": cos,
    "cosine (tau=0.1)": cos / 0.1,
    "neg. sq. distance": -np.sum((Hs - s) ** 2, 1),
}
for name, sc in sims.items():
    print(f"  {name:22s} scores {np.round(sc, 4)} -> weights {softmax(sc)}")
print("  Note: dot rewards h3 partly because |h3| is the largest. Cosine ignores length: h3 still wins (smallest angle)")
print("  but cos lives in [-1, 1], so the weights flatten. Dividing by tau = 0.1 sharpens them again.")
print("  Distance: -|q-k|^2 = 2 q.k - |q|^2 - |k|^2, i.e. dot product with a penalty on long keys.")

header("T1-b  can cosine attention focus?  weight on the one matching key (cos=1) when the other n-1 keys are unrelated (cos=0)")
for tau in [1.0, 0.1, 0.01]:
    for n in [3, 100, 1000]:
        best = np.exp(1 / tau) / (np.exp(1 / tau) + (n - 1))     # formula: e^(1/tau) / (e^(1/tau) + n - 1)
        print(f"  tau={tau:5}: n={n:5d} -> max weight {best:.4f}")
print("  -> with tau=1 cosine attention CANNOT be sharp over many tokens; a (learnable) temperature is required.")
print("     That is why Swin V2 uses cos(q,k)/tau with learnable tau, and QK-norm uses a learnable scale.")

header("T1-c  entropy of attention vs d_k for random q,k (64 keys): which similarity stays stable?")
for dk in [8, 64, 512]:
    Q = rng.normal(0, 1, (200, dk)); K = rng.normal(0, 1, (64, dk))
    Qn = Q / np.linalg.norm(Q, axis=1, keepdims=True); Kn = K / np.linalg.norm(K, axis=1, keepdims=True)
    print(f"  d_k={dk:3d}: entropy dot {entropy(softmax(Q @ K.T)):.2f} | scaled {entropy(softmax(Q @ K.T / np.sqrt(dk))):.2f}"
          f" | cosine tau=0.1 {entropy(softmax(Qn @ Kn.T / 0.1)):.2f}   (uniform = {np.log(64):.2f})")

# ---------------------------------------------------------------- T2
header("T2  signal propagation: std of activations after 30 random layers (width 256)")
D = 256
for act in ["relu", "tanh", "sigmoid", "gelu", "silu"]:
    for init_name, std in [("LeCun 1/sqrt(D)", 1 / np.sqrt(D)), ("He sqrt(2/D)", np.sqrt(2 / D))]:
        h = rng.normal(0, 1, (64, D))
        for _ in range(30):
            h = ACTS[act](h @ rng.normal(0, std, (D, D)))
        print(f"  {act:8s} {init_name:16s} -> std after 30 layers = {h.std():.2e}")
print("  -> the activation and the init scale decide whether a deep net's signal dies, holds or blows up.")

# ---------------------------------------------------------------- T3
header("T3  RNN activation swap: ||dh_T/dh_0|| after 40 steps (hidden 32, same weights)")
D, T = 32, 40
W = rng.normal(0, 1.0 / np.sqrt(D), (D, D)); xs = rng.normal(0, 1, (T, D))
for act in ["tanh", "relu", "identity", "sigmoid"]:
    h = np.zeros(D); J = np.eye(D); max_h = 0
    for t in range(T):
        z = W @ h + xs[t]; e = 1e-5
        deriv = (ACTS[act](z + e) - ACTS[act](z - e)) / (2 * e)
        h = ACTS[act](z); J = np.diag(deriv) @ W @ J; max_h = max(max_h, np.abs(h).max())
    print(f"  {act:8s}: gradient norm {np.linalg.norm(J, 2):.2e} | largest |h| seen {max_h:.1f}")

# ---------------------------------------------------------------- T4
header("T4-a  RoPE IS complex multiplication: pair (x0, x1) -> x0 + i x1, rotate by e^{i m theta}")
q = 0.8 + 0.6j; k = 0.6 - 0.8j; theta = 0.3
for m, n in [(2, 0), (7, 5), (9, 4)]:
    score = np.real((q * np.exp(1j * m * theta)) * np.conj(k * np.exp(1j * n * theta)))
    print(f"  m={m}, n={n}: Re(q_m conj(k_n)) = {score:.4f}   == Re(q conj(k) e^(i(m-n)theta)) = {np.real(q*np.conj(k)*np.exp(1j*(m-n)*theta)):.4f}")
print("  -> the score sees only the relative position m-n. Magnitude carries 'what', phase carries 'where'.")

header("T4-b  complex attention score Re(q^H k) vs magnitude |q^H k|")
Qc = rng.normal(0, 1, (4, 8)) + 1j * rng.normal(0, 1, (4, 8)); Kc = rng.normal(0, 1, (6, 8)) + 1j * rng.normal(0, 1, (6, 8))
G = Qc.conj() @ Kc.T / np.sqrt(8)
print("  softmax(Re) row 0:", softmax(G.real)[0])
print("  softmax(|.|) row 0:", softmax(np.abs(G))[0])
print("  -> two different 'similarities' from the same complex vectors; which one is better is an experiment.")

header("T4-c  unitary (complex) RNN: |eigenvalues| = 1 so the hidden-state norm never vanishes or explodes")
D, T = 16, 200
A = rng.normal(0, 1, (D, D)) + 1j * rng.normal(0, 1, (D, D))
U, _ = np.linalg.qr(A)                                    # a random unitary matrix
Wr = rng.normal(0, 1.2 / np.sqrt(D), (D, D))              # a generic real matrix for comparison
h_u = np.ones(D, complex) / 4; h_r = np.ones(D) / 4
for _ in range(T):
    h_u = U @ h_u; h_r = Wr @ h_r
print(f"  |eig(U)| = {np.round(np.abs(np.linalg.eigvals(U))[:4], 4)} ... | ||h|| start 1.0 -> unitary {np.linalg.norm(h_u):.4f}, real {np.linalg.norm(h_r):.2e}")
print("  (Arjovsky et al. 2016 build RNNs on this idea; the nonlinearity and input are omitted here.)")

# ---------------------------------------------------------------- T5
header("T5  linear attention: replace exp(q.k) with phi(q).phi(k) -> can be computed like an RNN")
phi = lambda x: np.where(x > 0, x + 1, np.exp(x))         # elu(x)+1, the feature map in Katharopoulos et al.
Tn, d = 6, 4
Q, K, Vv = rng.normal(0, 1, (Tn, d)), rng.normal(0, 1, (Tn, d)), rng.normal(0, 1, (Tn, d))
Aq = np.tril(phi(Q) @ phi(K).T); out_parallel = (Aq @ Vv) / Aq.sum(1, keepdims=True)
S = np.zeros((d, d)); z = np.zeros(d); out_rnn = []
for t in range(Tn):                                       # the 'RNN' form: a fixed-size state S
    S += np.outer(phi(K[t]), Vv[t]); z += phi(K[t])
    out_rnn.append(phi(Q[t]) @ S / (phi(Q[t]) @ z))
print("  causal linear attention (parallel) == recurrent form with a d x d state:", np.allclose(out_parallel, np.array(out_rnn)))
print("  -> the state S is a FIXED-size memory: this is the bridge between attention and RNNs (linear attention).")
