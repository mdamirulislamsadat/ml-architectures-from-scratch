"""P2 reference: a character-level vanilla RNN in NumPy (truncated BPTT, gradient clipping, Adagrad),
trained on this repo's own source code. Same design as Karpathy's min-char-rnn, written from scratch.
Run:  py p2_char_rnn.py            (about 1 minute on a laptop CPU)
"""
import sys
import numpy as np
from datasets import text

sys.stdout.reconfigure(encoding="utf-8")

data = text()
chars = sorted(set(data)); V = len(chars)
stoi = {c: i for i, c in enumerate(chars)}; itos = {i: c for c, i in stoi.items()}
H, SEQ, LR = 128, 32, 0.1
rng = np.random.default_rng(0)
P = {"Wxh": rng.normal(0, 0.01, (H, V)), "Whh": rng.normal(0, 0.01, (H, H)), "bh": np.zeros(H),
     "Why": rng.normal(0, 0.01, (V, H)), "by": np.zeros(V)}


def loss_and_grads(inputs, targets, hprev):
    xs, hs, ps = {}, {-1: hprev}, {}
    loss = 0.0
    for t, ix in enumerate(inputs):                                   # forward through time
        xs[t] = np.zeros(V); xs[t][ix] = 1
        hs[t] = np.tanh(P["Wxh"] @ xs[t] + P["Whh"] @ hs[t - 1] + P["bh"])
        z = P["Why"] @ hs[t] + P["by"]; e = np.exp(z - z.max()); ps[t] = e / e.sum()
        loss -= np.log(ps[t][targets[t]])
    G = {k: np.zeros_like(v) for k, v in P.items()}; dh_next = np.zeros(H)
    for t in reversed(range(len(inputs))):                            # backward through time (BPTT)
        dy = ps[t].copy(); dy[targets[t]] -= 1                         # softmax + CE gradient = p - y
        G["Why"] += np.outer(dy, hs[t]); G["by"] += dy
        dh = P["Why"].T @ dy + dh_next                                 # from the output AND from the future
        dz = (1 - hs[t] ** 2) * dh
        G["bh"] += dz; G["Wxh"] += np.outer(dz, xs[t]); G["Whh"] += np.outer(dz, hs[t - 1])
        dh_next = P["Whh"].T @ dz
    return loss, G, hs[len(inputs) - 1]


def sample(h, seed_ix, n, temperature=0.8):
    x = np.zeros(V); x[seed_ix] = 1; out = []
    for _ in range(n):
        h = np.tanh(P["Wxh"] @ x + P["Whh"] @ h + P["bh"])
        z = (P["Why"] @ h + P["by"]) / temperature; p = np.exp(z - z.max()); p /= p.sum()
        ix = rng.choice(V, p=p); x = np.zeros(V); x[ix] = 1; out.append(itos[ix])
    return "".join(out)


if __name__ == "__main__":
    print(f"training text: {len(data):,} characters, vocabulary {V}")
    # gradient check on one short window (before training)
    inp = [stoi[c] for c in data[:10]]; tgt = [stoi[c] for c in data[1:11]]
    _, G, _ = loss_and_grads(inp, tgt, np.zeros(H)); worst = 0.0
    for k in ["Whh", "Wxh", "Why", "bh"]:
        for _ in range(5):
            i = tuple(rng.integers(0, s) for s in P[k].shape); old = P[k][i]
            P[k][i] = old + 1e-5; a = loss_and_grads(inp, tgt, np.zeros(H))[0]
            P[k][i] = old - 1e-5; b = loss_and_grads(inp, tgt, np.zeros(H))[0]; P[k][i] = old
            worst = max(worst, abs((a - b) / 2e-5 - G[k][i]) / max(1e-5, abs((a - b) / 2e-5) + abs(G[k][i])))
    print(f"gradient check (worst relative error): {worst:.1e}")

    mem = {k: np.zeros_like(v) for k, v in P.items()}
    smooth = -np.log(1 / V) * SEQ; pos = 0; h = np.zeros(H)
    for it in range(1, 20001):
        if pos + SEQ + 1 >= len(data):
            pos, h = 0, np.zeros(H)
        inp = [stoi[c] for c in data[pos:pos + SEQ]]; tgt = [stoi[c] for c in data[pos + 1:pos + SEQ + 1]]
        loss, G, h = loss_and_grads(inp, tgt, h)
        for k in P:
            np.clip(G[k], -5, 5, out=G[k])                             # gradient clipping (exploding gradients)
            mem[k] += G[k] ** 2; P[k] -= LR * G[k] / np.sqrt(mem[k] + 1e-8)   # Adagrad
        smooth = 0.999 * smooth + 0.001 * loss; pos += SEQ
        if it % 5000 == 0:
            print(f"iter {it}: smoothed loss per char {smooth / SEQ:.3f}  (uniform guessing = {np.log(V):.3f})")
    print("sample:\n" + sample(np.zeros(H), stoi["#"], 300))
