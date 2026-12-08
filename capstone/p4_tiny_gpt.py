"""P4 reference: a decoder-only Transformer (GPT) in NumPy with a hand-written backward pass.

Task: reverse a sequence of 4 digits. Input  "3 1 4 1 | 1 4 1 3" -> the model must generate the part after '|'.
Run:  py p4_tiny_gpt.py
"""
import numpy as np
from np_layers import ln_fwd, ln_bwd, block_fwd, block_bwd, init_block, cross_entropy, Adam, check_grads

SEP, V, N_DIG = 10, 11, 4
T = 2 * N_DIG                         # input length (the last target token is never fed back)


def make_batch(B, rng):
    a = rng.integers(0, 10, (B, N_DIG))
    seq = np.concatenate([a, np.full((B, 1), SEP), a[:, ::-1]], 1)        # length 9
    x, y = seq[:, :-1], seq[:, 1:]
    mask = np.zeros_like(y, float); mask[:, N_DIG:] = 1                    # only score the reversed half
    return x, y, mask


def init(d, h, L, rng):
    P = {"wte": rng.normal(0, 0.1, (V, d)), "wpe": rng.normal(0, 0.1, (T, d)),
         "lnf_g": np.ones(d), "lnf_b": np.zeros(d), "Wout": rng.normal(0, 1 / np.sqrt(d), (d, V)), "bout": np.zeros(V)}
    for l in range(L):
        for k, v in init_block(d, rng, L).items():
            P[f"b{l}.{k}"] = v
    return P


def block_params(P, l):
    return {k.split(".", 1)[1]: v for k, v in P.items() if k.startswith(f"b{l}.")}


def forward(P, x, h, L):
    Tx = x.shape[1]
    z = P["wte"][x] + P["wpe"][:Tx]
    caches = []
    for l in range(L):
        z, c = block_fwd(z, block_params(P, l), h, causal=True); caches.append(c)
    n, cf = ln_fwd(z, P["lnf_g"], P["lnf_b"])
    return n @ P["Wout"] + P["bout"], (x, caches, n, cf)


def backward(P, dlogits, cache, h, L):
    x, caches, n, cf = cache
    G = {"Wout": n.reshape(-1, n.shape[-1]).T @ dlogits.reshape(-1, V), "bout": dlogits.reshape(-1, V).sum(0)}
    dz, G["lnf_g"], G["lnf_b"] = ln_bwd(dlogits @ P["Wout"].T, cf)
    for l in reversed(range(L)):
        dz, g = block_bwd(dz, caches[l], block_params(P, l))
        G.update({f"b{l}.{k}": v for k, v in g.items()})
    G["wpe"] = np.zeros_like(P["wpe"]); G["wpe"][:x.shape[1]] = dz.sum(0)
    G["wte"] = np.zeros_like(P["wte"]); np.add.at(G["wte"], x, dz)
    return G


def generate(P, prompt, n_new, h, L):
    x = prompt.copy()
    for _ in range(n_new):
        logits, _ = forward(P, x, h, L)
        x = np.concatenate([x, logits[:, -1].argmax(-1)[:, None]], 1)
    return x[:, prompt.shape[1]:]


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    # 1) gradient check on a tiny model
    h, L = 2, 2
    P = init(8, h, L, rng); x, y, m = make_batch(3, rng)
    def loss_only():
        return cross_entropy(forward(P, x, h, L)[0], y, m)[0]
    logits, cache = forward(P, x, h, L); loss, dl = cross_entropy(logits, y, m)
    print(f"gradient check (worst relative error over all parameter groups): {check_grads(loss_only, P, backward(P, dl, cache, h, L)):.1e}")

    # 2) train
    h, L, d = 4, 2, 64
    P = init(d, h, L, rng); opt = Adam(lr=2e-3)
    for step in range(1, 3001):
        x, y, m = make_batch(64, rng)
        logits, cache = forward(P, x, h, L); loss, dl = cross_entropy(logits, y, m)
        opt.step(P, backward(P, dl, cache, h, L))
        if step % 500 == 0:
            xt, _, _ = make_batch(500, np.random.default_rng(123))
            pred = generate(P, xt[:, :N_DIG + 1], N_DIG, h, L)
            acc = np.mean(np.all(pred == xt[:, :N_DIG][:, ::-1], 1))
            print(f"step {step:5d}  train loss {loss:.4f}  exact-reversal accuracy on 500 new sequences {acc:.3f}")
    xt, _, _ = make_batch(3, np.random.default_rng(7))
    for row, out in zip(xt[:, :N_DIG + 1], generate(P, xt[:, :N_DIG + 1], N_DIG, h, L)):
        print("  prompt", row[:N_DIG], "| ->", out)
