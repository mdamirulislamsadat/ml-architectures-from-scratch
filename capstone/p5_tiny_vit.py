"""P5 reference: a Vision Transformer in NumPy (patchify -> linear embed -> [class] token -> position
embeddings -> Pre-LN encoder blocks -> head on [class]), trained on 12x12 'bars' images (3 classes).
Run:  py p5_tiny_vit.py
"""
import numpy as np
from np_layers import ln_fwd, ln_bwd, block_fwd, block_bwd, init_block, cross_entropy, Adam, check_grads
from datasets import bars

P_SZ, IMG, C = 4, 12, 3
N = (IMG // P_SZ) ** 2                                       # 9 patches


def patchify(X):                                             # (B,1,12,12) -> (B, 9, 16)
    B = X.shape[0]
    return X.reshape(B, IMG // P_SZ, P_SZ, IMG // P_SZ, P_SZ).transpose(0, 1, 3, 2, 4).reshape(B, N, P_SZ * P_SZ)


def init(d, L, rng):
    P = {"Wp": rng.normal(0, 1 / np.sqrt(P_SZ * P_SZ), (P_SZ * P_SZ, d)), "bp": np.zeros(d),
         "cls": rng.normal(0, 0.02, d), "pos": rng.normal(0, 0.02, (N + 1, d)),
         "lnf_g": np.ones(d), "lnf_b": np.zeros(d), "Wh": rng.normal(0, 1 / np.sqrt(d), (d, C)), "bh": np.zeros(C)}
    for l in range(L):
        P.update({f"b{l}.{k}": v for k, v in init_block(d, rng, L).items()})
    return P


bp = lambda P, l: {k.split(".", 1)[1]: v for k, v in P.items() if k.startswith(f"b{l}.")}


def forward(P, X, h, L):
    pt = patchify(X); B = pt.shape[0]
    z = np.concatenate([np.broadcast_to(P["cls"], (B, 1, P["cls"].size)), pt @ P["Wp"] + P["bp"]], 1) + P["pos"]
    caches = []
    for l in range(L):
        z, c = block_fwd(z, bp(P, l), h, causal=False); caches.append(c)   # encoder: no mask
    n, cf = ln_fwd(z[:, 0], P["lnf_g"], P["lnf_b"])                        # read out the [class] token
    return n @ P["Wh"] + P["bh"], (pt, caches, n, cf, z.shape)


def backward(P, dlog, cache, h, L):
    pt, caches, n, cf, zshape = cache
    G = {"Wh": n.T @ dlog, "bh": dlog.sum(0)}
    dn, G["lnf_g"], G["lnf_b"] = ln_bwd(dlog @ P["Wh"].T, cf)
    dz = np.zeros(zshape); dz[:, 0] = dn
    for l in reversed(range(L)):
        dz, g = block_bwd(dz, caches[l], bp(P, l)); G.update({f"b{l}.{k}": v for k, v in g.items()})
    G["pos"] = dz.sum(0); G["cls"] = dz[:, 0].sum(0)
    dpt = dz[:, 1:]
    G["Wp"] = pt.reshape(-1, pt.shape[-1]).T @ dpt.reshape(-1, dpt.shape[-1]); G["bp"] = dpt.reshape(-1, dpt.shape[-1]).sum(0)
    return G


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    h, L = 2, 1
    P = init(8, L, rng); X, y = bars(4, seed=1)
    lo = lambda: cross_entropy(forward(P, X, h, L)[0], y)[0]
    lg, c = forward(P, X, h, L); _, dl = cross_entropy(lg, y)
    print(f"gradient check (worst relative error): {check_grads(lo, P, backward(P, dl, c, h, L)):.1e}")

    h, L, d = 4, 2, 32
    P = init(d, L, rng); opt = Adam(lr=2e-3)
    Xtr, ytr = bars(3000, seed=2); Xte, yte = bars(600, seed=3)
    for step in range(1, 1501):
        i = rng.integers(0, len(Xtr), 64)
        lg, c = forward(P, Xtr[i], h, L); loss, dl = cross_entropy(lg, ytr[i])
        opt.step(P, backward(P, dl, c, h, L))
        if step % 300 == 0:
            acc = np.mean(forward(P, Xte, h, L)[0].argmax(1) == yte)
            print(f"step {step:5d}  train loss {loss:.4f}  test accuracy {acc:.3f}")
