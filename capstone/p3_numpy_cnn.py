"""P3 reference: a CNN in NumPy (conv via im2col -> ReLU -> 2x2 max-pool -> fully connected -> softmax),
trained on 12x12 'bars' images (horizontal / vertical / diagonal line). Run:  py p3_numpy_cnn.py
"""
import numpy as np
from np_layers import cross_entropy, check_grads
from datasets import bars


def im2col(x, K, pad):
    B, Cin, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    Ho, Wo = H + 2 * pad - K + 1, W + 2 * pad - K + 1
    cols = np.empty((B, Cin, K, K, Ho, Wo))
    for i in range(K):
        for j in range(K):
            cols[:, :, i, j] = xp[:, :, i:i + Ho, j:j + Wo]
    return cols.reshape(B, Cin * K * K, Ho * Wo), (Ho, Wo)


def col2im(dcols, xshape, K, pad):
    B, Cin, H, W = xshape
    Ho, Wo = H + 2 * pad - K + 1, W + 2 * pad - K + 1
    dcols = dcols.reshape(B, Cin, K, K, Ho, Wo)
    dxp = np.zeros((B, Cin, H + 2 * pad, W + 2 * pad))
    for i in range(K):
        for j in range(K):
            dxp[:, :, i:i + Ho, j:j + Wo] += dcols[:, :, i, j]       # overlapping patches ADD their gradients
    return dxp[:, :, pad:pad + H, pad:pad + W]


def forward(P, X):
    F, K = P["Wc"].shape[0], P["Wc"].shape[-1]
    cols, (Ho, Wo) = im2col(X, K, 1)
    conv = (P["Wc"].reshape(F, -1) @ cols).reshape(X.shape[0], F, Ho, Wo) + P["bc"][None, :, None, None]
    r = np.maximum(0, conv)
    B = X.shape[0]
    blocks = r.reshape(B, F, Ho // 2, 2, Wo // 2, 2)
    pool = blocks.max(axis=(3, 5))
    flat = pool.reshape(B, -1)
    return flat @ P["Wf"] + P["bf"], (X, cols, conv, blocks, pool, flat)


def backward(P, dlog, cache):
    X, cols, conv, blocks, pool, flat = cache
    G = {"Wf": flat.T @ dlog, "bf": dlog.sum(0)}
    dpool = (dlog @ P["Wf"].T).reshape(pool.shape)
    winner = (blocks == pool[:, :, :, None, :, None])                 # max-pool routes the gradient to the max
    dr = (winner * dpool[:, :, :, None, :, None]).reshape(conv.shape)
    dconv = dr * (conv > 0)
    B, F = dconv.shape[:2]
    dflat = dconv.reshape(B, F, -1)
    G["Wc"] = np.einsum("bfp,bcp->fc", dflat, cols).reshape(P["Wc"].shape)
    G["bc"] = dconv.sum(axis=(0, 2, 3))
    G["_dX"] = col2im(np.einsum("fc,bfp->bcp", P["Wc"].reshape(F, -1), dflat), X.shape, P["Wc"].shape[-1], 1)
    return G


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    F = 8
    P = {"Wc": rng.normal(0, np.sqrt(2 / 9), (F, 1, 3, 3)), "bc": np.zeros(F),
         "Wf": rng.normal(0, np.sqrt(2 / (F * 36)), (F * 36, 3)), "bf": np.zeros(3)}
    X, y = bars(4, seed=1)
    lo = lambda: cross_entropy(forward(P, X)[0], y)[0]
    lg, c = forward(P, X); _, dl = cross_entropy(lg, y); G = backward(P, dl, c)
    print(f"gradient check on weights (worst relative error): {check_grads(lo, P, G):.1e}")
    Xc = X.copy()
    lo_x = lambda: cross_entropy(forward(P, Xc)[0], y)[0]
    print(f"gradient check on the INPUT image (tests col2im): {check_grads(lo_x, {'x': Xc}, {'x': G['_dX']}):.1e}")

    Xtr, ytr = bars(3000, seed=2); Xte, yte = bars(600, seed=3)
    vel = {k: np.zeros_like(v) for k, v in P.items()}
    for step in range(1, 801):
        i = rng.integers(0, len(Xtr), 32)
        lg, c = forward(P, Xtr[i]); loss, dl = cross_entropy(lg, ytr[i]); G = backward(P, dl, c)
        for k in P:                                                     # SGD with momentum
            vel[k] = 0.9 * vel[k] - 0.02 * G[k]; P[k] += vel[k]
        if step % 200 == 0:
            print(f"step {step:4d}  train loss {loss:.4f}  test accuracy {np.mean(forward(P, Xte)[0].argmax(1) == yte):.3f}")
    print("first-layer filters (look for line detectors):\n", P["Wc"][:4, 0].round(2))
