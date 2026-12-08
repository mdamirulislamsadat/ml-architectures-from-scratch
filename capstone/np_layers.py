"""Reference NumPy layers with hand-written backward passes (used by P4 tiny GPT and P5 tiny ViT).

Every function is paired: *_fwd returns (output, cache); *_bwd takes (d_output, cache, params) and returns
(d_input, grads). check_grads() at the bottom compares every gradient with finite differences.
Only read this AFTER you have tried writing your own version.
"""
import numpy as np


def softmax(x, axis=-1):
    z = x - x.max(axis=axis, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=axis, keepdims=True)


def flat(t):
    return t.reshape(-1, t.shape[-1])


# ----------------------------------------------------------------- LayerNorm
def ln_fwd(x, g, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    rstd = 1.0 / np.sqrt(x.var(-1, keepdims=True) + eps)
    xh = (x - mu) * rstd
    return xh * g + b, (xh, rstd, g)


def ln_bwd(dy, cache):
    xh, rstd, g = cache
    dg, db = flat(dy * xh).sum(0), flat(dy).sum(0)
    dxh = dy * g
    dx = rstd * (dxh - dxh.mean(-1, keepdims=True) - xh * (dxh * xh).mean(-1, keepdims=True))
    return dx, dg, db


# ----------------------------------------------------------------- multi-head attention
def attn_fwd(x, P, h, causal):
    B, T, d = x.shape; dk = d // h
    q, k, v = np.split(x @ P["Wqkv"] + P["bqkv"], 3, axis=-1)
    heads = lambda t: t.reshape(B, T, h, dk).transpose(0, 2, 1, 3)          # (B, h, T, dk)
    q, k, v = heads(q), heads(k), heads(v)
    S = q @ k.transpose(0, 1, 3, 2) / np.sqrt(dk)
    if causal:
        S = np.where(np.triu(np.ones((T, T), bool), 1), -1e9, S)
    A = softmax(S)
    Oc = (A @ v).transpose(0, 2, 1, 3).reshape(B, T, d)                     # concat heads
    return Oc @ P["Wo"] + P["bo"], (x, q, k, v, A, Oc, h, dk)


def attn_bwd(dy, cache, P):
    x, q, k, v, A, Oc, h, dk = cache
    B, T, d = x.shape
    g = {"Wo": flat(Oc).T @ flat(dy), "bo": flat(dy).sum(0)}
    dO = (dy @ P["Wo"].T).reshape(B, T, h, dk).transpose(0, 2, 1, 3)
    dv = A.transpose(0, 1, 3, 2) @ dO
    dA = dO @ v.transpose(0, 1, 3, 2)
    dS = A * (dA - (dA * A).sum(-1, keepdims=True))                         # softmax backward, row by row
    dq = dS @ k / np.sqrt(dk)
    dk_ = dS.transpose(0, 1, 3, 2) @ q / np.sqrt(dk)
    merge = lambda t: t.transpose(0, 2, 1, 3).reshape(B, T, d)
    dqkv = np.concatenate([merge(dq), merge(dk_), merge(dv)], -1)
    g["Wqkv"], g["bqkv"] = flat(x).T @ flat(dqkv), flat(dqkv).sum(0)
    return dqkv @ P["Wqkv"].T, g


# ----------------------------------------------------------------- Pre-LN Transformer block
def init_block(d, rng, n_layers=1):
    s = 1 / np.sqrt(d)
    return {"ln1_g": np.ones(d), "ln1_b": np.zeros(d), "ln2_g": np.ones(d), "ln2_b": np.zeros(d),
            "Wqkv": rng.normal(0, s, (d, 3 * d)), "bqkv": np.zeros(3 * d),
            "Wo": rng.normal(0, s / np.sqrt(2 * n_layers), (d, d)), "bo": np.zeros(d),
            "W1": rng.normal(0, s, (d, 4 * d)), "b1": np.zeros(4 * d),
            "W2": rng.normal(0, 1 / np.sqrt(4 * d) / np.sqrt(2 * n_layers), (4 * d, d)), "b2": np.zeros(d)}


def block_fwd(x, P, h, causal):
    n1, c1 = ln_fwd(x, P["ln1_g"], P["ln1_b"])
    a, ca = attn_fwd(n1, P, h, causal)
    x2 = x + a                                                              # residual 1
    n2, c2 = ln_fwd(x2, P["ln2_g"], P["ln2_b"])
    f1 = n2 @ P["W1"] + P["b1"]; r = np.maximum(0, f1)
    out = x2 + r @ P["W2"] + P["b2"]                                         # residual 2
    return out, (c1, ca, c2, n2, f1, r)


def block_bwd(dout, cache, P):
    c1, ca, c2, n2, f1, r = cache
    g = {"W2": flat(r).T @ flat(dout), "b2": flat(dout).sum(0)}
    df1 = (dout @ P["W2"].T) * (f1 > 0)
    g["W1"], g["b1"] = flat(n2).T @ flat(df1), flat(df1).sum(0)
    dx2, g["ln2_g"], g["ln2_b"] = ln_bwd(df1 @ P["W1"].T, c2)
    dx2 = dx2 + dout                                                        # gradient through residual 2
    dn1, ga = attn_bwd(dx2, ca, P); g.update(ga)
    dx, g["ln1_g"], g["ln1_b"] = ln_bwd(dn1, c1)
    return dx + dx2, g                                                      # gradient through residual 1


# ----------------------------------------------------------------- loss and optimiser
def cross_entropy(logits, targets, mask=None):
    """Mean cross-entropy over positions where mask == 1. Returns (loss, dlogits)."""
    p = softmax(logits)
    if mask is None:
        mask = np.ones(targets.shape)
    n = mask.sum()
    picked = np.take_along_axis(p, targets[..., None], -1)[..., 0]
    loss = -(np.log(picked + 1e-12) * mask).sum() / n
    d = p.copy()
    np.put_along_axis(d, targets[..., None], np.take_along_axis(d, targets[..., None], -1) - 1, -1)
    return loss, d * (mask / n)[..., None]


class Adam:
    def __init__(self, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps, self.t, self.m, self.v = lr, b1, b2, eps, 0, {}, {}

    def step(self, params, grads):
        """params, grads: dicts of arrays with the same keys (flattened names)."""
        self.t += 1
        for k in params:
            self.m[k] = self.b1 * self.m.get(k, 0) + (1 - self.b1) * grads[k]
            self.v[k] = self.b2 * self.v.get(k, 0) + (1 - self.b2) * grads[k] ** 2
            mh = self.m[k] / (1 - self.b1 ** self.t); vh = self.v[k] / (1 - self.b2 ** self.t)
            params[k] -= self.lr * mh / (np.sqrt(vh) + self.eps)


def check_grads(loss_fn, params, grads, n_checks=6, eps=1e-5, seed=0):
    """Finite-difference check on a few random entries of every parameter. Returns worst relative error."""
    rng = np.random.default_rng(seed); worst = 0.0
    for name, W in params.items():
        for _ in range(min(n_checks, W.size)):
            i = tuple(rng.integers(0, s) for s in W.shape)
            old = W[i]
            W[i] = old + eps; lp = loss_fn()
            W[i] = old - eps; lm = loss_fn()
            W[i] = old
            num = (lp - lm) / (2 * eps); ana = grads[name][i]
            # floor of 1e-5: gradients that are truly ~0 (e.g. the key bias, see exam) don't count as errors
            worst = max(worst, abs(num - ana) / max(1e-5, abs(num) + abs(ana)))
    return worst
