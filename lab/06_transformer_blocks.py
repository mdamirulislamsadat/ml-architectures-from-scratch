"""Days 10-12: LayerNorm, FFN, residuals, Post-LN vs Pre-LN, encoder block, decoder block with
cross-attention, a decoder-only (GPT-style) forward pass, parameter counts and KV-cache size.

Run:  py 06_transformer_blocks.py
"""
import numpy as np
from labcore import softmax, ACTS, header


def layernorm(x, gamma=1.0, beta=0.0, eps=1e-5):
    mu = x.mean(-1, keepdims=True); var = x.var(-1, keepdims=True)
    return gamma * (x - mu) / np.sqrt(var + eps) + beta


def mha(xq, xkv, P, n_heads, causal=False):
    """Multi-head attention. xq: (Tq, d) gives queries; xkv: (Tk, d) gives keys/values.
    Self-attention: xkv = xq.  Cross-attention: xq = decoder, xkv = encoder output."""
    Tq, d = xq.shape; Tk = xkv.shape[0]; dh = d // n_heads
    Q = (xq @ P["Wq"]).reshape(Tq, n_heads, dh).transpose(1, 0, 2)
    K = (xkv @ P["Wk"]).reshape(Tk, n_heads, dh).transpose(1, 0, 2)
    V = (xkv @ P["Wv"]).reshape(Tk, n_heads, dh).transpose(1, 0, 2)
    S = Q @ K.transpose(0, 2, 1) / np.sqrt(dh)                   # (heads, Tq, Tk)
    if causal:
        S = np.where(np.triu(np.ones((Tq, Tk), bool), 1), -np.inf, S)
    A = softmax(S, -1)
    O = (A @ V).transpose(1, 0, 2).reshape(Tq, d)
    return O @ P["Wo"], A


def ffn(x, P, act="relu"):
    return ACTS[act](x @ P["W1"] + P["b1"]) @ P["W2"] + P["b2"]


def init(d, d_ff, rng):
    s = 1 / np.sqrt(d)
    att = lambda: {k: rng.normal(0, s, (d, d)) for k in ["Wq", "Wk", "Wv", "Wo"]}
    return {"self": att(), "cross": att(),
            "ffn": {"W1": rng.normal(0, s, (d, d_ff)), "b1": np.zeros(d_ff),
                    "W2": rng.normal(0, 1 / np.sqrt(d_ff), (d_ff, d)), "b2": np.zeros(d)}}


def encoder_block(x, P, h, pre_ln=False):
    if pre_ln:                                   # x + Sublayer(LN(x))   (GPT-2, ViT, most modern models)
        x = x + mha(layernorm(x), layernorm(x), P["self"], h)[0]
        return x + ffn(layernorm(x), P["ffn"])
    x = layernorm(x + mha(x, x, P["self"], h)[0])  # LN(x + Sublayer(x))   (original 2017 Transformer)
    return layernorm(x + ffn(x, P["ffn"]))


def decoder_block(y, enc_out, P, h):
    """Original (Post-LN) decoder: masked self-attn -> cross-attn -> FFN."""
    y = layernorm(y + mha(y, y, P["self"], h, causal=True)[0])
    c, A_cross = mha(y, enc_out, P["cross"], h)          # Q from decoder, K and V from encoder
    y = layernorm(y + c)
    return layernorm(y + ffn(y, P["ffn"])), A_cross


header("L1-1  LayerNorm by hand: x = [1, 2, 3, 6]")
x = np.array([1, 2, 3, 6.])
print("  mean =", x.mean(), "| variance =", x.var(), "| std =", round(np.sqrt(x.var()), 4))
print("  LN(x) (gamma=1, beta=0, eps~0) =", layernorm(x, eps=0))

header("L1-2  FFN by hand: x=[1,-1], W1=[[1,2,0],[-1,1,1]], ReLU, W2=[[1,0],[0,1],[1,1]], biases 0")
P = {"W1": np.array([[1, 2, 0], [-1, 1, 1.]]), "b1": np.zeros(3), "W2": np.array([[1, 0], [0, 1], [1, 1.]]), "b2": np.zeros(2)}
x = np.array([1, -1.])
print("  x W1 =", x @ P["W1"], "| ReLU =", np.maximum(0, x @ P["W1"]), "| FFN(x) =", ffn(x, P), "| x + FFN(x) =", x + ffn(x, P))

header("L1-3  cross-attention shapes: decoder 5 tokens, encoder 7 tokens, d = 512, 8 heads")
rng = np.random.default_rng(0)
Pc = init(512, 2048, rng)
o, A = mha(rng.normal(0, 1, (5, 512)), rng.normal(0, 1, (7, 512)), Pc["cross"], 8)
print("  output", o.shape, "| attention weights (heads, decoder, encoder)", A.shape)

header("L2-4  parameter counts (2017 base model: d=512, d_ff=2048)")
d, dff = 512, 2048
attn = 4 * d * d + 4 * d; ff = d * dff + dff + dff * d + d; ln = 2 * d
print("  encoder layer = MHA", attn, "+ FFN", ff, "+ 2 LN", 2 * ln, "=", attn + ff + 2 * ln)
print("  decoder layer = 2 MHA + FFN + 3 LN =", 2 * attn + ff + 3 * ln)
print("  6+6 layers =", 6 * (attn + ff + 2 * ln) + 6 * (2 * attn + ff + 3 * ln),
      "+ shared 37000-token embedding", 37000 * 512, "-> ~",
      round((6 * (attn + ff + 2 * ln) + 6 * (2 * attn + ff + 3 * ln) + 37000 * 512) / 1e6, 1), "M  (paper Table 3: 65M; the small gap is details my count ignores)")

header("L2-5  GPT-2 small parameter count (vocab 50257, context 1024, d 768, 12 layers, tied output)")
V, C, d, L = 50257, 1024, 768, 12
layer = (d * 3 * d + 3 * d) + (d * d + d) + (d * 4 * d + 4 * d) + (4 * d * d + d) + 2 * 2 * d
total = V * d + C * d + L * layer + 2 * d
print("  token emb", V * d, "| pos emb", C * d, "| per layer", layer, "| total", total, f"(~{total/1e6:.0f}M; note: the GPT-2 paper's Table 2 lists 117M for this size)")

header("L2-6  KV cache size for GPT-2 small at 1024 tokens in fp16 (2 bytes)")
kv = 2 * L * C * d * 2
print("  2 (K and V) x layers x tokens x d x bytes =", kv, f"bytes = {kv/2**20:.1f} MiB per sequence")
print("  -> this is the KV-cache memory: it grows linearly with context length.")

header("Run an encoder-decoder and a GPT block (random weights) - shapes only")
rng = np.random.default_rng(1)
d, h = 16, 4
Pe, Pd = init(d, 4 * d, rng), init(d, 4 * d, rng)
src, tgt = rng.normal(0, 1, (6, d)), rng.normal(0, 1, (4, d))
enc = encoder_block(src, Pe, h)
dec, A_cross = decoder_block(tgt, enc, Pd, h)
print("  encoder out", enc.shape, "| decoder out", dec.shape, "| cross-attn weights", A_cross.shape)
gpt_in = rng.normal(0, 1, (4, d))
_, A_self = mha(layernorm(gpt_in), layernorm(gpt_in), Pd["self"], h, causal=True)
print("  GPT (decoder-only) head-0 causal attention (upper triangle must be 0):\n", A_self[0])

header("Thought experiment: Post-LN vs Pre-LN - size of the residual stream through 24 blocks")
for pre in [False, True]:
    z = rng.normal(0, 1, (8, d)); norms = []
    for _ in range(24):
        z = encoder_block(z, init(d, 4 * d, rng), h, pre_ln=pre); norms.append(np.linalg.norm(z, axis=1).mean())
    print(f"  {'Pre-LN ' if pre else 'Post-LN'} mean token norm after blocks 1, 6, 12, 24:", [round(float(norms[i]), 2) for i in [0, 5, 11, 23]])
print("  Post-LN re-normalises after every block (norm stays ~sqrt(d) = 4); Pre-LN lets the stream grow,")
print("  but its identity path x + ... never passes through LN. Xiong et al. (2020) show Pre-LN gradients are")
print("  well-behaved at initialization, so the learning-rate warm-up that Post-LN needs can be removed.")
