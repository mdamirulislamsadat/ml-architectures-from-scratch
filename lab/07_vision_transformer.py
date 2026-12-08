"""Day 13: Vision Transformer - patchify, patch embedding (= a strided conv), [class] token,
learnable 1D position embeddings, Pre-LN encoder, parameter count of ViT-B/16.

Run:  py 07_vision_transformer.py
"""
import importlib
import numpy as np
from labcore import header

import contextlib, io
with contextlib.redirect_stdout(io.StringIO()):            # reuse earlier files without re-printing them
    T = importlib.import_module("06_transformer_blocks")  # mha / ffn / layernorm / init
    C4 = importlib.import_module("04_cnn_resnet")         # conv2d


def patchify(img, P):
    """img: (H, W, C) -> (N, P*P*C), patches in row-major order (left->right, top->bottom)."""
    H, W, C = img.shape
    x = img.reshape(H // P, P, W // P, P, C).transpose(0, 2, 1, 3, 4)
    return x.reshape(-1, P * P * C)


header("L1-1  how many tokens?")
for (H, P, C) in [(224, 16, 3), (32, 4, 3), (224, 8, 3), (384, 16, 3)]:
    N = (H // P) ** 2
    print(f"  {H}x{H}x{C}, patch {P}: N = {N} patches, each a vector of {P*P*C} numbers, sequence length with [class] = {N+1}")

header("L2-2  patchify a 4x4 one-channel image into 2x2 patches by hand")
img = np.arange(1, 17, dtype=float).reshape(4, 4, 1)
print("  image\n", img[:, :, 0], "\n  patches (one per row)\n", patchify(img, 2))

header("L2-3  patch embedding = convolution with kernel P and stride P (checked)")
rng = np.random.default_rng(0)
P, C, D = 4, 3, 8
im = rng.normal(0, 1, (16, 16, C)); E = rng.normal(0, 1, (P * P * C, D))
tok_linear = patchify(im, P) @ E
w_conv = E.T.reshape(D, P, P, C).transpose(0, 3, 1, 2)                # (C_out, C_in, K, K)
tok_conv = C4.conv2d(im.transpose(2, 0, 1), w_conv, stride=P).reshape(D, -1).T
print("  linear(patches) == conv(stride=P):", np.allclose(tok_linear, tok_conv))

header("L2-4  attention cost grows with N^2")
for P in [16, 8]:
    n = (224 // P) ** 2 + 1
    print(f"  224 image, patch {P:2d}: {n} tokens -> {n*n:,} attention scores per head per layer")

header("L2-5  ViT-B/16 parameter count (12 layers, D=768, MLP 3072, 12 heads, 1000 classes)")
D, L, M, Np, classes = 768, 12, 3072, 196, 1000
patch = 16 * 16 * 3 * D + D
layer = (4 * D * D + 4 * D) + (D * M + M + M * D + D) + 2 * 2 * D
total = patch + D + (Np + 1) * D + L * layer + 2 * D + D * classes + classes
print("  patch-embed", patch, "| cls", D, "| pos", (Np + 1) * D, "| per layer", layer, "| head", D * classes + classes)
print(f"  total = {total:,}  (paper Table 1: 86M)")

header("Forward pass of a tiny ViT (random weights): 32x32x3 image, patch 8, D=32, 2 layers")
rng = np.random.default_rng(1)
img = rng.normal(0, 1, (32, 32, 3)); P, D, h = 8, 32, 4
x = patchify(img, P) @ rng.normal(0, 0.05, (P * P * 3, D))            # (16, 32) patch tokens
cls = rng.normal(0, 0.02, (1, D)); pos = rng.normal(0, 0.02, (17, D))  # learnable in a real model
z = np.concatenate([cls, x], 0) + pos                                 # (17, 32)
for _ in range(2):
    z = T.encoder_block(z, T.init(D, 4 * D, rng), h, pre_ln=True)     # ViT uses LN before each sublayer
logits = T.layernorm(z[0]) @ rng.normal(0, 0.1, (D, 10))              # classify from the [class] token only
print("  tokens", z.shape, "| logits from [class] token", logits.shape)

header("Thought experiment: shuffle the patches and drop position embeddings")
x_sh = x[rng.permutation(16)]
print("  Without pos-emb, the [class] output is identical for the shuffled image ->",
      "the model would see a jigsaw as the same picture.")
z1 = np.concatenate([cls, x], 0); z2 = np.concatenate([cls, x_sh], 0)
Pb = T.init(D, 4 * D, rng)
print("  check:", np.allclose(T.encoder_block(z1, Pb, h, True)[0], T.encoder_block(z2, Pb, h, True)[0]))
