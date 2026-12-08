"""Days 6-7: convolution by loops, output-size formula, pooling, parameter counts, residual gradients.

Run:  py 04_cnn_resnet.py
"""
import numpy as np
from labcore import num_grad, rel_err, header


def out_size(n, k, p, s):
    return (n + 2 * p - k) // s + 1


def conv2d(x, w, b=None, stride=1, pad=0):
    """x: (C_in, H, W), w: (C_out, C_in, K, K). Cross-correlation, like every DL library (no kernel flip)."""
    if pad:
        x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    C_out, C_in, K, _ = w.shape
    Ho, Wo = (x.shape[1] - K) // stride + 1, (x.shape[2] - K) // stride + 1
    y = np.zeros((C_out, Ho, Wo))
    for o in range(C_out):
        for i in range(Ho):
            for j in range(Wo):
                patch = x[:, i * stride:i * stride + K, j * stride:j * stride + K]
                y[o, i, j] = np.sum(patch * w[o]) + (0 if b is None else b[o])
    return y


def maxpool(x, k=2, s=2):
    C, H, W = x.shape
    Ho, Wo = (H - k) // s + 1, (W - k) // s + 1
    return np.array([[[x[c, i*s:i*s+k, j*s:j*s+k].max() for j in range(Wo)] for i in range(Ho)] for c in range(C)])


header("L1-1  output size = floor((N + 2P - K)/S) + 1")
for n, k, p, s in [(5, 3, 0, 1), (32, 5, 2, 1), (7, 3, 0, 2), (224, 7, 3, 2), (112, 3, 1, 2)]:
    print(f"  N={n:3d} K={k} P={p} S={s} -> {out_size(n, k, p, s)}")

header("L1-2  parameters: 10 filters of 5x5 on a 32x32x3 input (P=2, S=1)")
print("  weights 5*5*3*10 =", 5 * 5 * 3 * 10, "+ biases 10 =", 5 * 5 * 3 * 10 + 10, "| output 32x32x10")

header("L1-3  convolution by hand")
X = np.array([[1, 2, 0, 1], [0, 1, 3, 1], [1, 0, 1, 2], [2, 1, 0, 1.]])
K = np.array([[1, 0], [0, -1.]])
Y = conv2d(X[None], K[None, None])[0]
print("input\n", X, "\nkernel\n", K, "\noutput (each = top-left minus bottom-right)\n", Y)
print("2x2 max-pool, stride 2, of the input:\n", maxpool(X[None])[0])

header("L2-4  two 3x3 convs vs one 5x5 conv (64 -> 64 channels, no bias)")
print("  receptive field of two stacked 3x3 = 5x5")
print("  params: two 3x3 =", 2 * 9 * 64 * 64, "| one 5x5 =", 25 * 64 * 64, "| plus an extra nonlinearity in the middle")

header("L2-5  1x1 conv 256 -> 64 channels")
print("  params = 1*1*256*64 + 64 =", 256 * 64 + 64, " (mixes channels, does not look at neighbours)")

header("L2-6  conv backprop: dL/dW is a correlation of the input with dL/dY (checked numerically)")
rng = np.random.default_rng(0)
x = rng.normal(0, 1, (2, 5, 5)); w = rng.normal(0, 1, (3, 2, 3, 3)); G = rng.normal(0, 1, (3, 3, 3))
L = lambda w_: np.sum(conv2d(x, w_) * G)            # a fake loss with dL/dY = G
gW = np.zeros_like(w)
for o in range(3):
    for i in range(3):
        for j in range(3):
            gW[o] += G[o, i, j] * x[:, i:i + 3, j:j + 3]
print("  relative error vs numerical:", f"{rel_err(gW, num_grad(L, w)):.1e}")

header("L2-7  equivariance: shift the input -> the output shifts the same way")
img = np.zeros((1, 8, 8)); img[0, 2, 2] = 1
img_shift = np.roll(img, 3, axis=2)
kern = rng.normal(0, 1, (1, 1, 3, 3))
a, b2 = conv2d(img, kern, pad=1)[0], conv2d(img_shift, kern, pad=1)[0]
print("  conv(shift(x)) == shift(conv(x)):", np.allclose(np.roll(a, 3, axis=1), b2))

header("ResNet thought experiment: 10 scalar layers y = w*x (plain) vs y = x + w*x (residual), w = 0.1")
w_ = 0.1
print("  plain     dy/dx = w^10     =", f"{w_**10:.1e}")
print("  residual  dy/dx = (1+w)^10 =", f"{(1+w_)**10:.4f}", " <- the '+x' path keeps the gradient alive")
rng = np.random.default_rng(1)
D, depth = 64, 50
for name, res in [("plain", False), ("residual", True)]:
    h = rng.normal(0, 1, D); J = np.eye(D)
    for _ in range(depth):
        W = rng.normal(0, 0.5 / np.sqrt(D), (D, D))
        z = W @ h; dz = np.diag((z > 0).astype(float)) @ W
        h = (h + np.maximum(0, z)) if res else np.maximum(0, z)
        J = ((np.eye(D) + dz) if res else dz) @ J
    print(f"  50 ReLU layers, {name:8s}: ||dh_50/dh_0|| = {np.linalg.norm(J, 2):.2e}")
