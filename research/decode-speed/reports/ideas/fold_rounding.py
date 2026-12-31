"""Direction error of a 512-wide row when the matrix, or matrix and input, are rounded to E4M3 as engram_fp8.cuh does."""
import numpy as np
def e4m3(x):
    s = np.abs(x).max(axis=1, keepdims=True) / 448.0
    y = x / s; a = np.abs(y); e = np.floor(np.log2(np.maximum(a, 2.0**-6))); q = 2.0 ** (e - 3)
    return np.sign(y) * np.minimum(np.round(a / q) * q, 448) * s
rng = np.random.default_rng(753); K, H = 15360, 512
W = rng.standard_normal((H, K)).astype(np.float32); X = rng.standard_normal((32, K)).astype(np.float32)
def unit(y): return y / np.linalg.norm(y, axis=1, keepdims=True)
y = unit(X @ W.T)
for name, a, w in (("matrix", X, e4m3(W)), ("matrix and input", e4m3(X), e4m3(W))):
    d = np.linalg.norm(unit(a @ w.T) - y, axis=1); print(name, "mean %.4f worst %.4f" % (d.mean(), d.max()))
