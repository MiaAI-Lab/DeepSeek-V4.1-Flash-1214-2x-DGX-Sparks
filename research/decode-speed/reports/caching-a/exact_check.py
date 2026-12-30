"""Bit checks behind the exactness claims, on real slices where there are any (compress/s) and random inputs.

1. mHC: the 24 mixing outputs are 24 separate chains (mhc_cuda.cu chains(), finish()): one rank can own whole outputs.
   Cutting the inputs between ranks (by stream) instead changes the order of additions.
2. A fused projection may give away whole 128-column blocks, but the K split (sk) picked for the smaller group must stay the
   old one (block.zig fusedEx picks sk from the group's block count): another sk is another order of additions.
3. main_proj -> main_norm -> wkv -> kv_norm equals one matrix and one norm, up to rounding (it only feeds the drafter);
   what 8-bit storage of that matrix adds, beside what the 4-bit main_proj already costs. Random matrices at quarter size.
Run: python3 exact_check.py
"""
import numpy as np

S = __file__.rsplit("/", 3)[0] + "/data/weights/"
rng = np.random.default_rng(7)


def bf16(x):
    u = np.asarray(x, np.float32).view(np.uint32)
    r = ((u.astype(np.uint64) + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint32) << 16
    return r.view(np.float32)


def fma_chain(w, x, acc):
    """acc = fma(x_k, w_k, acc) over the last axis, one rounding a step (exact product of two bf16 in double, then fp32)."""
    for k in range(w.shape[-1]):
        acc = np.float32(np.float64(x[..., k]) * np.float64(w[..., k]) + np.float64(acc))
    return acc


print("## 1. mHC mixing, layers 0, 20, 39, both sites, 8 rows of random bf16 streams")
R, D, NB = 8, 5120, 40
tot = diff_out = diff_str = 0
for L in (0, 20, 39):
    for site in ("attn", "ffn"):
        fn = bf16(np.fromfile(f"{S}layers.{L}.hc_{site}_fn.bin", np.float32)).reshape(24, 4, NB, D // NB)
        x = bf16(rng.normal(size=(R, 4, NB, D // NB)) * np.exp(rng.normal(size=(R, 4, 1, 1)))).astype(np.float32)
        whole = np.empty((24, R), np.float32)
        parts = np.empty((24, R, 4, NB), np.float32)
        for o in range(24):
            parts[o] = fma_chain(np.broadcast_to(fn[o][None], x.shape), x, np.zeros((R, 4, NB), np.float32))
        for o in range(24):                                      # one rank: all 160 partials in order
            a = np.zeros(R, np.float32)
            for e in range(160):
                a = a + parts[o][:, e // NB, e % NB]
            whole[o] = a
        halves = []
        for own in (range(8, 24), range(0, 8)):                  # rank 0: comb's 16 outputs, rank 1: pre and post
            for o in own:
                a = np.zeros(R, np.float32)
                p = fma_chain(np.broadcast_to(fn[o][None], x.shape), x, np.zeros((R, 4, NB), np.float32))
                for e in range(160):
                    a = a + p[:, e // NB, e % NB]
                halves.append((o, a))
        for o, a in halves:
            diff_out += int((a.view(np.uint32) != whole[o].view(np.uint32)).sum())
        for o in range(24):                                      # the rejected cut: streams 0-1 on rank 0, 2-3 on rank 1
            a, b = np.zeros(R, np.float32), np.zeros(R, np.float32)
            for e in range(80):
                a = a + parts[o][:, e // NB, e % NB]
                b = b + parts[o][:, 2 + e // NB, e % NB]
            diff_str += int(((a + b).view(np.uint32) != whole[o].view(np.uint32)).sum())
        tot += 24 * R
print(f"  {tot} sums: owned by output {diff_out} differ, cut by stream {diff_str} differ ({100 * diff_str / tot:.0f}%)")

print("## 2. K split of a projection: sk = 2 against sk = 4, real router weights as the matrix")
w = np.fromfile(S + "layers.20.ffn.gate.weight.bin", np.float16).astype(np.float32).reshape(-1, 5120)[:256]
ROWS = 512
x = bf16(rng.normal(size=(ROWS, 5120)))


def split(sk, warps=8):
    n = 5120 // (sk * warps)
    out = np.zeros((ROWS, w.shape[0]), np.float32)
    for s in range(sk):
        z = np.zeros_like(out)
        for q in range(warps):
            i = (s * warps + q) * n
            z = z + fma_chain(w[None, :, i:i + n], x[:, None, i:i + n], np.zeros((ROWS, w.shape[0]), np.float32))
        out = out + z
    return out


a, b = split(2), split(4)
flips = int((bf16(a) != bf16(b)).sum())
print(f"  {a.size:,} outputs: {100 * (a != b).mean():.0f}% of the fp32 sums differ, {flips} after bf16 rounding ({flips / a.size:.1e} an output);"
      f" a round makes about {40 * 3 * 1792 / 1e3:.0f}K q_a and kv outputs at 3 rows -> {flips / a.size * 40 * 3 * 1792:.0f} changed values a round: pin the old sk")

print("## 3. one matrix for main_proj and a drafter wkv")
d, K, N = 1280, 3840, 128                                        # a quarter of 5120, 15360, 512
M = rng.normal(size=(d, K)).astype(np.float32) / K**0.5
mn = np.exp(0.3 * rng.normal(size=d)).astype(np.float32)
W = rng.normal(size=(N, d)).astype(np.float32) / d**0.5
kn = np.exp(0.3 * rng.normal(size=N)).astype(np.float32)
taps = bf16(rng.normal(size=(64, K)))
rms = lambda v, g: v / np.sqrt((v.astype(np.float64) ** 2).mean(1, keepdims=True)).astype(np.float32) * g


def noisy(m, bits):
    """A stand-in for a rate-bits trellis code: Gaussian noise at 2^-(bits - 0.15) of the weights' size (a guess for EXL3)."""
    return m + rng.normal(size=m.shape).astype(np.float32) * m.std() * 2.0 ** -(bits - 0.15)


def e4m3(m, block=32):
    out = np.empty_like(m)
    for i in range(0, m.shape[0], block):
        for j in range(0, m.shape[1], block):
            b = m[i:i + block, j:j + block]
            s = 2.0 ** np.ceil(np.log2(np.abs(b).max() / 448))
            v = np.abs(b / s)
            e = np.floor(np.log2(np.maximum(v, 2.0**-6)))
            q = np.round(v / 2.0 ** (e - 3)) * 2.0 ** (e - 3)
            out[i:i + block, j:j + block] = np.sign(b) * q * s
    return out


def chain(M_, W_, lossy=True):
    f = bf16 if lossy else (lambda v: v)
    return f(rms(f(f(rms(f(taps @ M_.T), mn)) @ W_.T), kn))


ref = chain(M, W, False)
err = lambda y: float(np.sqrt(((y - ref) ** 2).mean() / (ref**2).mean()))
C = (W * mn) @ M
M4, W4 = noisy(M, 4), noisy(W, 4)
one = lambda c: rms(taps @ c.T, kn)
print(f"  relative error of the ring rows against exact arithmetic on the unquantized weights:")
print(f"    the chain as served, bf16 between steps, weights unquantized      {err(chain(M, W)):.4f}")
print(f"    one matrix, no quantization                                       {err(one(C)):.4f}")
print(f"    the chain with 4-bit main_proj and wkv (today, noise model)       {err(chain(M4, W4)):.4f}")
print(f"    one matrix from the 4-bit weights, stored as FP8 (32x32 scales)   {err(one(e4m3((W4 * mn) @ M4))):.4f}")
print(f"    one matrix from the release weights, stored as FP8                {err(one(e4m3(C))):.4f}")
full = 3 * 512 * 15360
print(f"  bytes a rank: today main_proj 39.3 + 3 wkv 3.9 = 43.3 MB; one matrix {full / 1e6:.1f} MB in FP8 -> {43.25 - full * (1 + 1 / 1024) / 1e6:.1f} MB less = {1e3 * (43.25e6 - full) / 231e9:.3f} ms;"
      f" 4 bits {full / 2e6:.1f} MB -> {43.25 - full / 2e6:.1f} MB = {1e3 * (43.25e6 - full / 2) / 231e9:.3f} ms")
