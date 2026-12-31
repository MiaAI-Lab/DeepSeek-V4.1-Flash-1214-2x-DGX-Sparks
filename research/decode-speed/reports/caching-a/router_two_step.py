"""Would a two-step router save reads: 8-bit rows for all experts, exact rows only for those that can still make the top 6?

Real gates (compress/s, layers 3, 10, 20, 39), random inputs (no activations exist here). Bound: block-wise Cauchy-Schwarz.
Run: python3 router_two_step.py
"""
import numpy as np

S = __file__.rsplit("/", 3)[0] + "/data/weights/"
rng = np.random.default_rng(3)
for L in (3, 10, 20, 39):
    w = np.fromfile(f"{S}layers.{L}.ffn.gate.weight.bin", np.float16).astype(np.float32).reshape(-1, 5120)
    b = w.reshape(len(w), 40, 128)
    s = np.abs(b).max(2, keepdims=True) / 127
    err = np.sqrt(((np.round(b / s) * s - b) ** 2).sum(2))                       # [experts, 40]
    q = (np.round(b / s) * s).reshape(len(w), -1)
    # inputs with a pull toward a few gate rows, so the winners stand out as real routing would
    x = rng.normal(size=(300, 5120)).astype(np.float32)
    pull = w[rng.integers(0, len(w), (300, 6))].mean(1)
    for name, v in (("random inputs", x), ("inputs leaning to six experts", x + pull / np.linalg.norm(pull, axis=1, keepdims=True) * 25)):
        y = v @ q.T
        bound = np.sqrt((v.reshape(300, 40, 128) ** 2).sum(2)) @ err.T
        lo = np.sort(y - bound, 1)[:, -6][:, None]
        keep = (y + bound >= lo)
        one, three = keep.sum(1).mean(), np.mean([keep[i:i + 3].any(0).sum() for i in range(0, 300, 3)])
        read = len(w) * 5120 + three * 5120                                     # 8-bit form whole, the other 8 bits of the candidates
        print(f"layer {L:2d}, {name:30s}: {one:5.1f} of {len(w)} experts stay possible for a row, {three:5.1f} for a 3-row window -> {read/1e6:.2f} MB against {len(w)*5120*1.5/1e6:.2f} at 12 bits, {len(w)*5120*2/1e6:.2f} today")
