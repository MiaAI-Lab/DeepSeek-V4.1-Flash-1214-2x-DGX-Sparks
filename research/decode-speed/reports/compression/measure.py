"""Can decode read fewer bytes per round by packing weights losslessly, or by reusing results that depend on tokens only?

CPU only. s/ holds slices of the served checkpoint; the texts are this repository's model-written notes and Zig sources.
"""
import glob
import json
import lzma
import os
import sys
from collections import Counter, OrderedDict
import numpy as np

BUS = 230.9e9  # bytes/s, the two-kernel probe of 23 December (synthetic)
S = __file__.rsplit("/", 3)[0] + "/data/weights"


def raw(name, t):
    return np.fromfile(os.path.join(S, name + ".bin"), t)


def ent(x):
    c = np.unique(x, return_counts=True)[1] / x.size
    return float(-(c * np.log2(c)).sum())


def bf16(x):  # round to nearest even, as the loader does
    u = x.astype(np.float32).view(np.uint32)
    r = u + 0x7FFF + ((u >> 16) & 1)
    return (r >> 16).astype(np.uint16), int((u & 0xFFFF != 0).sum())


print("## 1. weights already in EXL3: is anything left to squeeze?")
for f in sorted(glob.glob(S + "/*.trellis.bin")):
    b = np.fromfile(f, np.uint8)
    x = len(lzma.compress(b[:4 << 20].tobytes(), preset=6)) / min(b.size, 4 << 20)
    print(f"  {os.path.basename(f)[:-4]:45s} {ent(b):.4f} of 8 bits a byte, xz to {100 * x:.1f}%")

print("## 2. 16-bit weights: bits a value really needs")
for f in sorted(glob.glob(S + "/*gate.weight.bin")) + sorted(glob.glob(S + "/*hc_*_fn.bin")) + sorted(glob.glob(S + "/*engram*.bin")):
    n = os.path.basename(f)[:-4]
    v = np.fromfile(f, np.float32 if "hc_" in n else np.float16)
    q, lost = bf16(v)
    q = q[: q.size // 256 * 256]
    ex, man = (q >> 7) & 255, q & 127
    line = f"  {n:32s} entropy {ent(q):5.2f} bits, rounded by the loader {100 * lost / v.size:4.1f}%, low mantissa bits zero {[round(100 * float((man & ((1 << k) - 1) == 0).mean()), 1) for k in (1, 4)]}"
    b = ex.reshape(-1, 128).astype(int)
    top = b.max(1, keepdims=True)
    for bits, codes in ((12, 16), (11, 8)):  # sign + 7 mantissa bits + a field; field 0 is the exact zero
        out = (b < top - (codes - 2)) & (q.reshape(-1, 128) & 0x7FFF != 0)
        line += f" | {bits} bits: {100 * out.mean():.3f}% of values outside, {100 * out.any(1).mean():.1f}% of 128-blocks"
    print(line)

print("## 3. results that depend on tokens only: how often do they repeat?")
from tokenizers import Tokenizer  # noqa: E402

tok = Tokenizer.from_file(S + "/tokenizer.json").compile()
R = sys.argv[1]
sets = {
    "notes written by models": sorted(glob.glob(R + "/*.md")),
    "Zig source": sorted(glob.glob(__file__.rsplit("/", 3)[0] + "/engine/zig/src/families/deepseek_v41/*.zig"))[:150],
}


class LRU:
    def __init__(self, cap):
        self.cap, self.d = cap, OrderedDict()

    def hit(self, k):
        ok = k in self.d
        self.d[k] = 1
        self.d.move_to_end(k)
        if len(self.d) > self.cap:
            self.d.popitem(last=False)
        return ok


mix = {2: .33, 3: .41, 4: .26}  # rows of a drafted round (archived log)
for name, files in sets.items():
    docs = [tok.encode(open(f, errors="ignore").read(), add_special_tokens=False).ids for f in files]
    total = sum(map(len, docs))
    print(f"  {name}: {len(docs)} files, {total:,} tokens")
    for cap in (10_000, 100_000):  # 51 KB an entry on each Spark: 0.5 and 5 GB
        saved = {}
        for order in (2, 3, 4):
            c, hits = LRU(cap), []
            for d in docs:
                hits += [c.hit(tuple(d[max(0, i - order + 1): i + 1])) for i in range(len(d))]
            h = np.array(hits)
            win = {r: float(np.lib.stride_tricks.sliding_window_view(h, r).all(1).mean()) for r in mix}
            saved[order] = (float(h.mean()), sum(mix[r] * win[r] for r in mix))
        # Engram: K is cut in thirds by group size, a third is skipped only when every row of the window has it
        part = sum(saved[o][1] for o in (2, 3, 4)) / 3
        print(f"    {cap:7,} entries: " + ", ".join(f"{o}-token groups seen {100 * saved[o][0]:.0f}% (whole window {100 * saved[o][1]:.0f}%)" for o in saved)
              + f" -> Engram reads -{100 * part:.0f}% = {part * 157.3e6 / BUS * 1e3:.2f} ms after X8")
    uni = Counter(t for d in docs for t in d)
    for n in (2048, 4096, 8192):
        print(f"    the {n} commonest tokens cover {100 * sum(c for _, c in uni.most_common(n)) / total:.1f}% (best case: ranked on this text)")

print("## 4. what each could take off a round (MB a rank, ms at the probe's rate)")
for n, mb in (("router and mHC, 16 to 12 bits", (157.3 + 78.6) / 4), ("router and mHC, 16 to 11 bits", (157.3 + 78.6) * 5 / 16),
              ("X8, for scale (measured 0.87 ms)", 157.3), ("one more expert on each layer, for scale", 256.6)):
    print(f"  {n:42s} {mb:6.1f} MB {mb * 1e6 / BUS * 1e3:5.2f} ms")
