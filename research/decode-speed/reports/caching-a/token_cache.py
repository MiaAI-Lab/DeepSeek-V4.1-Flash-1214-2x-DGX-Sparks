"""How often can a window's layer-0 projections, and the drafter's block-0 ones, come from a table keyed by token id?

Before its attention, layer 0 sees nothing but the token: embedding x4 -> mHC site1 -> norm -> wq_a, wkv, wq_b (block.zig
windowWith, mode .site1). The drafter's block 0 is the same (dspark_emit.zig pass), and its noise rows hold one fixed token.
The launches read their weights when any row of the window misses, so what counts is "every row hits".
Texts: the ones ../compression/measure.py uses. Windows: rows and acceptance drawn from the archived log's shares.
Run: python3 token_cache.py <folder with *.md texts>
"""
import glob
import json
import os
import sys
from collections import Counter, OrderedDict

import numpy as np
from tokenizers import Tokenizer

DSV = __file__.rsplit("/", 3)[0]
BW = 231e9
b = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bytes.json")))
v0 = {k: b["layers"]["0"][k][0] for k in ("fn_attn", "wq_a", "wkv", "wq_b")}
d0 = {k: b["draft"]["0"][k][0] for k in ("fn_attn", "wq_a", "wkv", "wq_b")}
V0, D0 = sum(v0.values()), sum(d0.values())
cfg = json.load(open(f"{DSV}/data/weights/config.json"))["text_config"]
hd = cfg.get("head_dim", 512)
heads = cfg["num_attention_heads"]
# a record: this rank's q (bf16, before rope), one kv row (bf16), pre 4 + post 4 + comb 16 (fp32)
REC = heads // 2 * hd * 2 + hd * 2 + 24 * 4
print(f"layer 0 before its attention: {V0/1e6:.2f} MB a rank = {1e3*V0/BW:.3f} ms; drafter block 0: {D0/1e6:.2f} MB = {1e3*D0/BW:.3f} ms (computed)")
print(f"a record: {heads//2} heads x {hd} q + kv + mHC coefficients = {REC/1e3:.1f} KB a token a rank; whole vocabulary {REC*cfg['vocab_size']/1e9:.2f} GB")

tok = Tokenizer.from_file(f"{DSV}/data/weights/tokenizer.json").compile()
R = sys.argv[1]
sets = {
    "notes written by models": sorted(glob.glob(R + "/*.md")),
    "Zig source": sorted(glob.glob(f"{DSV}/engine/zig/src/families/deepseek_v41/*.zig"))[:150],
}
docs = {k: [np.array(tok.encode(open(f, errors="ignore").read(), add_special_tokens=False).ids) for f in fs] for k, fs in sets.items()}
rng = np.random.default_rng(1)
P_ROWS = ([2, 3, 4], [.33, .41, .26])   # rows of a drafted round (archived log)
P_ACC = 319 / 495                       # W1/1 (requests.csv)


def windows(ds, uni):
    """Rounds over the text: anchor + k drafts, right until the first miss, then tokens drawn from the text's own unigrams."""
    for d in ds:
        i = 0
        while i + 5 < len(d):
            n = int(rng.choice(P_ROWS[0], p=P_ROWS[1]))
            good = 0
            while good < n - 1 and rng.random() < P_ACC:
                good += 1
            row = list(d[i:i + 1 + good]) + list(rng.choice(uni, n - 1 - good))
            yield row
            i += good + 1


class LRU:
    def __init__(self, cap, warm=()):
        self.cap, self.d = cap, OrderedDict((int(t), 1) for t in warm)

    def window(self, row):
        ok = all(int(t) in self.d for t in row)
        a = int(row[0]) in self.d
        for t in row:
            t = int(t)
            self.d[t] = 1
            self.d.move_to_end(t)
        while len(self.d) > self.cap:
            self.d.popitem(last=False)
        return ok, a


names = list(docs)
for name in names:
    ds = docs[name]
    uni = np.concatenate(ds)
    other = Counter(np.concatenate(docs[names[1 - names.index(name)]]).tolist())
    ws = list(windows(ds, uni))
    print(f"\n## {name}: {len(uni):,} tokens, {len(ws):,} windows")
    for cap in (2048, 4096, 8192, 16384):
        rank = [t for t, _ in other.most_common(cap)]
        fixed = set(rank) | set(range(max(0, cap - len(rank))))
        st = np.array([(all(int(t) in fixed for t in w), int(w[0]) in fixed) for w in ws]).mean(0)
        c = LRU(cap)
        lr = np.array([c.window(w) for w in ws]).mean(0)
        c = LRU(cap, warm=rank[::-1])
        lw = np.array([c.window(w) for w in ws]).mean(0)
        low = np.array([(max(w) < cap, w[0] < cap) for w in ws]).mean(0)
        s = lambda x: 1e3 * (x[0] * V0 + x[1] * D0) / BW
        print(f"  {cap:6d} tokens, {cap*REC/1e6:4.0f} MB a table: whole window / anchor hits: lowest ids {100*low[0]:.0f}/{100*low[1]:.0f}%, "
              f"ranked on the other text {100*st[0]:.0f}/{100*st[1]:.0f}%, LRU from empty {100*lr[0]:.0f}/{100*lr[1]:.0f}%, LRU from that ranking {100*lw[0]:.0f}/{100*lw[1]:.0f}%"
              f" -> {s(lr):.3f} / {s(lw):.3f} ms a round of {1e3*(V0+D0)/BW:.3f}")
