"""What a layout costs: ms a round for one writer, from bytes read a rank, exchanges, and what the bus can prefetch meanwhile.

A layout = which weights each rank reads by halves + the exchanges that adds. The model walks one rank's launches in order.
Each launch has a fixed part (no weight reads) and bytes. In a fixed part the bus may prefetch what the engine's X, O and F
tables name (block_prefetch.zig), at their pace; a launch then reads what is still missing at the bus rate. Both ranks read
the same number of bytes, so one rank stands for the pair; the price of an exchange includes the usual wait for the other rank.

Inputs: M = measured, C = computed, G = guessed.
  BW 236 GB/s     M  expert launches, both Sparks, 26 Dec (../rows-a/expert_bench.py: 231 to 242)
  PACE 150 GB/s   setting TF_DSV41_L2PF_PACE_GBPS; budgets X 16, O 16, F 11 MiB (baseline-env.rank0)
  bytes           C  ../caching-a/bytes.json, from the checkpoint's headers
  experts a layer M  4.94 / 8.24 / 11.30 / 13.86 distinct at 1 to 4 rows (jayleaton G15b, another text)
  mHC site 14.6   M  mhc-probe "warm" (probes/mhc.log); router 7.8: M 14.3 with its weights in L2, less reading those at HIT
  experts 20 + 3 a row   C from M: expert_bench "repeated" less its bytes at BW
  attention 25, other launches 4, HIT 600 GB/s   G  as in ../caching-a/l2_replay.py
  exchange 12     M  third parties: 10.7 to 12.7 on the critical path (see exchange.md)
One number is fitted: SLOW, a factor on every fixed part but the exchange, to the four verify times of fixed-p6.json.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DSV = os.path.normpath(os.path.join(HERE, "../.."))
J = json.load(open(f"{DSV}/reports/caching-a/bytes.json"))
VERIFY = json.load(open(f"{DSV}/data/fixed-p6.json"))["verify"][:4]
BW, PACE, HIT = 236e3, 150e3, 600e3                     # bytes a us
U = {1: 4.94, 2: 8.24, 3: 11.30, 4: 13.86, 5: 16.3, 10: 26.8, 14: 34.2}    # past 4: C, what fixed-p6.json leaves for experts
MIB = 1 << 20
ROUND, TOKENS, ROWS = 35.2, 2.25, 3                     # M: W1/1, 96K cached (requests.csv); 2.95 rows a round
MHC = 2 / 3                                             # C: the busier rank keeps 16 of the 24 outputs (0750, mhc_part.cuh); "mhcE": 12
KEYNS = dict(low=0.0, mid=2.4, high=4.3)                # ns a key of a search, any rows: M slopes of the window, 2K to 100K and 90K to 393K
#                                                         (search_live.txt: 0.60 and 1.07 ms per 100K tokens = 250K keys); low: only its bytes
KEY, POOLROW = 132, 584                                 # bytes of an index key and of a pool row (kv/layout.zig)


class Bus:
    """One rank's launches in order; self.table is the prefetch in progress: [name, bytes left to fetch]."""

    def __init__(self, slow, pace=PACE, dense=BW):
        self.t, self.dram, self.slow, self.pace, self.dense, self.table, self.have = 0.0, 0.0, slow, pace, dense, [], {}

    def issue(self, names, mib):
        left = mib * MIB
        self.table = []
        for n, b in names:
            take = min(b, left)
            left -= take
            self.table.append([n, take])

    def fixed(self, us, scale=True):
        us = us * self.slow if scale else us
        self.t += us
        can = us * self.pace
        for e in self.table:
            got = min(e[1], can)
            e[1] -= got
            can -= got
            self.have[e[0]] = self.have.get(e[0], 0) + got
            self.dram += got

    def read(self, name, b, floor=0.0):
        """`floor`: us of a chain beside this launch that must also be over."""
        have = min(b, self.have.pop(name, 0))
        self.table = [e for e in self.table if e[0] != name]
        miss = b - have
        self.dram += miss
        self.t += max(miss / (BW if name in ("ex", "sh") else self.dense), b / HIT, floor)


def window(rows, half=(), x=12.0, xnew=None, slow=1.0, ctx=220, slots=1, hide=(), experts=None, x8=False, pace=PACE, dense=BW, keyns=KEYNS["mid"]):
    """us of a verification window. half: what each rank reads by halves; x: an exchange today; xnew: an added one."""
    xnew = x if xnew is None else xnew
    b = Bus(slow, pace, dense)
    h = lambda k, v: v * (0.5 if k in half else 1.0)
    mhc = 0.5 if "mhcE" in half else MHC if "mhc" in half else 1.0
    n_new = 0
    b.fixed(x, False)                                    # the embedding rows
    n = 1
    for L in range(40):
        s = {k: v[0] for k, v in J["layers"][str(L)].items()}
        u = experts if experts else U[rows]
        kvh = 0.5 if "wkv" in half and ("wq_a" in half or "ix_wq_b" not in s) else 1.0     # alone: 0750 leaves the index layers
        a = h("wq_a", s["wq_a"]) + kvh * s["wkv"] + h("comp", s.get("comp", 0))
        if "engram" in s:                                # rows, key gather: two exchanges, then the FP8/BF16 projection
            for _ in range(2):
                b.fixed(x, False)
                n += 1
            b.fixed(25)
            b.read("engram", s["engram"] * (0.5 if x8 else 1.0))
        b.fixed(14.6)
        b.read("fn_attn", mhc * s["fn_attn"])
        b.fixed(5)
        b.read("a", a)
        if "wq_a" in half:                               # both ranks need the whole query row before wq_b: exposed
            b.fixed(xnew, False)
            n_new += 1
        b.fixed(4)
        side_b, side_t = 0.0, 0.0
        if "ix_wq_b" in s:                               # the search runs beside wq_b and shares the bus
            cut = ("ixk" in half and L in FULL) or "ixkE" in half
            keys = index_bytes(L, ctx, rows, slots) * (0.5 if cut else 1.0)
            side_b += h("ixq", s["ix_wq_b"]) + h("rest", s["ix_wp"] + s.get("ix_wk", 0)) + keys
            side_t += 30 * slow + keyns * 1e-3 * keys / KEY / slots     # the rows of all writers run side by side
            if "ixq" in half:                            # the query row gathered
                side_t += xnew + 3
                n_new += 1
            if cut:                                      # both top-512 lists gathered; pack, unpack, one more selection
                side_t += xnew + 9
                n_new += 1
        if kvh < 1 and "wq_a" not in half:               # alone it is gathered beside wq_b; with wq_a it rides along
            n_new += 1
            side_t = max(side_t, xnew + 4)
        b.read("q", s["wq_b"] + side_b, side_t)
        b.issue([("oa", s["wo_a"]), ("ob", s["wo_b"])], 16)
        b.fixed(25)
        b.read("kv", h("kv", kv_bytes(L, ctx, rows)))
        b.fixed(4)
        b.read("oa", s["wo_a"])
        b.fixed(4)
        b.read("ob", s["wo_b"])
        b.issue([("gate", h("gate", s["gate"])), ("sh", s["shared"])], 11)
        b.fixed(x, False)
        n += 1
        b.fixed(14.6)
        b.read("fn_ffn", mhc * s["fn_ffn"])
        b.fixed(7.8)
        b.read("gate", h("gate", s["gate"]))
        if "gate" in half:
            n_new += 1
            if "gate" in hide:                           # the shared expert starts first and covers the exchange
                have = min(s["shared"], b.have.get("sh", 0))
                alone = max((s["shared"] - have) / BW, s["shared"] / HIT)
                b.fixed(max(0.0, xnew + 3 - alone) + 5, False)      # 5: the shared expert in launches of its own (G)
            else:
                b.fixed(xnew + 3, False)
        b.fixed(20 + 3 * rows)
        b.read("sh", s["shared"])
        b.read("ex", u * s["expert"])
        if L < 39:
            m = {k: v[0] for k, v in J["layers"][str(L + 1)].items()}
            na = h("wq_a", m["wq_a"]) + m["wkv"] * (0.5 if "wkv" in half else 1.0) + h("comp", m.get("comp", 0))
            b.issue([("a", na), ("q", m["wq_b"])], 16)
        else:
            b.issue([("head", J["head"])], 16)
        b.fixed(x, False)
        n += 1
    b.fixed(30)
    b.read("head", J["head"])
    return b.t, b.dram, n, n_new


FULL = (2, 8, 14, 20)                                   # these layers search every key, 24, 28, 32 and 36 at most 16,384


def index_bytes(L, ctx, rows, slots):
    """Bytes of index keys a search reads (block_index.zig index): sources read every visible key, the others 16,384 a row."""
    if ctx <= 1024:
        return 0.0                                       # TF_DSV41_SHORT_IDX_SKIP
    if L in (2, 8, 14):
        return ctx / 2 * KEY * slots
    if L == 20:
        return ctx * KEY * slots
    return min(ctx, 16384 * (1 + 0.5 * (rows / slots - 1))) * KEY * slots   # G: a row's candidates half shared with the others


def kv_bytes(L, ctx, rows):
    return (128 + rows) * 576 + (0 if L < 2 else min(ctx, 512) * POOLROW * rows)


def fit(**kw):
    return min((sum((window(r, slow=s / 100, **kw)[0] / 1e3 - VERIFY[r - 1]) ** 2 for r in range(1, 5)), s / 100) for s in range(40, 301))[1]


if __name__ == "__main__":
    s = fit()
    print("## check against fixed-p6.json (M, integration image, 220 tokens of context), ms")
    print(f"{'rows':>6}{'measured':>10}{'unfitted':>10}{'fitted':>10}{'error':>8}{'GB read':>9}{'reads at BW':>13}")
    for r in range(1, 5):
        raw, f = window(r), window(r, slow=s)
        print(f"{r:6d}{VERIFY[r - 1]:10.2f}{raw[0] / 1e3:10.2f}{f[0] / 1e3:10.2f}{f[0] / 1e3 - VERIFY[r - 1]:+8.2f}{f[1] / 1e9:9.2f}{f[1] / BW / 1e3:13.2f}")
    print(f"fitted factor on the fixed parts: {s:.2f}; exchanges a window {window(3)[2]}")
    sys.exit(0)
