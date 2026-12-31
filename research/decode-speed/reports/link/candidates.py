"""Every decode layout through link_model.py: ms a round against today, by exchange price; break-even price of an added exchange.

Four readings of the engine that fit fixed-p6.json equally well (errors up to 0.6 ms), because nobody has a decode profile:
  A  the prefetch works behind every fixed part, all launches read at 236 GB/s
  B  the same, dense launches read at 200 GB/s
  D  the prefetch hides nothing (then the measured launch times need no fitted factor at all: 1.01)
  E  B with the prefetch at the full bus rate
"low / mid / high" below are over these four. Negative = faster.
The search over the cached keys costs 2.4 ns a key, the growth of a window from 2K to 100K tokens (M, search_live.txt). Its low
end is its bytes alone, its high end the 4.3 ns that the growth beyond 90K shows. For longer contexts see context.py.
Run: python3 candidates.py > candidates.txt
"""
import link_model as m

VAR = {"A": {}, "B": dict(dense=200e3), "D": dict(pace=0.0), "E": dict(dense=200e3, pace=231e3)}
SLOW = {k: m.fit(**v) for k, v in VAR.items()}
CTX = 96000
D = m.J["draft"]
UD = 7                                                   # G: distinct experts a drafter layer (CACHING.md)
HOST = 0.3                                               # M: ms of a round that is neither window nor draft pass (repo_review 10.7)
WEIGHTS = ("mhc", "wkv", "mp")
LAYOUTS = [
    ("mHC by output, 16 to 8 (0750 mhc)", ("mhc",)),
    ("mHC cut evenly, 12 to 12", ("mhcE",)),
    ("wkv, gathered beside wq_b (0750 wkv)", ("wkv",)),
    ("mHC + wkv (0750 has no word for it)", ("mhc", "wkv")),
    ("mHC + wkv + wq_a (0750 all)", ("mhc", "wkv", "wq_a")),
    ("wq_a alone", ("wq_a",)),
    ("wq_a + compressor", ("wq_a", "comp")),
    ("router, exchange before the experts", ("gate",)),
    ("router, exchange behind the shared expert", ("gate", "hide")),
    ("search keys by position, 4 layers", ("ixk",)),
    ("search query", ("ixq",)),
    ("drafter: main_proj", ("mp",)),
    ("drafter: main_proj + its mHC", ("mp", "dmhc")),
    ("weights: mHC, wkv, main_proj", WEIGHTS),
    ("weights + search keys", WEIGHTS + ("ixk",)),
    ("all of it", WEIGHTS + ("ixk", "ixq", "wq_a", "comp", "gate", "hide")),
]
PRICES = (8, 12, 20, 30)
LOW, MID, HIGH = (m.KEYNS[k] for k in ("low", "mid", "high"))
LEVELS = (("search at 2.4 ns a key", MID), ("search at its bytes", LOW), ("search at 4.3 ns a key", HIGH))


def draft(half, x, xnew, slow, pace, dense):
    """us of the ingest and the draft pass (3 rows): one embedding exchange, 6 between blocks, 2 behind the head."""
    b = m.Bus(slow, pace, dense)
    b.fixed(5)
    b.read("mp", D["main_proj"][0] * (0.5 if "mp" in half else 1))
    if "mp" in half:                                     # gathered behind the window, not beside its last layer (DRAFT_OVERLAP=1), whose
        b.fixed(xnew + (12 if xnew else 0), False)       # exchanges it would race: the ingest's other launches (12 us, G) no longer hide
    b.fixed(x, False)
    for i in "012":
        s = {k: v[0] for k, v in D[i].items()}
        fn = s["fn_attn"] * (0.5 if "dmhcE" in half else m.MHC if "dmhc" in half else 1)
        b.read("in", s["wkv_ingest"])
        b.fixed(14.6)
        b.read("fa", fn)
        b.fixed(5)
        b.read("a", s["wq_a"] + s["wkv"])
        b.fixed(4)
        b.read("q", s["wq_b"])
        b.issue([("oa", s["wo_a"]), ("ob", s["wo_b"])], 16)
        b.fixed(20)
        b.read("oa", s["wo_a"])
        b.fixed(4)
        b.read("ob", s["wo_b"])
        b.issue([("g", s["gate"]), ("sh", s["shared"])], 11)
        b.fixed(x, False)
        b.fixed(14.6)
        b.read("ff", fn)
        b.fixed(7.8)
        b.read("g", s["gate"])
        b.fixed(26)
        b.read("sh", s["shared"])
        b.read("ex", UD * s["expert"])
        b.issue([("head", m.J["head"])] if i == "2" else [("a", s["wq_a"] + s["wkv"]), ("q", s["wq_b"])], 16)
        b.fixed(x, False)
    b.fixed(20)
    b.read("head", m.J["head"])
    b.fixed(2 * x, False)
    return b.t, b.dram


def pick(var):
    return dict(pace=VAR[var].get("pace", m.PACE), dense=VAR[var].get("dense", m.BW))


def round_us(half, x, xnew=None, rows=3, slots=1, ctx=CTX, var="A", keyns=MID):
    xnew = x if xnew is None else xnew
    hide = ("gate",) if "hide" in half else ()
    w = m.window(rows, half, x, xnew, SLOW[var], ctx, slots, hide, keyns=keyns, **pick(var))
    d = draft(half, x, xnew, SLOW[var], **pick(var))
    return w[0] + d[0], w[1] + d[1], w[3] + ("mp" in half)


def bound(half, x, var, keyns):
    """us of a round where each rank reads half of what both read alike today, new exchanges free."""
    w = m.window(3, half, x, 0.0, SLOW[var], CTX, keyns=keyns, **pick(var))
    d = draft(half, x, 0.0, SLOW[var], **pick(var))
    rest = sum(D[i][k][0] for i in "012" for k in ("wkv_ingest", "wq_a", "wkv", "gate")) / 2 if "dall" in half else 0
    return w[0] + d[0] - rest / pick(var)["dense"]


def three(v):
    v = sorted(v)
    return v[0], (v[1] + v[2]) / 2, v[-1]


def delta(half, x, xnew=None, **kw):
    if kw.get("rows", 3) >= 6:                           # baseline-env: TF_DSV41_MHC_PROJ_MIN_ROWS=6, there 0750 leaves mHC whole
        half = tuple(h for h in half if h != "mhc")
    return three((round_us(half, x, xnew, var=k, **kw)[0] - round_us((), x, var=k, **kw)[0]) / 1e3 for k in VAR)


def breakeven(half, var, keyns=MID):
    base = round_us((), 12, var=var, keyns=keyns)[0]
    if round_us(half, 12, 0.0, var=var)[2] == 0:
        return None
    lo, hi = 0.0, 900.0
    if round_us(half, 12, lo, var=var, keyns=keyns)[0] > base:
        return 0.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if round_us(half, 12, mid, var=var, keyns=keyns)[0] < base else (lo, mid)
    return lo


def line(name, half, keyns=MID):
    base = round_us((), 12)
    less = (base[1] - round_us(half, 12)[1]) / 1e6
    be = [breakeven(half, k, keyns) for k in VAR]
    bes = "none added" if be[0] is None else f"{min(be):.0f} to {max(be):.0f}"
    cells = "".join("{:>24}".format("{:+.2f} / {:+.2f} / {:+.2f}".format(*delta(half, x, keyns=keyns))) for x in PRICES)
    t = m.ROUND + delta(half, 12, keyns=keyns)[1]
    print(f"{name:44s}{less:8.0f}{round_us(half, 12)[2]:6d}{cells}{m.TOKENS / t * 1e3:8.1f}   {bes}")


if __name__ == "__main__":
    print("factors fitted:", SLOW)
    print("draft pass, ms (M 3.28):", {k: round(draft((), 12, 12, SLOW[k], **pick(k))[0] / 1e3, 2) for k in VAR})
    for label, kn in LEVELS:
        print(f"round at 96K, 3 rows, {HOST} ms of host, {label}:", {k: round(round_us((), 12, var=k, keyns=kn)[0] / 1e3 + HOST, 2) for k in VAR}, "M 35.19 (W1/1)")
    print(f"read a rank a round today: {round_us((), 12)[1] / 1e9:.2f} GB")
    print("\n## one writer, 3 rows, 96K: ms a round against today, low / mid / high of four readings; every exchange, old and new, at the price above")
    print(f"{'layout':44s}{'MB less':>8}{'added':>6}" + "".join(f"{f'{x} us':>24}" for x in PRICES) + f"{'tok/s':>8}{'  break-even, us an added exchange':>30}")
    for name, half in LAYOUTS:
        line(name, half)
    for label, kn in LEVELS[1:]:
        print(f"the same, {label}:")
        for name, half in LAYOUTS:
            if "ixk" in half or "wq_a" in half:
                line(name, half, kn)

    # the bound: every byte both ranks read is read once, by one of them, and an exchange costs nothing
    ALL = ("mhcE", "wkv", "wq_a", "comp", "ixkE", "ixq", "rest", "kv", "gate", "mp", "dmhcE", "dall")
    for label, kn in LEVELS:
        print(f"\n## upper bound, one writer, 3 rows, 96K, ms a round against today (exchanges of today at 12 us); {label}")
        for name, half, x in (("nothing done twice, exchanges as today", ALL, 12), ("the work of today, free exchanges", (), 0), ("both", ALL, 0)):
            v = three((bound(half, x, k, kn) - round_us((), 12, var=k, keyns=kn)[0]) / 1e3 for k in VAR)
            t = [m.ROUND + d for d in v]
            print(f"  {name:42s} {v[0]:+.2f} / {v[1]:+.2f} / {v[2]:+.2f} -> {t[0]:.1f} / {t[1]:.1f} / {t[2]:.1f} ms = "
                  f"{m.TOKENS / t[0] * 1e3:.1f} / {m.TOKENS / t[1] * 1e3:.1f} / {m.TOKENS / t[2] * 1e3:.1f} tokens/s")

    print("\n## several writers, each at 96K: ms a round, low / mid / high, 12 us an exchange; [mid with the search at its bytes / at 4.3 ns a key]")
    for label, kw, ms in (("1 writer", dict(rows=3), 35.19), ("2 writers", dict(rows=5, slots=2), 45.87), ("4 writers", dict(rows=10, slots=4), 62.65), ("6 writers", dict(rows=14, slots=6), 88.9)):
        cells = []
        for name, half in (("weights", WEIGHTS), ("0750 all", ("mhc", "wkv", "wq_a")), ("search keys", ("ixk",)), ("weights + search", WEIGHTS + ("ixk",))):
            lo, mid, hi = delta(half, 12, **kw)
            b = f" [{delta(half, 12, keyns=LOW, **kw)[1]:+.2f} / {delta(half, 12, keyns=HIGH, **kw)[1]:+.2f}]" if "ixk" in half else ""
            cells.append(f"{name} {lo:+.2f}/{mid:+.2f}/{hi:+.2f}{b} ({100 * mid / ms:+.1f}%)")
        print(f"  {label:10s} {ms:5.1f} ms: " + "; ".join(cells))
    print("  round times M: requests.csv; six writers: C6 legs, short prompts, so without any search")
