"""How the attention-front split (idea 3.1) depends on what one exchange between the ranks costs.

l2_replay.py assumes 12 us (docs/roce-gather.md:18 measured 10.4 at 4 KiB and 11.6 at 8 KiB, back to back). An older study
of the same engine assumed 20 to 30 us a barrier. Here every exchange of the layer, old and new, costs 12, 20 or 30 us, in the
same 24 settings; each split is compared with "today" at the same exchange cost. A model, not a measurement.
Run: python out/exchange_cost.py   (about 1 min on 6 cores)
"""
import multiprocessing as mp

import l2_replay as m

plain = m.layer
FREE = ("gate", "wkv", "fn_attn", "fn_ffn")
SPLITS = {"today": dict(), "router": dict(half=("gate",)), "router, wkv, mHC": dict(half=FREE), "those and wq_a": dict(half=FREE + ("wq_a",), wait=1e-6)}
GRID = [(p, b, s, h) for p in ("lru", "micro25") for b in ("fifo", "turns") for s in (0.6, 1.0, 1.5) for h in (400e9, 800e9)]


def one(job):
    us, name, (p, b, s, h) = job

    def layer(ids, xorder="file", half=(), wait=0.0, xmb=16):       # run() multiplies every latency by s: undo it for the exchanges
        return [(n, c, r, k, us * 1e-6 / s if n in ("exchange", "exchange 2") or (n == "exchange of q_a" and wait) else lat, pre)
                for n, c, r, k, lat, pre in plain(ids, xorder, half, wait, xmb)]

    m.layer = layer
    return job, m.run(p, b, slow=s, hit=h, **SPLITS[name])["us"]


if __name__ == "__main__":
    jobs = [(us, name, g) for us in (12, 20, 30) for name in SPLITS for g in GRID]
    with mp.Pool(6) as pool:
        got = dict(pool.map(one, jobs, chunksize=4))
    print(f"ms a round over 40 layers, lowest / middle / highest of {len(GRID)} settings; negative = faster")
    for us in (12, 20, 30):
        d = {name: [(got[us, name, g] - got[us, "today", g]) * 40 / 1e3 for g in GRID] for name in SPLITS}
        rows = {"wkv and mHC, no new exchange (less the router split)": [a - b for a, b in zip(d["router, wkv, mHC"], d["router"])],
                "wq_a and its new exchange, on top": [a - b for a, b in zip(d["those and wq_a"], d["router, wkv, mHC"])],
                "both": [a - b for a, b in zip(d["those and wq_a"], d["router"])]}
        print(f"\n## an exchange costs {us} us")
        for label, v in rows.items():
            v = sorted(v)
            print(f"  {label:54s} {v[0]:+.2f} / {v[len(v) // 2]:+.2f} / {v[-1]:+.2f}   settings where it loses: {sum(x > 0 for x in v)} of {len(v)}")
