"""What today's prefetch and eviction hints leave in L2, and which weight bytes are fetched from DRAM twice: a replay.

One plain layer (3 rows, U routed experts), repeated until steady; launches, byte counts and prefetch tables as the emitter
issues them (block.zig windowWith, block_attn.zig attention, block_moe.zig moe, block_prefetch.zig, l2pf.zig take, l2pace.cu).
Modelled, not measured: launch latencies, 48 SMs with one 256-thread CTA each (dense3's MINB 1), a bus at 231 GB/s that is
either first come first served ("fifo") or shared in turn between loads and prefetches ("turns"), L2 of 24 MiB as 16-way
sets of 4 KB blocks with random set mapping, hits consumed at 600 GB/s at most.
Replacement: "lru" (what a third-party probe on GB10 suggests for evict_first against default lines:
github.com/christopherowen/spark-ds41f experiments/2026-10-25-moe-overlap) and "micro25" (RTX 3080 to A100,
doi 10.1145/3725843.3756116: evict_first lines leave first, at most one a full set, 11 in an empty one).
Run: python out/l2_replay.py
"""
import collections
import json
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))
S = {k: v[0] for k, v in json.load(open(HERE + "/bytes.json"))["layers"]["5"].items()}
CH = 4096
BW = 231e9
L2 = 24 << 20
WAYS = 16
DT = 0.25e-6
HIT = 600e9
LAT = 0.8e-6
U = 10.8


class Cache:
    def __init__(self, policy, seed=1):
        self.p, self.n = policy, L2 // CH // WAYS
        self.sets = [collections.OrderedDict() for _ in range(self.n)]   # block -> class ("first" or "normal"), LRU order
        self.rnd = random.Random(seed)
        self.at = {}

    def set_of(self, b):
        s = self.at.get(b)
        if s is None:
            s = self.at[b] = self.rnd.randrange(self.n)
        return self.sets[s]

    def has(self, b):
        return b in self.set_of(b)

    def touch(self, b, cls):
        """An access that leaves the block resident with class cls, evicting as the policy says."""
        s = self.set_of(b)
        if b in s:
            s[b] = cls
            s.move_to_end(b)
            return
        firsts = [k for k, c in s.items() if c == "first"] if self.p == "micro25" else []
        if firsts and len(s) >= 11:
            del s[firsts[0]]
        elif len(s) >= WAYS:
            s.popitem(last=False)
        s[b] = cls


class Ids:
    def __init__(self):
        self.n = 0

    def take(self, nbytes):
        k = max(1, round(nbytes / CH))
        r = range(self.n, self.n + k)
        self.n += k
        return r


def strips(r, n, lanes):
    """A trellis as n strips (one CTA each), each read by `lanes` warps in parallel: the read order inside a CTA."""
    out = []
    k = len(r) / n
    for i in range(n):
        s = list(r[round(i * k):round((i + 1) * k)])
        q = max(1, len(s) // lanes)
        out.append([s[j] for a in range(q) for j in range(a, len(s), q)])
    return out


def layer(ids, xorder="file", half=(), wait=0.0, xmb=16):
    w = {k: ids.take(S[k] * (0.5 if k in half else 1)) for k in ("fn_attn", "wq_a", "wkv", "wq_b", "wo_a", "wo_b", "fn_ffn", "gate")}
    sg, su, sd = (ids.take(S["shared"] / 3) for _ in range(3))
    ex = [(ids.take(S["expert"] * 2 / 3), ids.take(S["expert"] / 3)) for _ in range(round(U))]
    kv = ids.take(1.1e6)
    x = list(w["wq_a"]) + list(w["wkv"])
    qb = list(w["wq_b"])
    budget = round((xmb << 20) / CH) - len(x)
    if xorder == "reverse":                         # strips from the last back, each strip from its start
        qb = [b for i in range(0, len(qb), 25)[::-1] for b in qb[i:i + 25]]
    xp = x + qb[:budget]
    o = (list(w["wo_a"]) + list(w["wo_b"]))[: (16 << 20) // CH]
    heads = []
    for i in range(16):                             # F2: 16 K-stripes, gate and up heads in turn
        for r in (sg, su):
            q = len(r) // 16
            heads.append(r[i * q:i * q + q])
    left = (11 << 20) // CH - len(w["gate"])
    f = list(w["gate"]) + [b for h in heads for b in h[: left // 32]]
    split = lambda rs, n: [c for r in rs for c in strips(r, n, 4)]
    # name, class of its loads, CTAs' read lists, CTAs resident, latency around it (s), prefetch issued at its start
    return [
        ("exchange", None, [], 0, 12e-6, ("x", xp)),
        ("mhc attn", "normal", strips(w["fn_attn"], 40, 4), 40, 6e-6, None),
        ("wq_a wkv", "first", strips(w["wq_a"], 20, 8) + strips(w["wkv"], 8, 8), 48, 6e-6, None),
        ("exchange of q_a", None, [], 0, wait, None),
        ("wq_b", "first", strips(w["wq_b"], 128, 8), 48, 4e-6, None),
        ("attention", "normal", strips(kv, 48, 1), 48, 25e-6, ("o", o)),
        ("wo_a", "first", strips(w["wo_a"], 32, 8), 48, 4e-6, None),
        ("wo_b", "first", strips(w["wo_b"], 40, 8), 48, 4e-6, None),
        ("exchange 2", None, [], 0, 12e-6, ("f", f)),
        ("mhc ffn", "normal", strips(w["fn_ffn"], 40, 4), 40, 6e-6, None),
        ("router", "first", strips(w["gate"], 48, 4), 48, 4e-6, None),
        ("select", None, [], 0, 10e-6, None),
        ("gate up", "first", split([sg, su] + [e[0] for e in ex], 16), 48, 5e-6, None),
        ("down", "first", split([sd] + [e[1] for e in ex], 8), 48, 5e-6, None),
    ]


def run(policy, bus, xorder="file", pace=150e9, opace=1e12, kvhit=False, half=(), wait=0.0, xmb=16, slow=1.0, hit=HIT, front=None, layers=4):
    ids, L = Ids(), Cache(policy)
    now = 0.0
    asked = {"load": collections.deque(), "prefetch": collections.deque()}  # requests the bus has not served yet
    room = [0.0, 0]                                 # blocks the bus may still serve, whose turn it is
    flight = {}                                     # block -> arrival (None: not served yet)
    read = collections.Counter()                    # DRAM blocks by requester, last layer only
    fetched = collections.Counter()                 # DRAM fetches a block, last layer
    late = collections.Counter()                    # prefetches of a block already consumed: hit or read again
    used, info, spent = set(), {}, collections.OrderedDict()
    pf = []                                         # active prefetches: [blocks, next, start, pace, tag]
    last = False
    pf_end = 0.0

    def dram(b, who):
        flight[b] = None
        asked["load" if bus == "fifo" or not who.startswith("prefetch") else "prefetch"].append(b)
        if last:
            read[who] += 1
            fetched[b] += 1

    def advance(t):
        for p in pf:
            while p[1] < len(p[0]) and p[2] + p[1] * CH / p[3] <= t:
                b = p[0][p[1]]
                p[1] += 1
                if b in flight:
                    continue
                if L.has(b):
                    if last and b in used:
                        late[p[4] + " still in L2"] += 1
                    L.touch(b, "normal")
                    continue
                if last and b in used:
                    late[p[4] + " read again"] += 1
                dram(b, "prefetch " + p[4])
        room[0] = min(room[0] + BW * DT / CH, BW * DT / CH + 1)
        while room[0] >= 1 and (asked["load"] or asked["prefetch"]):
            q = ("load", "prefetch")[room[1]]
            room[1] ^= 1
            if asked[q]:
                flight[asked[q].popleft()] = t + LAT
                room[0] -= 1
        for b in [b for b, a in flight.items() if a is not None and a <= t]:
            del flight[b]
            L.touch(b, "normal" if b not in used else "first")
        pf[:] = [p for p in pf if p[1] < len(p[0])]

    for li in range(layers):
        last = li == layers - 1
        if last:
            read.clear(), fetched.clear(), late.clear()
            t_layer = now
        todo = layer(ids, xorder, half, wait, xmb)
        if front is not None:                       # layer 0 alone: its front, with \`front\` MB of it already in L2
            held = [b for i in (2, 4) for c in todo[i][2] for b in c]
            for b in sorted(held)[: round(front * 1e6 / CH)]:
                L.touch(b, "normal")
            todo = todo[1:5]
        for name, cls, ctas, res, lat, pre in todo:
            lat *= slow
            t0 = now
            if pre:                                 # one side stream: a prefetch waits for the one before it (run.zig issue)
                rate = opace if pre[0] == "o" else pace
                begin = max(now, pf_end)
                pf_end = begin + len(pre[1]) * CH / rate
                pf.append([pre[1], 0, begin, rate, pre[0]])
            if last and name in ("wq_b", "gate up"):
                info[f"of {name} in L2 at its launch"] = sum(L.has(b) for c in ctas for b in c) * CH / 1e6
            end = now + (lat if not ctas else lat / 2)
            while now < end:
                now += DT
                advance(now)
            queue, live = collections.deque(ctas), []
            credit = 0.0
            while queue or live:
                while queue and len(live) < res:
                    live.append([queue.popleft(), 0, []])
                now += DT
                advance(now)
                credit = min(credit + hit * DT / CH, hit * DT / CH * 4)
                for c in live:
                    c[2] = [b for b in c[2] if b in flight]
                    while c[1] < len(c[0]) and len(c[2]) < 5 and credit >= 1:
                        b = c[0][c[1]]
                        c[1] += 1
                        credit -= 1
                        if kvhit and name == "attention":
                            continue                # held since the selection's first layer (evict_last)
                        if b in flight:
                            c[2].append(b)
                        elif L.has(b):
                            L.touch(b, cls)
                        else:
                            dram(b, name)
                            c[2].append(b)
                        used.add(b)
                live = [c for c in live if c[1] < len(c[0]) or c[2]]
            end = now + (lat / 2 if ctas else 0)
            while now < end:
                now += DT
                advance(now)
            if last:
                spent[name] = now - t0
    mb = lambda n: round(n * CH / 1e6, 1)
    dist = collections.Counter("already consumed" if b in used else "not read yet" for s in L.sets for b in s)
    return dict(us=(now - t_layer) * 1e6, dram=mb(sum(read.values())), twice=mb(sum(read.values()) - len(fetched)),
                late={k: mb(v) for k, v in late.items()}, pre={k: mb(v) for k, v in read.items() if k.startswith("prefetch")},
                info={k: round(v, 1) for k, v in info.items()}, l2={k: mb(v) for k, v in dist.items()},
                spent={k: round(v * 1e6) for k, v in spent.items()})


CASES = (("X: wq_b strips last to first", dict(xorder="reverse")),
         ("X budget 9 MB instead of 16", dict(xmb=9)),
         ("O paced at 150 GB/s", dict(opace=150e9)),
         ("O paced at 200 GB/s, X budget 9 MB", dict(opace=200e9, xmb=9)),
         ("X and F at 225 GB/s", dict(pace=225e9)),
         ("split: router alone (known)", dict(half=("gate",))),
         ("split: router, wkv, mHC", dict(half=("wkv", "fn_attn", "fn_ffn", "gate"))),
         ("split: those and wq_a, a 12 us exchange first", dict(half=("wkv", "fn_attn", "fn_ffn", "gate", "wq_a"), wait=12e-6)),
         ("X budget 9 MB, split: router alone", dict(xmb=9, half=("gate",))),
         ("X budget 9 MB, split: router, wkv, mHC, wq_a", dict(xmb=9, half=("wkv", "fn_attn", "fn_ffn", "gate", "wq_a"), wait=12e-6)))

if __name__ == "__main__":
    print(f"one plain layer, 3 rows, {round(U)} routed experts; us and MB are the replay's, not the machine's\n\n## today")
    grid = [(p, b, s, h) for p in ("lru", "micro25") for b in ("fifo", "turns") for s in (0.6, 1.0, 1.5) for h in (400e9, 800e9)]
    for p in ("lru", "micro25"):
        for b in ("fifo", "turns"):
            r = run(p, b)
            print(f"{p:7s} bus {b:5s}: {r['us']:.0f} us a layer, DRAM {r['dram']:.1f} MB, fetched twice {r['twice']:.1f} (x40: {r['twice'] * 40:.0f} MB, {r['twice'] * 40e6 / BW * 1e3:.2f} ms); from DRAM by {r['pre']} MB;"
                  f" prefetches behind the kernel's own load {r['late']}; MB {r['info']}; L2 at the layer's end {r['l2']}")
            print("        us a launch:", r["spent"])
    today = {g: run(g[0], g[1], slow=g[2], hit=g[3]) for g in grid}
    print(f"\n## changes: ms a round over 40 layers, lowest / middle / highest of {len(grid)} settings (2 replacement rules, 2 bus rules, launch gaps x0.6 to x1.5, hits at 400 or 800 GB/s)")
    kept = {}
    for label, kw in CASES:
        d, tw = kept.setdefault(label, {}), []
        for g in grid:
            r = run(g[0], g[1], slow=g[2], hit=g[3], **kw)
            d[g] = (r["us"] - today[g]["us"]) * 40 / 1e3
            tw.append(r["twice"] * 40)
        v = sorted(d.values())
        by = {b: sorted(x for g, x in d.items() if g[1] == b)[len(v) // 4] for b in ("fifo", "turns")}
        print(f"  {label:48s} {v[0]:+.2f} / {v[len(v) // 2]:+.2f} / {v[-1]:+.2f}   middle with bus fifo {by['fifo']:+.2f}, turns {by['turns']:+.2f}; fetched twice {min(tw):.0f} to {max(tw):.0f} MB a round")
    full, known = kept["split: those and wq_a, a 12 us exchange first"], kept["split: router alone (known)"]
    v = sorted(full[g] - known[g] for g in grid)
    print(f"  {'the whole split less the router alone':48s} {v[0]:+.2f} / {v[len(v) // 2]:+.2f} / {v[-1]:+.2f}")
    print("\n## layer 0's front (mHC, wq_a + wkv, wq_b): nothing prefetches it today")
    cold, warm = run("lru", "turns", front=0, layers=1), run("lru", "turns", front=16.8, layers=1)
    print(f"  cold {cold['us']:.0f} us, with a 16 MiB prefetch landed before it {warm['us']:.0f} us -> {(cold['us'] - warm['us']) / 1e3:.3f} ms; from a table by token id about 5 us (a guess for one gather) -> {(cold['us'] - 5) / 1e3:.3f} ms")
