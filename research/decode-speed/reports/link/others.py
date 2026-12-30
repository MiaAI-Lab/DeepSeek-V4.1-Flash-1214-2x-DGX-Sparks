"""Layouts that give each Spark different work: the arithmetic behind the rejected ones. Run: python3 others.py > others.txt"""
import json
import math

import candidates as c
import link_model as m

FIX = json.load(open(f"{m.DSV}/data/fixed-p6.json"))
MULTI, DRAFT = FIX["verify_multi"], FIX["draft_narrow"]
SPLIT = ("wq_b", "wo_a", "wo_b", "shared", "engram")
rep = sum(v[0] for L in m.J["layers"].values() for k, v in L.items() if v[1] == "rep")
print(f"weights a rank reads in a window that the other rank reads too: {rep / 1e6:.0f} MB; in the draft pass {sum(v[0] for i in '012' for v in c.D[i].values() if v[1] == 'rep') / 1e6 + c.D['main_proj'][0] / 1e6:.0f} MB")

# 1. pipeline: layers 0-19 on one Spark, 20-39 on the other, whole matrices
t, b, n, _ = m.window(3, slow=c.SLOW["D"], pace=0.0, ctx=96000)
fixed = t - b / m.BW
stage = (b - rep / 2) / m.BW + (fixed - n * 12) / 2
print(f"\npipeline, 3 rows: a stage reads {(b - rep / 2) / 1e9:.2f} GB (whole matrices of half the layers) = {stage / 1e3:.1f} ms; a window is two stages = {2 * stage / 1e3:.1f} ms against {t / 1e3:.1f} (C)")
one = 2 * stage / 1e3 + 3.28 + 1.0
print(f"  one writer: {one:.1f} ms a round = {2250 / one:.1f} tokens/s")
p = 0.5                                                  # G: chance that every draft of a window is right (W1/1: 319 of 495 single drafts are)
spec = 2 * stage / 1e3 - p * stage / 1e3 + 3.28 + 1.0
print(f"  with the next window started on guesses while this one is in stage two, right half the time (G): {spec:.1f} ms = {2250 / spec:.1f} tokens/s")
for w, r in ((2, 3), (4, 6)):
    tp = MULTI[w - 1][w * 3 - 1]
    half = MULTI[max(1, w // 2) - 1][r - 1] - (rep / 2 / m.BW + 1020) / 1e3
    print(f"  {w} writers: two groups of {w // 2} in turn, {r} rows each: 2 x {half:.1f} = {2 * half:.1f} ms for everyone's round against {tp:.1f} in one window (C from M, verify_multi)")

# 2. whole experts, one rank each
print()
for r in (1, 3, 10):
    u = m.U[r]
    lo = math.floor(u)
    e = lambda k: sum(math.comb(k, i) * max(i, k - i) for i in range(k + 1)) / 2 ** k
    mx = e(lo) + (u - lo) * (e(lo + 1) - e(lo))
    more = 2 * mx - u
    size = sum(v["expert"][0] for v in m.J["layers"].values()) / 40
    print(f"whole experts, {r} rows, {u} distinct: the busier rank reads {mx:.2f} whole = {2 * mx:.2f} halves against {u} -> +{more * size * 40 / 1e6:.0f} MB = +{more * size * 40 / m.BW / 1e3:.2f} ms; placed perfectly still +{0.5 * size * 40 / m.BW / 1e3:.2f} (odd counts)")

# 3. work done twice to save an exchange
att = sum(v[k][0] for v in m.J["layers"].values() for k in ("wq_b", "wo_a", "wo_b")) / 40
print(f"\nattention computed whole on both ranks: +{att / 1e6:.1f} MB a layer = +{att / m.BW:.0f} us, saves one exchange: pays only above {att / m.BW:.0f} us an exchange")
print(f"embedding table on both ranks: +{129280 * 5120 / 1e9:.2f} GB a rank, saves 2 exchanges a round = 0.02 ms")

# 4. sending bytes the other rank could read itself
print(f"\n1 MB over the link: {1e6 / 24.5e3:.0f} us on the wire, and written + read again at the receiver: {2e6 / m.BW:.1f} us of its bus; reading its own copy: {1e6 / m.BW:.1f} us")
print(f"the link in decode: {n + 9} exchanges, {(80 * 30720 + 30720 + 2 * 18432 + 2 * 76800) / 1e6:.2f} MB a direction a round = {100 * (80 * 30720 + 30720 + 2 * 18432 + 2 * 76800) / (24.5e9 * 35.2e-3):.2f}% of what it could carry")
