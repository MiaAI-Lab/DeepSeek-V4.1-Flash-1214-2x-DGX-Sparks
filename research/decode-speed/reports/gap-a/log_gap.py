#!/usr/bin/env python3
"""What data/accept-20261222.jsonl says about the time from a commit to the next depth choice.

usage: log_gap.py [accept.jsonl]
Keeps the long solo rounds of the evidence README: one window, a start past 90,000 tokens, a drafted commit, and the
next event of the log is the next round's choice of the same slot. All times are rank 0's monotonic clock, in ms.
"""
import json, sys
from statistics import median

PATH = sys.argv[1] if len(sys.argv) > 1 else __file__.rsplit("/", 3)[0] + "/data/accept-20261222.jsonl"


def quant(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(len(v) * p))]


def line(name, v):
    if not v:
        return print(f"{name:34s} n 0")
    print(f"{name:34s} n {len(v):5d}  p5 {quant(v, .05):7.3f}  p50 {median(v):7.3f}  p95 {quant(v, .95):7.3f}  mean {sum(v) / len(v):7.3f}")


ev = [json.loads(x) for x in open(PATH)]
rounds = []  # (choose, commit, next choose or None)
for i in range(len(ev) - 1):
    c, d = ev[i], ev[i + 1]
    if c["ev"] != "choose" or d["ev"] != "commit" or c["windows"] != 1 or len(c["asks"]) != 1:
        continue
    a = c["asks"][0]
    if a["start"] <= 90_000 or not d["drafted"] or d["slot"] != a["slot"]:
        continue
    n = ev[i + 2] if i + 2 < len(ev) else None
    ok = n is not None and n["ev"] == "choose" and n["windows"] == 1 and n["asks"][0]["slot"] == a["slot"] and n["asks"][0]["start"] == a["start"] + d["keep"]
    rounds.append((c, d, n if ok else None))
print(f"{len(rounds)} long solo drafted rounds, {sum(r[2] is not None for r in rounds)} followed by the same reply's next choice")

gap = lambda r: (r[2]["t"] - r[1]["t"]) / 1e6
verify = lambda r: (r[1]["t"] - r[0]["t"]) / 1e6
all_next = [r for r in rounds if r[2]]
near = [r for r in all_next if gap(r) < 50]  # past it other work came between
line("commit to choose", [gap(r) for r in near])
line("  first half of the log", [gap(r) for r in near[: len(near) // 2]])
line("  second half", [gap(r) for r in near[len(near) // 2 :]])
late = near[len(near) // 2 :]
for n in (2, 3, 4):
    line(f"  second half, rows {n}", [gap(r) for r in late if r[1]["rows"] == n])
for n in (1, 2, 3, 4):
    line(f"  second half, kept {n}", [gap(r) for r in late if r[1]["keep"] == n])
for lo, hi in ((90_000, 150_000), (150_000, 250_000), (250_000, 1 << 20)):
    band = [r for r in near if lo < r[0]["asks"][0]["start"] <= hi]
    line(f"  context {lo // 1000}K to {hi // 1000}K", [gap(r) for r in band])
    line(f"    its verify", [verify(r) for r in band])
slow = [r for r in near if gap(r) >= 3.8]
print("gaps of 3.8 ms and more, by the drafts the next pass held:", {n: sum(r[2]["asks"][0]["most"] == n for r in slow) for n in (1, 2, 3, 5)})
for n in sorted({r[1]["rows"] for r in near}):
    line(f"  rows {n}", [gap(r) for r in near if r[1]["rows"] == n])
for n in sorted({r[1]["keep"] for r in near}):
    line(f"  kept {n}", [gap(r) for r in near if r[1]["keep"] == n])
line("  every draft kept", [gap(r) for r in near if r[1]["keep"] == r[1]["rows"]])
line("  some draft rejected", [gap(r) for r in near if r[1]["keep"] < r[1]["rows"]])
for n in sorted({r[2]["asks"][0]["most"] for r in near}):
    line(f"  the next pass held {n} drafts", [gap(r) for r in near if r[2]["asks"][0]["most"] == n])
line("choose to commit (the verify)", [verify(r) for r in rounds])
for n in sorted({r[1]["rows"] for r in rounds}):
    line(f"  rows {n}", [verify(r) for r in rounds if r[1]["rows"] == n])
whole = [verify(r) + gap(r) for r in near]
line("choose to choose (the round)", whole)
print(f"share of the round: {sum(gap(r) for r in near) / sum(whole):.4f}")
print("gaps by size, ms:", {f"{a}-{b}": sum(a <= gap(r) < b for r in all_next) for a, b in [(0, 2.5), (2.5, 3.8), (3.8, 5), (5, 8), (8, 50), (50, 1e9)]})

# What a pass started on a guess before the head and the sampling could know. Its first row is the bonus token, so the
# guess is right only when every shown draft is kept, a drafted token was left over, and that token is the next one.
# The log has no text: the last condition is counted by the calibrated chance `q` the policy gave that draft.
kept = [r for r in rounds if r[1]["keep"] == r[1]["rows"]]
left = [r for r in kept if r[0]["asks"][0]["k"] < r[0]["asks"][0]["most"]]
named = sum(r[0]["asks"][0]["q"][r[0]["asks"][0]["k"]] for r in left)
raw = sum(r[0]["asks"][0]["conf"][r[0]["asks"][0]["k"]] for r in left)
print(f"guess: every draft kept {len(kept)} ({len(kept) / len(rounds):.3f}), of them with a drafted token left {len(left)}, "
      f"expected to name the next token {named:.0f} by q ({named / len(rounds):.3f}), {raw:.0f} by raw confidence ({raw / len(rounds):.3f})")
print(f"mean kept rows a round {sum(r[1]['keep'] for r in rounds) / len(rounds):.3f}")
