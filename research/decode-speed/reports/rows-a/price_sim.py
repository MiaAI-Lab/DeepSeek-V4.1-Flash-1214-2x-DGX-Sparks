"""What the depth policy would gain from live row prices: the solo sampled rule (depth.zig bestK) replayed on logged q's.

The rule: k maximizes E(k) - rate * V(k + 1), rate = tokens / modelled ms of the last 16 rounds. Tokens are expected ones (the
log's calibrated chances q), the true cost of a round is always the live fit; only the table the rule prices with changes.
"""
import json
from collections import deque

EV = __file__.rsplit("/", 3)[0] + "/data/"
rows, cur = [], None
for line in open(EV + "accept-20261222.jsonl"):
    e = json.loads(line)
    if e["ev"] == "choose":
        a = e["asks"]
        cur = (e["r"], a[0]) if e["windows"] == 1 and not e["others"] and len(a) == 1 else None
    elif cur and e["r"] == cur[0] and e["drafted"] and cur[1]["start"] >= 90000:
        rows.append(cur[1]["q"][:3])  # today's narrow pass drafts 3
        cur = None

fixed = json.load(open(EV + "fixed-p6.json"))
draft, multi, greedy = fixed["draft"], fixed["verify_multi"][0], fixed["verify"]
live = [multi[0]]
for s in (3.79, 3.61, 3.65):  # live_fit.py, starts past 90,000
    live.append(live[-1] + s)
linear = [multi[0] + 3.68 * i for i in range(4)]


def tokens(q, k):
    e = run = 1.0
    for x in q[:k]:
        run *= x
        e += run
    return e


def replay(table, truth, host=0.0):
    ring, tok, ms, n = deque(maxlen=16), 0.0, 0.0, [0] * 4
    for q in rows:
        rate = sum(t for t, _ in ring) / sum(m for _, m in ring) if ring else 2.0 / (greedy[1] + draft)
        k = max(range(0, len(q) + 1), key=lambda i: (tokens(q, i) - rate * table[i], -i))
        t = tokens(q, k)
        ring.append((t, table[k] + draft))
        tok += t
        ms += truth[k] + draft + host
        n[k] += 1
    return tok / ms * 1000, tok / len(rows), ms / len(rows), [round(x / len(rows), 3) for x in n]


print(len(rows), "rounds; true row steps", [round(b - a, 2) for a, b in zip(live, live[1:])])
for host in (0.0, 4.0):
    print(f"host ms a round outside the model: {host}")
    for name, t in (("verify_multi[0] (today)", multi), ("verify (greedy)", greedy), ("live fit", live), ("even steps of 3.68", linear)):
        r = replay(t, live, host)
        print(f"  priced with {name:24s} {r[0]:.3f} tokens/s, {r[1]:.4f} tokens and {r[2]:.3f} ms a round, k = 0..3 {r[3]}")
