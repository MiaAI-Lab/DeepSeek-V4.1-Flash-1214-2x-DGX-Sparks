"""Replay of the archived draft log: what rejected rows cost, what dropping them mid-window could save, and three other checks.

Log: data/accept-20261222.jsonl (older build, rank 0). Rounds kept: one window, start past 90,000 tokens, drafted commit.
Costs: medians of the log itself for 2 to 4 rows; the marginal row of the current table (fixed-p6.json) beside it.
A dead row is one behind the first rejected draft. Dropping it at layer m saves the experts it alone would load in layers m..39.
Run: python out/accept_replay.py
"""
import json
import statistics as st

import numpy as np

EV = __file__.rsplit("/", 3)[0] + "/data/"
L = 40
rounds, ask = [], None
prev_commit = None
for line in open(EV + "accept-20261222.jsonl"):
    d = json.loads(line)
    if d["ev"] == "choose":
        ask = d if d["windows"] == 1 and len(d["asks"]) == 1 else None
    elif ask and d["r"] == ask["r"]:
        a = ask["asks"][0]
        if d["drafted"] and a["start"] > 90_000:
            rounds.append(dict(slot=a["slot"], start=a["start"], conf=a["conf"], q=a["q"], rows=d["rows"], keep=d["keep"], ms=(d["t"] - ask["t"]) / 1e6, r=d["r"]))
        ask = None
n = len(rounds)
rows = np.array([r["rows"] for r in rounds])
keep = np.array([r["keep"] for r in rounds])
ms = np.array([r["ms"] for r in rounds])
med = {k: float(np.median(ms[rows == k])) for k in (2, 3, 4)}
per_row = (med[4] - med[2]) / 2
table = json.load(open(EV + "fixed-p6.json"))
print(f"{n} long solo drafted rounds; tokens a round {keep.mean():.2f}, rows {rows.mean():.2f}, dead rows {np.mean(rows - keep):.2f}")
print("median ms choose -> commit by rows (measured, older build):", {k: round(v, 2) for k, v in med.items()}, f"-> {per_row:.2f} ms a row more")
W1 = dict(rounds=254, drafts=495, accepted=319, ms=(3.0178 + 2.7819 + 3.1409) / 254 * 1e3)
dead_w1 = (W1["drafts"] - W1["accepted"]) / W1["rounds"]
ROW = 3.2                                                        # ms a marginal row, 2 to 4 rows, fixed-p6.json (measured)
print(f"W1/1 (requests.csv, measured): {W1['ms']:.1f} ms a round, {dead_w1:.2f} rejected drafts a round -> {dead_w1 * ROW:.2f} ms a round spent on them at {ROW} ms a row (computed)")

print("\n## 1. dropping dead rows at layer m: ms a round saved on W1/1 (computed)")
print("   a false drop throws away accepted tokens at", end=" ")
tok_ms = W1["ms"] / (1 + W1["accepted"] / W1["rounds"])
print(f"{tok_ms:.1f} ms a token; a dropped live row costs it and the accepted ones behind it")
# tokens lost by a false drop at a random accepted draft of the log: that draft and the accepted ones after it
lost = [kp - 1 - j for kp in keep for j in range(kp - 1)]
lost_mean = float(np.mean([x for x in lost]))
acc_drafts = W1["accepted"] / W1["rounds"]
for m in (16, 20, 24, 28, 32, 36):
    full = dead_w1 * ROW * (1 - m / L)
    out = []
    for det, fd in ((1.0, 0.0), (0.7, 0.002), (0.5, 0.002), (0.5, 0.01), (0.3, 0.002)):
        out.append(f"{100*det:.0f}%/{100*fd:.1f}%: {det * full - fd * acc_drafts * lost_mean * tok_ms:+.2f}")
    print(f"   layer {m}: detected/false drops " + ", ".join(out))
print("   (false drops: share of accepted drafts dropped; mean tokens lost by one", f"{lost_mean:.2f})")

print("\n## 2. with early drops the policy can also draft deeper (expected values from the log's own calibrated q)")
Q = np.array([(r["q"] + [0.0] * 5)[:5] for r in rounds])                     # fewer than 5 asked for: none beyond
J = np.cumprod(Q, 1)                                             # joint acceptance of drafts 1..j
base = med[2] - per_row + 3.05                                   # a one-row round: window + commit -> next choose (log)


def rate(saving):
    lam = 1 / 16
    for _ in range(50):
        best = np.full(n, -1e9)
        tok = np.zeros(n)
        cost = np.zeros(n)
        for k in range(1, 6):
            t = 1 + J[:, :k].sum(1)
            dead = (1 - J[:, :k]).sum(1)
            c = base + k * per_row - saving * per_row * dead
            v = t - lam * c
            pick = v > best
            best = np.where(pick, v, best)
            tok = np.where(pick, t, tok)
            cost = np.where(pick, c, cost)
        new = tok.sum() / cost.sum()
        if abs(new - lam) < 1e-9:
            break
        lam = new
    return lam


r0 = rate(0)
for det, m in ((0, 40), (0.5, 28), (0.5, 20), (0.7, 24), (1.0, 20)):
    r1 = rate(det * (1 - m / L))
    print(f"   detect {100*det:.0f}% at layer {m}: {(1 - r0 / r1) * W1['ms']:.2f} ms a round-equivalent (rate {r1*1e3:.1f} tokens/s in this model)")

print("\n## 3. skipping the draft pass when the next first draft will fail: can the log see it coming?")
first = keep >= 2
prev = {}
feat, y = [], []
for r, f in zip(rounds, first):
    p = prev.get(r["slot"])
    if p and r["start"] == p["start"] + p["keep"]:
        full = p["keep"] == p["rows"]
        feat.append((p["keep"] - 1, p["rows"] - p["keep"], full, p["conf"][min(len(p["conf"]), p["keep"]) - 1], p["q"][0]))
        y.append(f)
    prev[r["slot"]] = r
y = np.array(y)
print(f"   {len(y)} consecutive pairs; the next first draft is accepted {100*y.mean():.0f}%")
groups = {}
for f, a in zip(feat, y):
    groups.setdefault(("all accepted" if f[2] else f"first miss at draft {f[0]+1}"), []).append(a)
for k, v in sorted(groups.items()):
    print(f"   after a round with {k:24s}: {len(v):4d} rounds, next first draft accepted {100*np.mean(v):.0f}%")
c = np.array([f[3] for f in feat])
for lo, hi in ((0, .2), (.2, .4), (.4, .6), (.6, .8), (.8, 1.01)):
    s = (c >= lo) & (c < hi)
    if s.sum() > 20:
        print(f"   confidence of the last round's first unproven draft {lo:.1f}-{min(hi, 1):.1f}: {s.sum():4d} rounds, accepted {100*y[s].mean():.0f}%")
plain, one = base - 3.28, base + per_row
be = (one - plain) / tok_ms
print(f"   break-even: a skipped pass pays only below {be:.2f} first-draft acceptance (computed)")

print("\n## 4. drafts left over after a fully accepted window (no new draft pass)")
full3 = np.mean((rows == 4) & (keep == 4))
j3 = float(np.mean(J[rows == 4][:, 2]))
print(f"   windows with 3 drafts, all accepted: {100*full3:.0f}% of rounds (expected joint q there {j3:.2f}); a leftover draft needs the pass to run rows 4 and 5")
print(f"   every round (+{2 * 0.166:.2f} ms, fixed-p6.json 3.611 against 3.279) and the sampled token to equal draft 4: at 0.64 a draft, {100*full3*0.64:.0f}% of rounds")
print(f"   could skip a pass worth 3.28 ms, i.e. {full3*0.64*3.28:.2f} ms, before the poorer drafts are paid for: no gain")
