"""What does hiding the noise margin from the depth rule cost? Policy replay on the measured acceptance log, no model run.

Input: data/accept-20261222.jsonl (rank 0 of an older build, 1,854 long solo rounds), data/fixed-p6.json (verify ms).
The log holds, for every drafted row, the raw confidence and q = the engine's calibrated chance WITH the noise margin.
EMC must decide without the margin and row by row. Three depth rules are replayed on the same rounds:
  today     argmax over k of E(k) - rate * verify[k] from every q at once (draft/depth.zig bestK)
  blind     the same argmax from chances that average the margin out (biased by lookahead, kept as a control)
  sequential the unbiased rule: row i + 1 is decided from the confidences up to its own, later rows from their averages
Chances: q is refitted to the log's own outcomes (logistic in logit q), the margin-free chance is E[fit | confidence, row].
Every number is computed from measured confidences under those fitted chances. Nothing here measures EMC itself.
"""
import json
import sys
import numpy as np

LOG, COSTS = sys.argv[1], sys.argv[2]
verify = np.array(json.load(open(COSTS))["verify_multi"][0][:6])


def rounds():
    ask, out = {}, []
    for line in open(LOG):
        e = json.loads(line)
        if e["ev"] == "choose":
            ask = e
        elif ask and e["r"] == ask["r"] and ask["windows"] == 1 and len(ask["asks"]) == 1:
            a = ask["asks"][0]
            if a["start"] > 90_000 and e["drafted"] and len(a["conf"]) > 0:
                out.append((np.array(a["conf"]), np.array(a["q"]), a["k"], e["rows"], e["keep"]))
            ask = {}
    return out


def logit(x):
    x = np.clip(x, 1e-4, 1 - 1e-4)
    return np.log(x / (1 - x))


def fit_logistic(X, y, steps=60):
    w = np.zeros(X.shape[1])
    for _ in range(steps):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (y - p) - 1e-3 * w
        h = (X * (p * (1 - p))[:, None]).T @ X + 1e-3 * np.eye(X.shape[1])
        w += np.linalg.solve(h, g)
    return w


def loss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean()


R = rounds()
B = 5
conf = np.full((len(R), B), np.nan)
q = np.full((len(R), B), np.nan)
hit = np.full((len(R), B), np.nan)
for i, (c, v, k, rows, keep) in enumerate(R):
    conf[i, :len(c)], q[i, :len(v)] = c[:B], v[:B]
    for j in range(min(rows - 1, keep)):  # rows reached: j < keep; kept: j + 1 < keep
        hit[i, j] = j + 1 < keep
seen = ~np.isnan(hit)
print(f"{len(R)} long solo rounds; drafts verified {sum(r[3] - 1 for r in R)}, kept {sum(r[4] - 1 for r in R)}, "
      f"tokens/round {np.mean([r[4] for r in R]):.3f}")
for j in range(B):
    s = seen[:, j]
    if s.sum() > 30:
        print(f"  row {j + 1}: reached {s.sum():5d}, kept {hit[s, j].mean():.3f}, mean q {q[s, j].mean():.3f}, mean conf {conf[s, j].mean():.3f}")

# Chances refitted to the outcomes, so the replay does not trust the engine's calibration.
yy = hit[seen]
Xm = np.column_stack([np.ones(seen.sum()), logit(q[seen]), (np.nonzero(seen)[1] > 0).astype(float)])
wm = fit_logistic(Xm, yy)
fit = np.full_like(q, np.nan)
have = ~np.isnan(q)
fit[have] = 1 / (1 + np.exp(-(np.column_stack([np.ones(have.sum()), logit(q[have]), (np.nonzero(have)[1] > 0)]) @ wm)))
# The margin-free chance: the fitted chance averaged over margins at this confidence (all drafted rows, verified or not).
blind = np.full_like(q, np.nan)
for g in (0, 1):
    m = have & ((np.arange(B)[None, :] > 0) == bool(g))
    xs, ys = conf[m], fit[m]
    order = np.argsort(xs)
    edges = np.array_split(order, 24)
    cx, cy = np.array([xs[e].mean() for e in edges]), np.array([ys[e].mean() for e in edges])
    cy = np.maximum.accumulate(cy)
    blind[m] = np.interp(conf[m], cx, cy)
print(f"log loss on verified rows: with margin {loss(fit[seen], yy):.4f}, without {loss(blind[seen], yy):.4f}, "
      f"constant {loss(np.full(yy.shape, yy.mean()), yy):.4f}")
avg = np.nanmean(blind, 0)


def best_k(chances, rate, least, top):
    e = np.concatenate([[1.0], 1 + np.cumsum(np.cumprod(chances[:top]))])
    s = e - rate * verify[:top + 1]
    s[:least] = -np.inf
    return int(np.argmax(s))


def sequential(known, rate, top, mean):
    k = 0
    while k < top:
        view = np.concatenate([known[:k + 1], mean[k + 1:top]])
        if best_k(view, rate, k, top) == k:
            return k
        k += 1
    return k


def replay(rule, base_ms, scale=1.0):
    """Tokens a round and tokens a ms at the rate fixed point; `scale` lifts the odds of every row (a stand-in for EMC)."""
    truth = lift(fit, scale)
    seen_by_rule = lift(blind, scale)
    mean = np.nanmean(seen_by_rule, 0)
    rate = 0.06
    for _ in range(30):
        tok = ms = drafts = 0.0
        for i in range(len(R)):
            top = int((~np.isnan(q[i])).sum())
            if rule == "today":
                k = best_k(truth[i], rate, 0, top)
            elif rule == "blind":
                k = best_k(seen_by_rule[i], rate, 0, top)
            else:
                k = sequential(seen_by_rule[i], rate, top, mean)
            tok += 1 + np.cumprod(truth[i][:k]).sum()
            ms += verify[k] + base_ms
            drafts += k
        new = tok / ms
        if abs(new - rate) < 1e-7:
            break
        rate = new
    return tok / len(R), drafts / len(R), ms / len(R), 1000 * tok / ms


def lift(p, scale):
    o = np.clip(p, 1e-6, 1 - 1e-6)
    o = o / (1 - o) * scale
    return o / (1 + o)


# W1 runs 35.2 ms a round at 1.95 drafts; what is not the verify window (pass, host, link) is the same for every rule.
at_two = np.interp(1.95, np.arange(6), verify)
base = 35.2 - at_two
print(f"ms outside the verify table at W1: {base:.2f} (35.2 measured less {at_two:.2f} from the table)")
print("rule         tokens/round  drafts/round  ms/round  tokens/s")
res = {}
for rule in ("today", "blind", "sequential"):
    res[rule] = replay(rule, base)
    print(f"  {rule:10s} {res[rule][0]:9.3f} {res[rule][1]:12.2f} {res[rule][2]:11.2f} {res[rule][3]:9.2f}")
lo = res["sequential"][3] / res["today"][3] - 1
print(f"hiding the margin and deciding row by row: {100 * lo:+.2f}% tokens/s at the same acceptance rule")

# The acceptance EMC must add before it breaks even, as a lift of first-row acceptance.
a0 = np.nanmean(lift(fit, 1.0)[:, 0])
# A row that accepts 2a / (1 + a), the most any p and q allow, has twice today's odds: s = 2 is EMC's ceiling.
print("\nEMC stand-in: every row's odds lifted by s, decided by the sequential rule, against today's rule unlifted")
for s in (1.0, 1.1, 1.2, 1.27, 1.3, 1.4, 1.5, 1.7, 2.0):
    r = replay("sequential", base, s)
    print(f"  s {s:.2f}: row 1 acceptance {a0:.3f} -> {np.nanmean(lift(fit, s)[:, 0]):.3f}, tokens/round {r[0]:.3f}, "
          f"tokens/s {r[3]:.2f} ({100 * (r[3] / res['today'][3] - 1):+.2f}%)")
