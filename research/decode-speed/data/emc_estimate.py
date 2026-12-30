"""How much more would exact maximal coupling (EMC) accept than today's shared-Gumbel draw? CPU only, no model.

Shared Gumbel: both sides take argmax(log prob + the same noise). P(same token) = sum_i 1 / sum_j max(p_j/p_i, q_j/q_i).
EMC:           P(accept) = sum_i min(p_i, q_i). Never lower, and at most 2a/(1+a) when shared Gumbel accepts a.
"""
import json
import sys
import numpy as np

rng = np.random.default_rng(7)
K = 20  # top_k of the W1 benchmark


def pair(n, sigma, miss):
    """n target/draft pairs over the target's ids. sigma: draft error in logits. miss: chance an id is absent from q."""
    m = 2 * K
    alpha = rng.uniform(0.3, 3.5, (n, 1))  # flat to peaked tokens
    lp = -alpha * np.log(np.arange(1, m + 1))[None] + rng.normal(0, 0.4, (n, m))
    lq = lp + rng.normal(0, 1, (n, m)) * sigma
    lq[rng.random((n, m)) < miss] = -np.inf
    def top(x):
        cut = np.sort(x, 1)[:, -K][:, None]
        x = np.where(x >= cut, x, -np.inf)
        e = np.exp(x - x.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)
    return top(lp), top(lq)


def shared(p, q):
    out = np.zeros(len(p))
    for i in range(p.shape[1]):
        ok = (p[:, i] > 0) & (q[:, i] > 0)
        r = np.maximum(p[ok] / p[ok, i][:, None], q[ok] / q[ok, i][:, None]).sum(1)
        out[ok] += 1 / r
    return out


# Closed form against real draws, once.
p, q = pair(4, 1.0, 0.05)
g = rng.gumbel(size=(200_000, p.shape[1]))
with np.errstate(divide="ignore"):
    mc = [np.mean(np.argmax(np.log(p[i]) + g, 1) == np.argmax(np.log(q[i]) + g, 1)) for i in range(4)]
assert np.allclose(mc, shared(p, q), atol=0.006), (mc, shared(p, q))

rows = []
for sigma in (0.3, 0.6, 1.0, 1.5, 2.2, 3.0):
    for miss in (0.0, 0.1):
        p, q = pair(20_000, sigma, miss)
        rows.append((shared(p, q), np.minimum(p, q).sum(1)))
a = np.concatenate([r[0] for r in rows])
e = np.concatenate([r[1] for r in rows])
assert (e >= a - 1e-9).all() and (e <= 2 * a / (1 + a) + 1e-9).all()

# Measured first-draft acceptance by logged confidence (Dec 22 archive, micro sweep): (rounds, accepted share).
bands = [(296, .317), (296, .439), (694, .742), (505, .978)]
N = sum(n for n, _ in bands)
print("band: shared-Gumbel -> EMC simulated (ceiling)")
now = sim = top = 0
for n, x in bands:
    near = np.abs(a - x) < 0.02
    s, c = e[near].mean(), 2 * x / (1 + x)
    print(f"  {x:.3f} -> {s:.3f} ({c:.3f})")
    now, sim, top = now + n * x / N, sim + n * s / N, top + n * c / N
print(f"first draft: {now:.3f} -> {sim:.3f} (ceiling {top:.3f})")

# Today's W1/1 (3 prompts, both prefill switches on): 254 rounds, 495 drafts, 319 accepted.
rounds, drafted, accepted = 254, 495, 319
mix = np.array([605, 762, 479]) / (605 + 762 + 479)  # 1, 2, 3 drafts a round (archive)
mix = mix * (drafted / rounds) / (mix @ [1, 2, 3])
def kept(c):
    return mix @ [c, c + c**2, c + c**2 + c**3]
lo, hi = 0.0, 1.0
for _ in range(60):
    mid = (lo + hi) / 2
    lo, hi = (mid, hi) if kept(mid) < accepted / rounds else (lo, mid)
c0 = lo
base = 63.093
print(f"\nper-draft acceptance that reproduces today's counts: {c0:.3f}")
for name, d in (("simulated", sim - now), ("ceiling", top - now)):
    extra = kept(min(1, c0 + d)) - kept(c0)
    print(f"  EMC {name:9s} +{100*d:.1f} points -> +{extra:.3f} tokens/round, "
          f"{100 * extra / 0.252:.0f}% of the 0.252 needed for 70")

v = json.load(open(sys.argv[1]))["verify"]
print("\nverify ms by rows 1..6:", v[:6], "| one more row costs", [round(v[i + 1] - v[i], 2) for i in range(5)])
