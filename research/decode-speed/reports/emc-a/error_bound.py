"""How far can the shipped f64 coupling be from the target's exact law? Computed: f64 tables against 50-digit arithmetic.

    python3 error_bound.py [ROWS]

Input rows are f32 logits, as the engine has them. `tables` is emc.zig's Row (init, integrate, plan) in f64, step for step.
The noise's joint law of (draft, today's token) is then evaluated in 50 digits, so what is left is the f64 tables' error.
Printed: the largest total variation distance between the emitted law and the target's, and the acceptance error.
"""
import math
import sys
from decimal import Decimal, getcontext
import numpy as np

getcontext().prec = 50
D = Decimal


def cut(x, k, top_p):
    order = np.lexsort((np.arange(len(x)), -x.astype(np.float64)))[:k]  # value down, then the lower id
    return order, x[order]


def weights(v, t, top_p, num):
    """exp((v - v0) / t), cut at top_p, sum 1; num: float for the engine's arithmetic, Decimal for the exact law."""
    if num is float:
        w = [math.exp((float(a) - float(v[0])) / t) for a in v]
    else:
        w = [((D(float(a)) - D(float(v[0]))) / D(t)).exp() for a in v]
    if 0 < top_p < 1:
        total, cum = sum(w), num(0)
        for i, x in enumerate(w):
            cum += x / total
            if cum >= num(top_p):
                w = w[:i + 1]
                break
    total = sum(w)
    return [x / total for x in w]


def union(ids_p, p, ids_q, q, num):
    at = dict(zip(ids_q.tolist(), q))
    rows = [(i, a, at.pop(i, num(0))) for i, a in zip(ids_p.tolist(), p)]
    return rows + [(i, num(0), b) for i, b in sorted(at.items())]


def integrate(p, q, num):
    inf = num("inf")
    v = [b / a if a > 0 else inf for a, b in zip(p, q)]
    order = sorted(range(len(p)), key=lambda i: v[i])
    phi, g = [None] * len(p), [None] * len(p)
    sp = sq = v0 = acc = num(0)
    f0 = num(1)
    for i in order:
        if not p[i] > 0:
            phi[i], g[i] = inf, acc + 1 / f0
            continue
        f = 1 + sp * v[i] - sq
        acc += (v[i] - v0) / (f0 * f)
        phi[i], g[i], v0, f0 = f, acc, v[i], f
        sp, sq = sp + p[i], sq + q[i]
    return order, phi, g


def tables(p, q):
    """emc.zig's plan in f64: (over, under, keep, rest)."""
    order, phi, g = integrate(p, q, float)
    n = len(p)
    over, under, keep, rest = [0.0] * n, [0.0] * n, [0.0] * n, [0.0] * n
    po = pgo = c0 = c1 = 0.0
    for i in order:
        if q[i] < p[i]:
            continue
        same = q[i] / phi[i]
        o = max(q[i] * (g[i] * po - pgo), 0.0)
        u = max(q[i] - same - o, 0.0)
        need = max(p[i] - same, 0.0)
        over[i] = min(need / o, 1.0) if o > 0 else 0.0
        under[i] = min(max((need - o) / u, 0.0), 1.0) if u > 0 else 0.0
        left = q[i] * (1 - under[i])
        c0, c1 = c0 + left, c1 + left * g[i]
        po, pgo = po + p[i], pgo + p[i] * g[i]
    for i in order:
        if q[i] >= p[i]:
            continue
        has = max(p[i] * (c1 - g[i] * c0), 0.0)
        want = p[i] - q[i]
        keep[i] = min(want / has, 1.0) if has > 0 else 0.0
        rest[i] = max(want - has, 0.0)
    return over, under, keep, rest


def emitted(P, Q, p, q, tab):
    """The emitted law and acceptance: the f64 rule `tab` over the exact joint law of the shared noise."""
    over, under, keep, rest = tab
    _, phi, g = integrate(P, Q, D)
    n = len(P)
    law, took, free = [D(0)] * n, D(0), D(0)
    for i in range(n):
        if not Q[i] > 0:
            continue
        for j in range(n):
            if i == j:
                m = Q[i] / phi[i] if P[i] > 0 else D(0)
            else:
                m = Q[i] * P[j] * max(g[i] - g[j], D(0)) if P[j] > 0 else D(0)
            if m == 0:
                continue
            if i == j or q[i] < p[i]:
                lands = D(1)
            else:
                lands = D(over[i] if q[j] >= p[j] else under[i])
            stays = D(0) if q[j] >= p[j] else (1 - lands) * D(keep[j])
            law[i] += m * lands
            law[j] += m * stays
            took += m * lands
            free += m * (1 - lands - stays)
    total = sum(D(x) for x in rest)
    if total > 0:
        law = [a + free * D(x) / total for a, x in zip(law, rest)]
    return law, took


def main():
    rows = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    rng = np.random.default_rng(11)
    kinds = [("W1: k 20, T 1, p 1", 20, 1.0, 1.0), ("k 64, T 0.7, p 0.9", 64, 0.7, 0.9), ("k 5, T 1.3, p 0.95", 5, 1.3, 0.95)]
    worst_all = 0.0
    for name, k, t, top_p in kinds:
        for what in ("close", "far", "nearly equal", "ties", "peaked"):
            worst = err = 0.0
            for _ in range(rows if k < 64 else max(rows // 6, 4)):
                m = 3 * k
                base = -rng.uniform(0.3, 3.5) * np.log(np.arange(1, m + 1)) + rng.normal(0, 0.4, m)
                spread = {"close": 0.5, "far": 4.0, "nearly equal": 1e-6, "ties": 0.7, "peaked": 0.7}[what]
                draft = base + spread * rng.normal(0, 1, m)
                if what == "ties":
                    base, draft = np.round(base * 4) / 4, np.round(draft * 4) / 4
                if what == "peaked":
                    base[0] += 25.0
                    draft[0] += 22.0
                x, y = base.astype(np.float32), draft.astype(np.float32)
                (ip, vp), (iq, vq) = cut(x, k, top_p), cut(y, k, top_p)
                out = []
                for num in (float, D):
                    a, b = weights(vp, t, top_p, num), weights(vq, t, top_p, num)
                    out.append(union(ip[:len(a)], a, iq[:len(b)], b, num))
                f, e = out
                assert [r[0] for r in f] == [r[0] for r in e], "the f64 top_p cut differs from the exact one"
                p, q, P, Q = [r[1] for r in f], [r[2] for r in f], [r[1] for r in e], [r[2] for r in e]
                law, took = emitted(P, Q, p, q, tables(p, q))
                worst = max(worst, float(sum(abs(a - b) for a, b in zip(law, P)) / 2))
                err = max(err, abs(float(took - sum(min(a, b) for a, b in zip(P, Q)))))
            worst_all = max(worst_all, worst)
            print(f"{name:20s} {what:13s} largest TV(emitted, target) {worst:.1e}, acceptance error {err:.1e}")
    print(f"largest of all: {worst_all:.1e} a row; over a 1,000,000-token reply at most {worst_all * 1e6:.1e} in total variation")
    print(f"the uniforms' 53-bit grid adds at most 3 x 2^-53 = {3 * 2.0 ** -53:.1e} a row")


if __name__ == "__main__":
    main()
