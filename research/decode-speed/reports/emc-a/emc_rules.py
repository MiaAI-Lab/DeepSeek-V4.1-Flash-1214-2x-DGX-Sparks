"""Which exact maximal coupling agrees most with today's keyed draw? CPU only, made-up p and q (as data/emc_estimate.py).

Noise: E_i = -log(u_i) for every token id i of one position, the noise the engine's keyed draws use.
  D = argmin E_i / q_i   the draft          T = argmin E_i / p_i   today's emitted token
Closed forms (v_i = q_i / p_i, Phi(v) = 1 + sum_j (p_j v - q_j)+, G(v) = integral of 1 / Phi^2 from 0 to v):
  P(T = d | D = d) = 1 / Phi(v_d)            P(D = d, T = t) = q_d p_t (G(v_d) - G(v_t))+   for t != d
Every maximal rule accepts A = sum min(p, q) of the rows; today accepts a = sum q_d / Phi(v_d).
A row cannot emit both D and T unless they are equal, so P(Y = T) <= 1 + a - A for every maximal rule.

Rules compared, all emitting exactly p:
  indep   patch 0027: accept from an unrelated uniform, residual from unrelated noise
  M       accept if 1 - exp(-E_d / q_d) <= p_d / q_d, else argmin (E_j - M q_j) / (p_j - q_j), M = E_d / q_d
  keep    emit T when T = D or when the mass allows it, convert to D only what acceptance needs (what the patch ships)
  LP      the best any maximal rule can do for the pair (scipy, a subset)
"""
import sys
import numpy as np

K = 20


def pairs(rng, n, sigma, miss):
    m = 2 * K
    alpha = rng.uniform(0.3, 3.5, (n, 1))
    lp = -alpha * np.log(np.arange(1, m + 1))[None] + rng.normal(0, 0.4, (n, m))
    lq = lp + rng.normal(0, 1, (n, m)) * sigma
    lq[rng.random((n, m)) < miss] = -np.inf

    def top(x):
        cut = np.sort(x, 1)[:, -K][:, None]
        x = np.where(x >= cut, x, -np.inf)
        e = np.exp(x - x.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    return top(lp), top(lq)


def law(p, q):
    """v, Phi(v), G(v) for each token of one pair (tokens in neither support already dropped)."""
    with np.errstate(divide="ignore"):
        v = np.where(p > 0, q / np.where(p > 0, p, 1), np.inf)
    order = np.argsort(v, kind="stable")
    phi, g = np.empty(len(p)), np.empty(len(p))
    sp = sq = 0.0
    last_v, last_phi, acc = 0.0, 1.0, 0.0
    for i in order:
        if np.isinf(v[i]):
            phi[i], g[i] = np.inf, acc + 1 / last_phi if sp > 0 else acc
            continue
        f = 1 + sp * v[i] - sq
        acc += (v[i] - last_v) / (last_phi * f)
        phi[i], g[i], last_v, last_phi = f, acc, v[i], f
        sp, sq = sp + p[i], sq + q[i]
    return v, phi, g


def joint(p, q):
    v, phi, g = law(p, q)
    j = np.outer(q, p) * np.maximum(g[:, None] - g[None, :], 0)
    j[np.diag_indices(len(p))] = q / phi
    return j


def keep_plan(p, q, j):
    """The shipped rule's tables: accept chance by (d, T over- or under-drafted), keep-T chance, leftover residual."""
    n = len(p)
    over = q >= p
    diag = np.diag(j)
    need = np.minimum(p, q) - diag  # extra accept mass each d still needs
    off = j - np.diag(diag)
    so, su = off[:, over].sum(1), off[:, ~over].sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ao = np.where(so > 0, np.minimum(1, need / so), 0)
        au = np.where(su > 0, np.clip((need - so) / su, 0, 1), 0)
    acc = np.where(over[None, :], ao[:, None], au[:, None])
    left = off * (1 - acc)
    avail = left.sum(0)
    want = np.maximum(p - q, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        keep = np.where(over | (avail <= 0), 0, np.minimum(1, want / avail))
    rest = np.maximum(want - avail * keep, 0)
    return acc, keep, rest


def agreement_keep(p, q, j):
    acc, keep, _ = keep_plan(p, q, j)
    off = j - np.diag(np.diag(j))
    return np.trace(j) + (off * (1 - acc) * keep[None, :]).sum()


def emitted_keep(p, q, j):
    """The exact law of the emitted token and of accepting, by enumeration over (D, T)."""
    acc, keep, rest = keep_plan(p, q, j)
    off = j - np.diag(np.diag(j))
    y = np.diag(j).copy()
    took = (off * acc).sum(1)
    left = off * (1 - acc)
    kept = left.sum(0) * keep
    free = left.sum() - kept.sum()
    y += took + kept + (free * rest / rest.sum() if rest.sum() > 0 else 0)
    return y, np.trace(j) + took.sum()


def lp_best(p, q, j):
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    n = len(p)
    cells = [(d, t) for d in range(n) for t in range(n) if d != t and j[d, t] > 0]
    m = len(cells)
    under = p > q
    cost = np.zeros(2 * m)
    ub_r, ub_c, ub_v, ub_b = [], [], [], []
    bounds = [(0, j[d, t]) for d, t in cells] + [(0, j[d, t] if under[t] else 0) for d, t in cells]
    for c, (d, t) in enumerate(cells):
        cost[m + c] = -1
        ub_r += [c, c]
        ub_c += [c, m + c]
        ub_v += [1, 1]
        ub_b.append(j[d, t])
    for t in range(n):
        for c, (d, tt) in enumerate(cells):
            if tt == t:
                ub_r.append(m + t)
                ub_c.append(m + c)
                ub_v.append(1)
        ub_b.append(max(0, p[t] - q[t]))
    eq_r, eq_c, eq_v, eq_b = [], [], [], []
    for d in range(n):
        for c, (dd, t) in enumerate(cells):
            if dd == d:
                eq_r.append(d)
                eq_c.append(c)
                eq_v.append(1)
        eq_b.append(min(p[d], q[d]) - j[d, d])
    r = linprog(cost, coo_matrix((ub_v, (ub_r, ub_c)), (m + n, 2 * m)), ub_b,
                coo_matrix((eq_v, (eq_r, eq_c)), (n, 2 * m)), eq_b, bounds=bounds, method="highs")
    assert r.status == 0, r.message
    return np.trace(j) - r.fun


def draws(rng, p, q, n):
    e = rng.exponential(size=(n, len(p)))
    with np.errstate(divide="ignore"):
        d = np.argmin(np.where(q > 0, e / np.where(q > 0, q, 1), np.inf), 1)
        t = np.argmin(np.where(p > 0, e / np.where(p > 0, p, 1), np.inf), 1)
    return e, d, t


def rule_m(p, q, e, d):
    row = np.arange(len(d))
    m = e[row, d] / q[d]
    ok = 1 - np.exp(-m) <= np.minimum(1, p[d] / q[d])
    r = p - q
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(r > 0, (e - m[:, None] * q) / np.where(r > 0, r, 1), np.inf)
    y = np.where(ok, d, np.argmin(x, 1))
    return y, ok


def rule_keep(rng, p, q, j, d, t):
    acc, keep, rest = keep_plan(p, q, j)
    u = rng.random((len(d), 3))
    ok = (d == t) | (u[:, 0] < acc[d, t])
    c = np.cumsum(rest) / rest.sum() if rest.sum() > 0 else np.ones(len(p))
    spare = np.minimum(np.searchsorted(c, u[:, 2], side="right"), len(p) - 1)
    return np.where(ok, d, np.where(u[:, 1] < keep[t], t, spare)), ok


def chi2(y, p):
    from scipy.stats import chi2 as c2
    n = len(y)
    obs = np.bincount(y, minlength=len(p)).astype(float)
    assert obs[p == 0].sum() == 0
    big = p * n >= 10
    o, x = np.append(obs[big], obs[~big].sum()), np.append(p[big] * n, p[~big].sum() * n)
    o, x = o[x > 0], x[x > 0]
    s = ((o - x) ** 2 / x).sum()
    return s, len(o) - 1, c2.sf(s, len(o) - 1)


def make_pool(rng, each):
    """Pairs from close to far apart: (a, A, P(keep emits T), P(unrelated noise gives T), p, q, joint law of D and T)."""
    pool = []
    for sigma in (0.3, 0.6, 1.0, 1.5, 2.2, 3.0):
        for miss in (0.0, 0.1):
            ps, qs = pairs(rng, each, sigma, miss)
            for p, q in zip(ps, qs):
                ok = (p > 0) | (q > 0)
                p, q = p[ok], q[ok]
                j = joint(p, q)
                pool.append((np.trace(j), np.minimum(p, q).sum(), agreement_keep(p, q, j), np.sum(p * p), p, q, j))
    return pool


def main():
    rng = np.random.default_rng(7)
    n_mc = 400_000
    worst = 0.0
    print("Monte Carlo against the closed forms (400,000 draws a pair):")
    for sigma, miss in ((0.6, 0.0), (1.5, 0.1), (3.0, 0.1)):
        ps, qs = pairs(rng, 1, sigma, miss)
        ok = (ps[0] > 0) | (qs[0] > 0)
        p, q = ps[0][ok], qs[0][ok]
        j = joint(p, q)
        assert abs(j.sum() - 1) < 1e-12 and np.allclose(j.sum(0), p, atol=1e-12) and np.allclose(j.sum(1), q, atol=1e-12)
        e, d, t = draws(rng, p, q, n_mc)
        emp = np.zeros_like(j)
        np.add.at(emp, (d, t), 1 / n_mc)
        z = np.abs(emp - j) / np.sqrt(np.maximum(j * (1 - j), 1e-12) / n_mc)
        worst = max(worst, z[j * n_mc > 20].max())
        a, big_a = np.trace(j), np.minimum(p, q).sum()
        ym, okm = rule_m(p, q, e, d)
        yk, okk = rule_keep(rng, p, q, j, d, t)
        law_y, law_a = emitted_keep(p, q, j)
        assert np.abs(law_y - p).max() < 1e-12 and abs(law_a - big_a) < 1e-12
        print(f"  sigma {sigma} miss {miss}: a {a:.4f} (drawn {np.mean(d == t):.4f}), A {big_a:.4f} "
              f"(M {okm.mean():.4f}, keep {okk.mean():.4f}); emitted chi-square p: M {chi2(ym, p)[2]:.3f}, keep {chi2(yk, p)[2]:.3f}; "
              f"agree with T: M {np.mean(ym == t):.4f}, keep {np.mean(yk == t):.4f} (exact {agreement_keep(p, q, j):.4f}), "
              f"bound {1 + a - big_a:.4f}")
    print(f"  worst z of any (D, T) cell: {worst:.2f}")

    # The measured first-draft bands (data/emc_estimate.py: Dec 22 archive), so averages look like W1's rows.
    bands = [(296, .317), (296, .439), (694, .742), (505, .978)]
    total = sum(n for n, _ in bands)
    pool = make_pool(rng, 1500)
    a = np.array([x[0] for x in pool])
    print("\nper draft row, weighted to the measured first-draft bands (computed on made-up p and q):")
    names = ["today a", "EMC A", "agree keep", "agree M", "agree indep", "bound 1+a-A", "LP best", "keep on LP set"]
    out = {k: 0.0 for k in names}
    for w, x in bands:
        near = np.flatnonzero(np.abs(a - x) < 0.02)
        pick = near[rng.permutation(len(near))[:400]]
        m_agree = []
        for i in pick:
            p, q, j = pool[i][4:]
            e, d, t = draws(rng, p, q, 2000)
            m_agree.append(np.mean(rule_m(p, q, e, d)[0] == t))
        few = pick[:25]
        vals = [a[near].mean(), np.mean([pool[i][1] for i in near]), np.mean([pool[i][2] for i in near]), np.mean(m_agree),
                np.mean([pool[i][3] for i in near]), np.mean([1 + pool[i][0] - pool[i][1] for i in near]),
                np.mean([lp_best(*pool[i][4:]) for i in few]), np.mean([pool[i][2] for i in few])]
        print(f"  band a={x:.3f}: " + ", ".join(f"{k} {v:.4f}" for k, v in zip(names, vals)))
        for k, v in zip(names, vals):
            out[k] += w * v / total
    print("  all bands:      " + ", ".join(f"{k} {v:.4f}" for k, v in out.items()))


if __name__ == "__main__":
    sys.exit(main())
