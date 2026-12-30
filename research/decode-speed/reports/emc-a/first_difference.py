"""How soon does a reply under EMC first differ from today's reply to the same seed? Computed, no model run.

    python3 first_difference.py ../../data/accept-20261222.jsonl

Rows and depths: the 1,854 long solo rounds of the Dec 22 archive (rank 0 of an older build), each row's chance to be kept
today taken from the logged calibrated chance, scaled so each row's mean is the share of its drafts that were kept.
Per row: A and the chance the same token is emitted, averaged over made-up p and q whose exact a is that chance
(emc_rules.py's pairs). A round reaches row i with the product of A over the rows before it.
Until the first difference both replies have the same text, so its wait is geometric to first order.
"""
import json
import sys
import numpy as np
from emc_rules import make_pool


def rounds(path):
    ask, out = {}, []
    for line in open(path):
        e = json.loads(line)
        if e["ev"] == "choose":
            ask = e
        elif ask and e["r"] == ask["r"] and ask["windows"] == 1 and len(ask["asks"]) == 1:
            a = ask["asks"][0]
            if a["start"] > 90_000 and e["drafted"] and e["rows"] > 1:
                out.append((a["q"][:e["rows"] - 1], e["keep"]))
            ask = {}
    return out


def main():
    got = rounds(sys.argv[1])
    pool = make_pool(np.random.default_rng(3), 1500)
    a = np.array([x[0] for x in pool])
    grid = np.linspace(0.05, 0.995, 60)
    near = [np.flatnonzero(np.abs(a - g) < 0.03) for g in grid]
    near = [i if len(i) > 20 else np.argsort(np.abs(a - g))[:40] for i, g in zip(near, grid)]
    table = {k: np.array([np.mean([pool[i][c] for i in idx]) for idx in near]) for k, c in (("A", 1), ("keep", 2), ("indep", 3))}
    seen = np.array([[k > j, k > j + 1, q[j]] for q, k in got for j in range(len(q)) if k > j], float)
    scale = seen[:, 1].mean() / seen[:, 2].mean()
    print(f"{len(got)} drafted rounds, {len(seen)} rows reached, kept {seen[:, 1].mean():.3f}, logged chance {seen[:, 2].mean():.3f}")
    total = {"today": 0.0, "EMC": 0.0, "keep": 0.0, "indep": 0.0, "reached": 0.0}
    for q, _ in got:
        c = np.clip(np.array(q) * scale, 0.05, 0.995)
        big = np.interp(c, grid, table["A"])
        reach = np.concatenate([[1.0], np.cumprod(big)[:-1]])
        total["today"] += 1 + np.cumprod(c).sum()
        total["EMC"] += 1 + np.cumprod(big).sum()
        total["reached"] += reach.sum()
        for k in ("keep", "indep"):
            total[k] += (reach * (1 - np.interp(c, grid, table[k]))).sum()
    n = len(got)
    print(f"tokens/round at the archive's depths: today {total['today'] / n:.3f}, EMC {total['EMC'] / n:.3f}; "
          f"rows a round reaches {total['reached'] / n:.3f}")
    for k, name in (("keep", "the shipped rule"), ("indep", "patch 0027's rule (unrelated noise)")):
        per = total[k] / total["EMC"]
        print(f"{name}: a reached draft row changes its token with chance {total[k] / total['reached']:.4f}, an emitted token {per:.4f}; "
              f"first difference after {1 / per:.1f} tokens on average, half the replies within {np.log(2) / per:.0f}, "
              f"95% within {np.log(20) / per:.0f}; a 1,024-token reply survives whole with chance {np.exp(-1024 * per):.1e}")


if __name__ == "__main__":
    main()
