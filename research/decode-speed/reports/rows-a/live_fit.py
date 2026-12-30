"""Live verify ms by rows 1..4 with request and context effects removed; one-row rounds included (k = 0 after a draft pass)."""
import collections
import json
import statistics as st
import numpy as np

LOG = __file__.rsplit("/", 3)[0] + "/data/accept-20261222.jsonl"
ev = [json.loads(x) for x in open(LOG)]
seq, cur = [], None
for e in ev:
    if e["ev"] == "choose":
        cur = e
        cur["c"] = []
        seq.append(cur)
    elif cur is not None and e["r"] == cur["r"]:
        cur["c"].append(e)
out, rid, prev = [], 0, None
for a in seq:
    if a["windows"] != 1 or a["others"] or len(a["c"]) != 1:
        prev = None
        continue
    ask, c = a["asks"][0], a["c"][0]
    if prev is None or prev["asks"][0]["slot"] != ask["slot"] or prev["asks"][0]["start"] + prev["c"][0]["keep"] != ask["start"]:
        rid += 1
    out.append(dict(start=ask["start"], R=c["rows"], ms=(c["t"] - a["t"]) / 1e6, rid=rid, fin=c["finished"], after=None if prev is None or out == [] else out[-1]["R"]))
    prev = a


def fit(x, Rs):
    rids = sorted({o["rid"] for o in x})
    A = np.zeros((len(x), len(rids) + len(Rs) - 1))
    y = np.array([o["ms"] for o in x])
    for i, o in enumerate(x):
        A[i, rids.index(o["rid"])] = 1
        if o["R"] != Rs[0]:
            A[i, len(rids) + Rs.index(o["R"]) - 1] = 1
    sol, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ sol
    dof = max(1, len(x) - A.shape[1])
    cov = np.linalg.pinv(A.T @ A) * (res @ res) / dof
    eff = [0.0] + list(sol[len(rids):])
    print(f"  n {len(x)} requests {len(rids)} residual sd {(res @ res / dof) ** 0.5:.2f} ms")
    for i in range(1, len(Rs)):
        k = len(rids) + i - 1
        v = cov[k, k] if i == 1 else cov[k, k] + cov[k - 1, k - 1] - 2 * cov[k, k - 1]
        print(f"  step R{Rs[i-1]}->R{Rs[i]}: {eff[i] - eff[i-1]:.2f} +- {v ** 0.5:.2f} (se), n {sum(o['R'] == Rs[i-1] for o in x)} / {sum(o['R'] == Rs[i] for o in x)}")


for tag, lo, hi in (("90,000-100,000", 90000, 100000), ("90,000+", 90000, 1 << 21), ("1,000-16,000", 1000, 16000)):
    for cap in (45, 60):
        x = [o for o in out if lo <= o["start"] < hi and not o["fin"] and o["ms"] < cap and o["R"] in (1, 2, 3, 4)]
        print(tag, "ms <", cap)
        fit(x, [1, 2, 3, 4])
p = collections.defaultdict(list)
for a, b in zip(out, out[1:]):
    if a["rid"] == b["rid"] and abs(a["R"] - b["R"]) == 1 and a["start"] >= 90000 and max(a["ms"], b["ms"]) < 60 and not b["fin"] and not a["fin"]:
        w, n = (a, b) if a["R"] > b["R"] else (b, a)
        p[(n["R"], w["R"])].append(w["ms"] - n["ms"])
for k in sorted(p):
    v = p[k]
    if len(v) > 4:
        print("paired", k, len(v), "median %.2f mean %.2f +- %.2f" % (st.median(v), st.mean(v), st.stdev(v) / len(v) ** 0.5))
