"""Row steps in every calibration table on file: `verify` (greedy sweep) and `verify_multi[0]` (sampled, one window)."""
import glob
import json
import statistics as st
import sys

BASE = __file__.rsplit("/", 3)[0]
files = sorted(glob.glob(BASE + "/data/calib/calib-*.json"))
files += [BASE + "/data/fixed-p6.json", BASE + "/data/fixed-p4.json"]
verbose = "-v" in sys.argv
V, M, both = [], [], []
for f in files:
    d = json.load(open(f))
    v = d["verify"][:8]
    m = d.get("verify_multi")
    meta = d.get("meta", {})
    kept = meta.get("kept_rank0")
    name = f.split("/")[-1][:-5]
    V.append((name, v))
    has = bool(m and m[0][0] > 0)
    if verbose:
        print(name, meta.get("time"), "slots", meta.get("shape", {}).get("slots"), "engine", d.get("engine"), meta.get("method"))
        print("   verify", [round(x, 2) for x in v], "steps", [round(v[i + 1] - v[i], 2) for i in range(7)])
        if kept:
            print("   kept0 ", [round(x, 2) for x in kept[:8]], "steps", [round(kept[i + 1] - kept[i], 2) for i in range(7)])
        if has:
            a = m[0][:6]
            print("   multi0", [round(x, 2) for x in a], "steps", [round(a[i + 1] - a[i], 2) for i in range(5)])
    if has:
        M.append((name, m[0][:6]))
        both.append((name, v[:6], m[0][:6]))


def show(tag, tab, n):
    S = [[t[i + 1] - t[i] for _, t in tab] for i in range(n)]
    print(f"{tag:8s} tables {len(tab):2d} median steps", [round(st.median(s), 2) for s in S], "mean", [round(st.mean(s), 2) for s in S], "sd", [round(st.stdev(s), 2) for s in S])


show("verify", V, 7)
show("multi0", M, 5)
if both:
    show("v|both", [(n, v) for n, v, _ in both], 5)
    d34 = [((m[3] - m[2]) - (v[3] - v[2])) for _, v, m in both]
    print("3->4 step, multi0 minus verify, a table:", [round(x, 2) for x in d34], "mean", round(st.mean(d34), 2), "sd", round(st.stdev(d34), 2))
    lvl = [[m[i] - v[i] for _, v, m in both] for i in range(6)]
    print("multi0 - verify a row count: mean", [round(st.mean(x), 2) for x in lvl], "sd", [round(st.stdev(x), 2) for x in lvl])
    jump = [((v[3] - v[2]) - (v[4] - v[3])) for _, v, m in both]
    jm = [((m[3] - m[2]) - (m[4] - m[3])) for _, v, m in both]
    print("excess of 3->4 over 4->5: verify", [round(x, 2) for x in jump], "multi0", [round(x, 2) for x in jm])
