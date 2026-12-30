import csv, itertools, statistics as st
r = list(csv.DictReader(open(__import__("pathlib").Path(__file__).with_name("main-24-starts-20261229.csv")), delimiter=";"))
S = list(r[0])[1:-4]
y = [float(x["ms_a_round"]) for x in r]
eff = {s: st.mean(v for v, x in zip(y, r) if x[s] == "1") - st.mean(v for v, x in zip(y, r) if x[s] == "0") for s in S}
L, X, B = "L2PF_PACE_GBPS=200 L2PF_F_MB=10.75 L2PF_O_MB=6", "L2PF_X_MB=9", "BUS_PIECES=4 BUS_LEAD_US=18"
for a, b in ((L, X), (L, B), (X, B), (B, "L2PF_O_LATE=1 REINDEX_FIRST=1"), (L, "L2PF_O_LATE=1 REINDEX_FIRST=1"), (X, "L2PF_O_LATE=1 REINDEX_FIRST=1")):
    # the other settings' average effects taken out first
    z = [v - sum(eff[s] * (int(x[s]) - .5) for s in S if s not in (a, b)) for v, x in zip(y, r)]
    c = {(i, j): [v for v, x in zip(z, r) if x[a] == i and x[b] == j] for i in "01" for j in "01"}
    m = {k: st.mean(v) for k, v in c.items()}
    print(f"{a[:22]:22} x {b[:22]:22} first alone {m['1','0']-m['0','0']:+.2f}, first on top of second {m['1','1']-m['0','1']:+.2f}; second alone {m['0','1']-m['0','0']:+.2f}, second on top of first {m['1','1']-m['1','0']:+.2f}; both {m['1','1']-m['0','0']:+.2f}  (sd in cells {st.mean(st.stdev(v) for v in c.values()):.2f}, n {[len(v) for v in c.values()]})")
