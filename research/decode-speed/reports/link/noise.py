"""How small a change W1/1 can show: spread of ms a round between the eight starts of data/requests.csv (same replies each time)."""
import csv
import statistics as st
from collections import defaultdict

g = defaultdict(lambda: [0.0, 0])
for r in csv.DictReader(open(__file__.rsplit("/", 3)[0] + "/data/requests.csv")):
    if r["tag"] == "W1/1":
        g[r["leg"]][0] += 1000 * float(r["decode_s"])
        g[r["leg"]][1] += int(r["rounds"])
v = {k: a / b for k, (a, b) in g.items()}
print({k: round(x, 2) for k, x in v.items()})
sd = st.stdev(v.values())
print(f"mean {st.mean(v.values()):.2f} ms a round, sd between starts {sd:.3f}; 2 starts an arm show {2 * sd * (2 / 2) ** 0.5:.2f} ms at two standard errors, 4 starts {2 * sd * (2 / 4) ** 0.5:.2f}")
