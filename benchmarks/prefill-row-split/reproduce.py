#!/usr/bin/env python3
"""Recomputes the tables of README.md from starts.csv. Usage: python3 -IB reproduce.py"""
import csv
import statistics as st
from pathlib import Path

with open(Path(__file__).with_name("starts.csv"), newline="") as f:
    rows = [{**r, "tps": int(r["prompt_tokens"]) / float(r["prefill_s"])} for r in csv.DictReader(f)]
many = [r for r in rows if r["group"] == "many"]
for name, on in (("PF_SEARCH_SPLIT", "all"), ("PF_ROUTER_SPLIT", "1")):
    a, b = ([r["tps"] for r in many if (r[name] == on) == x] for x in (True, False))
    print(f"{name}={on}: {len(a)} starts {st.mean(a):,.1f} ({min(a):,.0f} to {max(a):,.0f}), {len(b)} without {st.mean(b):,.1f} ({min(b):,.0f} to {max(b):,.0f}), {100 * (st.mean(a) / st.mean(b) - 1):+.2f}%")
cell = {(s, r): st.mean(x["tps"] for x in many if x["PF_SEARCH_SPLIT"] == s and x["PF_ROUTER_SPLIT"] == r) for s in ("0", "all") for r in "01"}
print("neither {:,.0f}, router {:,.0f}, search {:,.0f}, both {:,.0f}, both against neither {:+.2f}%".format(cell["0", "0"], cell["0", "1"], cell["all", "0"], cell["all", "1"], 100 * (cell["all", "1"] / cell["0", "0"] - 1)))
for r in rows:
    if r["group"] == "pair":
        print(f"pair, start {r['start']}: PF_SEARCH_SPLIT={r['PF_SEARCH_SPLIT']} {r['tps']:,.1f}")
