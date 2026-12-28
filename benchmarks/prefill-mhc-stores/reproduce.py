#!/usr/bin/env python3
"""Recomputes the tables of README.md from prompts.csv. Usage: python3 -IB reproduce.py"""
import csv
from pathlib import Path

speed, setting = {}, {}
with open(Path(__file__).with_name("prompts.csv"), newline="") as f:
    for r in csv.DictReader(f):
        n, s = speed.get(r["start"], (0, 0.0))
        speed[r["start"]] = (n + int(r["tokens"]), s + float(r["prefill_s"]))
        setting[r["start"]] = (r["pf_w2_combine"], r["pf_mhc_stores"])
rate = {k: n / s for k, (n, s) in speed.items()}
for k, v in rate.items():
    print(f"{k:3} PF_W2_COMBINE {setting[k][0]:3}  PF_MHC_STORES {setting[k][1]:3}  {v:7.1f} tokens/s")
mean = lambda *k: sum(rate[x] for x in k) / len(k)
print(f"all three on against off (B1 B2 / A1 A2): {100 * (mean('B1', 'B2') / mean('A1', 'A2') - 1):+.2f}%")
print(f"without PF_W2_COMBINE (W / C1 C2):        {100 * (rate['W'] / mean('C1', 'C2') - 1):+.2f}%")
print(f"without PF_MHC_STORES (M / C1 C2):        {100 * (rate['M'] / mean('C1', 'C2') - 1):+.2f}%")
