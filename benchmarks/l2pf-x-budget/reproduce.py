#!/usr/bin/env python3
"""Recomputes the tables of README.md from replies.csv. Usage: python3 -IB reproduce.py"""
import csv
import statistics as st
from pathlib import Path

legs = {}
with open(Path(__file__).with_name("replies.csv"), newline="") as f:
    for r in csv.DictReader(f):
        legs.setdefault(r["leg"], {})[int(r["reply"])] = (r["l2pf_x_mb"], int(r["tokens"]), int(r["rounds"]), float(r["decode_s"]), r["token_sha256"])


def compare(control, leg):
    a, b = legs[control], legs[leg]
    keys = sorted(a.keys() & b.keys())
    same = sum(a[k][4] == b[k][4] and a[k][2] == b[k][2] for k in keys)
    ms = [1000 * (b[k][3] / b[k][2] - a[k][3] / a[k][2]) for k in keys]
    rate = sum(v[1] for v in b.values()) / sum(v[3] for v in b.values())
    print(f"{leg:6} X={b[keys[0]][0]:>2} MiB  {rate:6.2f} tokens/s  {st.mean(ms):+.3f} ms a round against {control} (standard error {st.stdev(ms) / len(ms) ** 0.5:.3f})  {same}/{len(keys)} equal")


print("The recipe's settings, 16 against 9")
for leg in ("A1", "A2", "B1"):
    compare("A1", leg)
compare("A2", "B1")
print("Sweep on a faster build")
for leg in ("S9", "S5", "S7", "S11"):
    compare("S9", leg)
