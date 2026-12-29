#!/usr/bin/env python3
"""Recomputes the table "On main" of README.md from on-main.csv. Usage: python3 -IB on_main.py"""
import csv
import statistics as st
from pathlib import Path

with open(Path(__file__).with_name("on-main.csv"), newline="") as f:
    rows = list(csv.DictReader(f))
base = rows[0]["setting"]
for writers in sorted({r["writers"] for r in rows}, key=int):
    mine = [r for r in rows if r["writers"] == writers]
    ms, tps, replies = {}, {}, {}
    for r in mine:
        k = r["start"], r["setting"]
        ms.setdefault(k, []).append(1000 * float(r["decode_s"]) / int(r["rounds"]))
        tps.setdefault(k, []).append((int(r["tokens"]), float(r["decode_s"])))
        replies.setdefault(k, {}).setdefault(r["reply"], []).append((r["rounds"], r["token_sha256"]))
    first = next(iter(replies.values()))
    speed = {k: sum(t for t, _ in v) / sum(s for _, s in v) for k, v in tps.items()}
    for k in ms:
        same = f"  {sum(replies[k].get(i) == v for i, v in first.items())}/{len(first)} replies equal" if writers == "1" else ""
        print(f"{writers} writer(s)  {k[0]}  {k[1]:>4}  {speed[k]:6.2f} tokens/s each  {st.mean(ms[k]):7.3f} ms a round{same}")
    off, on = ([k for k in ms if (k[1] == base) == x] for x in (True, False))
    a, b = (st.mean(speed[k] for k in g) for g in (off, on))
    c, d = (st.mean(st.mean(ms[k]) for k in g) for g in (off, on))
    print(f"{writers} writer(s)  {on[0][1]} against {base}: {a:.2f} to {b:.2f} tokens/s each ({100 * (b / a - 1):+.1f}%), {d - c:+.3f} ms a round\n")
