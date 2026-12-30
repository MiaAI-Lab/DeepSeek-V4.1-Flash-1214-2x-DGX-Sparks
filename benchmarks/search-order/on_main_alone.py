#!/usr/bin/env python3
"""Recomputes the numbers of "Alone on main" in README.md from on-main-alone.csv. Usage: python3 -IB on_main_alone.py"""
import csv
import statistics as st
from pathlib import Path

with open(Path(__file__).with_name("on-main-alone.csv"), newline="") as f:
    rows = list(csv.DictReader(f, delimiter=";"))
for writers in sorted({r["writers"] for r in rows}, key=int):
    ms, tps, replies = {}, {}, {}
    for r in (r for r in rows if r["writers"] == writers):
        k = int(r["start"]), r["setting"]
        ms.setdefault(k, []).append(1000 * float(r["decode_s"]) / int(r["rounds"]))
        tps.setdefault(k, []).append((int(r["tokens"]), float(r["decode_s"])))
        replies.setdefault(k, []).append((r["reply"], r["stream"], r["rounds"], r["token_sha256"]))
    first = next(iter(replies.values()))
    speed = {k: sum(t for t, _ in v) / sum(s for _, s in v) for k, v in tps.items()}
    for k in ms:
        same = f"  {len(set(first) & set(replies[k]))}/{len(first)} replies equal" if writers == "1" else ""
        print(f"{writers} writer(s)  start {k[0]:2}  {k[1]:44} {speed[k]:6.2f} tokens/s each  {st.mean(ms[k]):7.3f} ms a round{same}")
    off, on = ([k for k in ms if (k[1] == "off") == x] for x in (True, False))
    a, b = (st.mean(speed[k] for k in g) for g in (off, on))
    c, d = (st.mean(st.mean(ms[k]) for k in g) for g in (off, on))
    print(f"{writers} writer(s)  on against off: {a:.2f} to {b:.2f} tokens/s each ({100 * (b / a - 1):+.1f}%), {d - c:+.2f} ms a round\n")
