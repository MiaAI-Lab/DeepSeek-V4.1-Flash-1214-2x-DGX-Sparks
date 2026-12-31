#!/usr/bin/env python3
"""Recomputes the table "Together" of README.md from main-together-20261230.csv. Usage: python3 -IB together.py"""
import csv
import statistics as st
from pathlib import Path

with open(Path(__file__).with_name("main-together-20261230.csv"), newline="") as f:
    rows = list(csv.DictReader(f, delimiter=";"))
settings = list(dict.fromkeys(r["setting"] for r in rows))
first = {(r["reply"], r["rounds"], r["token_sha256"]) for r in rows if r["writers"] == "1" and r["start"] == rows[0]["start"]}
out = {}
for s in settings:
    mine = [r for r in rows if r["setting"] == s]
    starts = sorted({r["start"] for r in mine}, key=int)
    res = [st.mean(float(next(r for r in mine if r["start"] == k)["prompt_tokens_per_s"]) for k in starts)]
    for w in "124":
        x = {k: [r for r in mine if r["start"] == k and r["writers"] == w] for k in starts}
        res.append(st.mean(sum(int(r["tokens"]) for r in v) / sum(float(r["decode_s"]) for r in v) for v in x.values()))
        if w == "1":
            ms = [st.mean(1000 * float(r["decode_s"]) / int(r["rounds"]) for r in v) for v in x.values()]
            same = all({(r["reply"], r["rounds"], r["token_sha256"]) for r in v} == first for v in x.values())
    out[s] = res
    p = [f"{v:,.2f} ({100 * (v / b - 1):+.1f}%)" for v, b in zip(res, out["off"])]
    print(f"{s:22} {len(starts)} start(s)  prompt {p[0]}  1 writer {p[1]}  2 {p[2]}  4 {p[3]}  {st.mean(ms):.3f} ms a round ({', '.join('%.3f' % v for v in ms)})  all replies equal: {same}")
