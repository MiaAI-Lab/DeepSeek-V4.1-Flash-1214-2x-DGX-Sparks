"""The launch table by row count: `zig build emit-dsv41-rows-plan`'s lines aligned launch by launch, then summed by site.

usage: rows_table.py zig-out/dsv41-rows-plan.txt [--last 96000] [--rank 0] [--all]
"""
import re
import sys
from collections import OrderedDict, defaultdict

path = sys.argv[1]
last = int(sys.argv[sys.argv.index("--last") + 1]) if "--last" in sys.argv else 96000
rank = int(sys.argv[sys.argv.index("--rank") + 1]) if "--rank" in sys.argv else 0
every = "--all" in sys.argv
ROWS = range(1, 6)


def short(k):
    """A mangled kernel symbol as name<template arguments>."""
    m = re.match(r"_ZN(\d+)", k)
    if not m:
        return k
    s, parts = k[3:], []
    while s and s[0].isdigit():
        n = re.match(r"\d+", s).group()
        s = s[len(n):]
        parts.append(s[: int(n)])
        s = s[int(n):]
    args = re.findall(r"L[ib](\d+)E", s.split("EEEv")[0] + "E") if s.startswith("I") else []
    return parts[-1] + ("<" + ",".join(args) + ">" if args else "")


runs = defaultdict(dict)
for line in open(path):
    f = line.rstrip("\n").split("|")
    r, n, at, i = map(int, f[:4])
    runs[(r, at, n)][i] = dict(lane=f[4], layer=int(f[5]), site=f[6], kernel=short(f[7]), grid=f[8], threads=int(f[9]), shared=int(f[10]), cluster=int(f[11]), bytes=int(f[12]))

base = runs[(rank, last, 1)]
print(f"# rank {rank}, last position {last}: launches a window by rows", {n: len(runs[(rank, last, n)]) for n in ROWS})
for n in ROWS:
    x = runs[(rank, last, n)]
    assert [(a["lane"], a["layer"], a["site"]) for a in x.values()] == [(a["lane"], a["layer"], a["site"]) for a in base.values()], n
other = {n: [{k: v for k, v in a.items()} for a in runs[(1 - rank, last, n)].values()] for n in ROWS}
print("# the other rank's window is the same, launch by launch:", {n: other[n] == list(runs[(rank, last, n)].values()) for n in ROWS})


def cell(a):
    s = f"{a['kernel']} {a['grid']}"
    if a["cluster"] > 1:
        s += f" cl{a['cluster']}"
    if a["shared"]:
        s += f" sm{a['shared']}"
    if a["bytes"]:
        s += f" {a['bytes']}B"
    return s


groups = OrderedDict()
for i in base:
    row = tuple(cell(runs[(rank, last, n)][i]) for n in ROWS)
    a = base[i]
    groups.setdefault((a["lane"], a["site"], row), []).append(a["layer"])
for (lane, site, row), layers in groups.items():
    if not every and len(set(row)) == 1:
        continue
    print(f"{lane:8s} x{len(layers):<3d} {site}")
    prev = None
    for n, c in zip(ROWS, row):
        if c != prev:
            print(f"            {n} rows: {c}")
        prev = c
if not every:
    same = sum(len(v) for (_, _, row), v in groups.items() if len(set(row)) == 1)
    print(f"# {same} launches do not change from 1 to 5 rows (--all lists them)")
