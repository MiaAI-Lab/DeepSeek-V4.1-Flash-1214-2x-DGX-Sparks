#!/usr/bin/env python3
"""Rank 0's host ms a row window and a draft pass, from the Sparks' phase profile of 20 December 2026.

usage: host_cost.py [2026-12-20_phases_exp1.json]
`rowgraphs` are batch.zig's own timers: prep (checks, message, pages, program), stage (row table, Engram arm), launch
(carry copies, bookkeeping, fingerprint, two graph launches; captures taken off here), keep (message, 3 carry launches).
"""
import json, sys

P = __file__.rsplit("/", 3)[0] + "/data/phases-20261220.json"
d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else P))
g = d["rowgraphs"]
n = g["windows"]
prep = (g["prep_ms"] - g["build_ms"]) / n
stage = g["stage_ms"] / n
launch = (g["launch_ms"] - g["capture_ms"]) / n
keep = g["keep_ms"] / n
print(f"{n} windows: prep {prep:.4f}, stage {stage:.4f}, launch {launch:.4f}, keep {keep:.4f} ms a window")
for k in ("draft.pass", "draft.wait", "spec", "commit"):
    print(f"{k}: {d[k]['ms'] / d[k]['n']:.4f} ms over {d[k]['n']}")
pass_host = (d["draft.pass"]["ms"] - d["draft.wait"]["ms"]) / d["draft.pass"]["n"]
print(f"in the pass call but not waiting: {pass_host:.4f} ms")
every = prep + stage + launch + keep + d["spec"]["ms"] / d["spec"]["n"] + d["commit"]["ms"] / d["commit"]["n"] + pass_host
print(f"all timed host work of a round, an upper bound for what moving it can give: {every:.3f} ms")
print(f"whole windows kept early: {keep:.4f} x 0.457 of the rounds = {keep * 0.457:.4f} ms")
