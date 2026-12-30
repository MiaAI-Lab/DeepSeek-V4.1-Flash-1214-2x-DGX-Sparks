"""What a verify row costs the expert and router launches, from the kernel benchmarks run on both Sparks on 26 December.

usage: expert_bench.py [OVERNIGHT_DIR]   (docs/research/micro26/overnight: expert.tgz and probes.tgz are read in place)

expert.tgz, receipts/065-expertcheck/audit.0 and .1 (x3ld_epi_bench.zig with expert_cases.diff): one layer's gate/up and down
launches, median of 31, nothing beside them. `repeated`: every row picks the same 6 experts, so R rows read 7 experts from a grid
of 7 R slots: more rows, the same bytes. `spread`: every row picks 6 others, so R rows read 6 R + 1. `cap`: a grid of 6 R + 1.
probes.tgz, probes*/router.log (tools/cuda_tests/router.cu in pr/0167-router.patch): `control_us` is today's router launch.
"""
import os
import re
import sys
import tarfile

HERE = "a folder with expert.tgz and probes.tgz (not published)"
DIR = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else HERE)
HEAD = re.compile(r"x3ld-epi (\w+) (\w+) out, (\d+) rows: (\w+), (\d+) pairs, (\d+) pruned")
LINE = re.compile(r"BITEXACT (\w+) (\d) ahead, fill (\d), cap (\w+); unfused [\d.]+ ms \(4 launches\), fused ([\d.]+) ms")
SERVED, CAPPED = ("gu", 1, 0, False), ("gu", 1, 0, True)  # gate/up plain, one tile ahead, no fill: today's settings
LAYERS = 40


def text(archive, name):
    with tarfile.open(f"{DIR}/{archive}") as t:
        return t.extractfile(name).read().decode(errors="replace")


def cases(log):
    out, at = {}, None
    for line in log.splitlines():
        if m := HEAD.search(line):
            at = (m[1], m[2], int(m[3]), m[4])
        elif (m := LINE.search(line)) and at:
            out[at + (m[1], int(m[2]), int(m[3]), m[4] == "true")] = 1000 * float(m[5])
    return out


runs = [cases(text("expert.tgz", f"receipts/065-expertcheck/audit.{i}")) for i in (0, 1)]
rows = range(1, 7)


def one(run, pattern, r, form=SERVED):
    return run[("backbone", "bf16", r, pattern) + form]


def us(pattern, r, form=SERVED):
    return sum(one(run, pattern, r, form) for run in runs) / len(runs)


def new_mb(r):
    """MB of the 6 experts row r (from 1) adds in `spread`: x3ld_epi_bench.zig's widths, 368,640 bytes a matrix and K2."""
    w = (4, 6, 8, 10)
    return sum((2 * w[e % 4] + w[e // 4 % 4]) * 368640 for e in range(6 * (r - 1), 6 * r)) / 1e6


def show(name, values, form="{:>9.1f}"):
    print(f"{name:44s}" + "".join(" " * 9 if v is None else form.format(v) for v in values))


show("us a layer, mean of both Sparks; rows", rows, "{:>9d}")
show("experts, every row the same 6", [us("repeated", r) for r in rows])
for i, run in enumerate(runs):
    show(f"  Spark {i}", [one(run, "repeated", r) for r in rows])
show("experts, 6 new ones a row", [us("spread", r) for r in rows])
for i, run in enumerate(runs):
    show(f"  Spark {i}", [one(run, "spread", r) for r in rows])
show("  MB the row adds", [None] + [new_mb(r) for r in rows[1:]])
show("  GB/s of those bytes", [None] + [1000 * new_mb(r) / (us("spread", r) - us("spread", r - 1)) for r in rows[1:]])
show(f"a row at equal bytes, ms over {LAYERS} layers", [None] + [LAYERS / 1000 * (us("repeated", r) - us("repeated", r - 1)) for r in rows[1:]], "{:>9.2f}")
show("a grid without R - 1 unused slots, same 6", [us("repeated", r, CAPPED) - us("repeated", r) for r in rows], "{:>+9.1f}")
show("a grid without R - 1 unused slots, 6 new", [us("spread", r, CAPPED) - us("spread", r) for r in rows], "{:>+9.1f}")
for name in ("probes", "probes-worker"):
    found = dict(re.findall(r"rows=(\d+) experts=384 case=2 tables=PASS control_us=([\d.]+)", text("probes.tgz", f"{name}/router.log")))
    show(f"router launch, {name}", [float(found[str(r)]) if str(r) in found else None for r in rows], "{:>9.2f}")
