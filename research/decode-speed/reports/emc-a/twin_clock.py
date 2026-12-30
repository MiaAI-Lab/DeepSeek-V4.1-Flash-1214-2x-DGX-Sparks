"""Does emc_log.py foresee, from the two logs that change no token, what EMC_TOPK=1 then does? On the CPU twin, not a speed claim.

    git apply out/properties_twin.diff && zig build emc-speed && python3 twin_clock.py /tmp/emc-speed-{1,2,topk}.jsonl

The twin's own times mean nothing, so its three logs are put on one modelled clock: a round of r rows costs
22 + 13.8 (r - 1) + 3.6 + 0.5 ms, the table that the twin's depth rule is given (Rig in emc_lanes_test.zig).
"""
import json
import os
import random
import statistics as st
import subprocess
import sys

from emc_log import read, replies


def priced(path):
    now = 0.0
    with open(path + ".priced", "w", encoding="utf-8") as out:
        for line in open(path, encoding="utf-8"):
            e = json.loads(line)
            if e["ev"] == "choose":
                e["t"] = round(now * 1e6)
            elif e["ev"] == "commit":
                now += 26.1 + 13.8 * (e["rows"] - 1)
            out.write(json.dumps(e) + "\n")
    return path + ".priced"


def rate(x):
    s = [sum(c) for c in zip(*x)]
    return 1000 * s[2] / s[3]


one, two, coupled = map(priced, sys.argv[1:4])
tool = os.path.join(os.path.dirname(os.path.abspath(__file__)), "emc_log.py")
print("The CPU twin (made-up model) on a modelled clock, not the Sparks.\n\n== TF_DSV41_EMC_LOG=2 against LOG=1: no token changed", flush=True)
subprocess.run([sys.executable, tool, two, "--today", one], check=True)
print("\n== TF_DSV41_EMC_TOPK=1 with the log on: 'emitted' is now the coupling's", flush=True)
subprocess.run([sys.executable, tool, coupled], check=True)
a, b = replies(read(one, 0)), replies(read(coupled, 0))
rng = random.Random(1)
off = st.pstdev(rate(rng.choices(b, k=len(b))) / rate(rng.choices(a, k=len(a))) for _ in range(200))
print(f"EMC_TOPK=1 itself, other texts: {rate(b):.2f} tokens/s against {rate(a):.2f}: {100 * (rate(b) / rate(a) - 1):+.2f}% +- {100 * off:.2f}")
