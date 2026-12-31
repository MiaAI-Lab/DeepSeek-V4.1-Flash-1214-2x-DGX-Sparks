"""Which properties of today's rule do the measured W1 replies show? Read from data/requests.csv, no model run.

    python3 today_properties.py ../../data/requests.csv
"""
import csv
import statistics as st
import sys
from collections import defaultdict

rows = [r for r in csv.DictReader(open(sys.argv[1]))]
legs = sorted({r["leg"] for r in rows})
print(f"{len(rows)} requests, {len(legs)} starts: {' '.join(legs)}")
tags = defaultdict(lambda: defaultdict(set))
for r in rows:
    tags[r["tag"]][r["token_sha256"]].add(r["leg"])
for tag, seen in tags.items():
    n = sum(1 for r in rows if r["tag"] == tag)
    every = sum(1 for legs_ in seen.values() if len(legs_) == len(legs))
    print(f"{tag:8s} {n:4d} replies, {len(seen):3d} different texts, {every} of them in every start")
solo = defaultdict(set)
for r in rows:
    if r["tag"] == "W1/1":
        solo[r["rep"]].add(r["token_sha256"])
print("W1/1 replies by rep:", {k: sorted(x[:12] for x in v) for k, v in sorted(solo.items())})
asks = {r["prompt"] for r in rows if r["tag"] == "W1/1"}
for tag in tags:
    if tag.startswith("W1/") and tag != "W1/1":
        alike = [r for r in rows if r["tag"] == tag and r["prompt"] in asks]
        hit = sum(r["token_sha256"] in solo[r["rep"]] for r in alike)
        print(f"{tag}: {hit} of {len(alike)} replies to a prompt as long as the solo one are byte for byte its reply (the file has no seeds)")
        texts, prompts = defaultdict(set), defaultdict(set)
        for r in rows:
            if r["tag"] == tag:
                texts[r["request"]].add(r["token_sha256"])
                prompts[r["request"]].add(r["prompt"])
        if all(len(p) == 1 for p in prompts.values()):
            print(f"{tag}: {sum(len(x) > 1 for x in texts.values())} of {len(texts)} requests gave more than one text over the {len(legs)} starts")
per = defaultdict(lambda: [0, 0, 0, 0, 0.0])
for r in rows:
    if r["tag"] == "W1/1":
        p = per[r["leg"]]
        for i, k in enumerate(("rounds", "drafted", "accepted", "tokens")):
            p[i] += int(r[k])
        p[4] += float(r["decode_s"])
speed = defaultdict(list)
for r in rows:
    if r["tag"] == "W1/1":
        speed[r["rep"]].append((int(r["tokens"]) - 1) / float(r["decode_s"]))
each = [st.fmean(v) for _, v in sorted(speed.items())]
spread = st.stdev(each) / st.fmean(each)
rate = sum(p[0] + p[2] for p in per.values()) / sum(p[4] for p in per.values())
print(f"W1/1 speed by reply: {', '.join(f'{x:.2f}' for x in each)} tokens/s, median {st.median(each):.1f} (the quoted figure); all tokens over all time, as a log counts: {rate:.1f}")
print(f"the three texts spread by {100 * spread:.1f}%: two settings with 200 texts each differ by +-{100 * spread * (2 / 200) ** 0.5:.2f}% by chance")
for leg, (a, b, c, d, s) in sorted(per.items()):
    print(f"  {leg}: rounds {a}, drafted {b}, accepted {c}, tokens {d}, decode {s:.3f} s, ms a round {1000 * s / a:.2f}")
