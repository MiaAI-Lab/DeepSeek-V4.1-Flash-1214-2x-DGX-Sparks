#!/usr/bin/env python3
"""Compares two arms of TF_DSV41_GAP from their TF_DSV41_ACCEPT_LOG files, round by round.

usage: gap_ab.py count.jsonl[,count2.jsonl...] on.jsonl[,on2.jsonl...] [--start 90000]
       gap_ab.py --self-test accept.jsonl

First every solo round past --start must be the same in every file: start, depths offered and chosen, confidences, rows
and kept rows. Then the rounds are paired and the time differences (on - count) get a 10 % trimmed mean and a bootstrap
95 % interval over blocks of 25 rounds. Files of one arm are averaged per round first. Exit code: 0 pass, 1 fail,
2 not the same rounds.
"""
import json, random, sys, tempfile
from statistics import median, pstdev

SPANS = ("commit to choose", "choose to commit", "whole round")


def rounds(path, start):
    ev = [json.loads(x) for x in open(path)]
    out = []
    for c, d, n in zip(ev, ev[1:], ev[2:]):
        if c["ev"] != "choose" or d["ev"] != "commit" or n["ev"] != "choose" or c["windows"] != 1 or n["windows"] != 1:
            continue
        a, b = c["asks"][0], n["asks"][0]
        if a["start"] <= start or not d["drafted"] or a["slot"] != d["slot"] or b["start"] != a["start"] + d["keep"]:
            continue  # a prompt, a copy round, the end of a reply, a second writer
        what = (a["start"], a["most"], a["k"], tuple(a["conf"]), tuple(a["q"]), d["rows"], d["keep"])
        out.append((what, ((n["t"] - d["t"]) / 1e6, (d["t"] - c["t"]) / 1e6, (n["t"] - c["t"]) / 1e6)))
    return out


def trimmed(v, cut=0.1):
    v = sorted(v)
    k = int(len(v) * cut)
    v = v[k : len(v) - k]
    return sum(v) / len(v)


def interval(v, block=25, times=2000):
    r = random.Random(1)
    blocks = [v[i : i + block] for i in range(0, len(v), block)]
    m = sorted(trimmed([x for _ in blocks for x in r.choice(blocks)]) for _ in range(times))
    return m[int(times * 0.025)], m[int(times * 0.975)]


def compare(one, two, start, out=print):
    arms = [[rounds(p, start) for p in one], [rounds(p, start) for p in two]]
    base = [w for w, _ in arms[0][0]]
    for arm, paths in zip(arms, (one, two)):
        for run, path in zip(arm, paths):
            got = [w for w, _ in run]
            if got == base:
                continue
            at = next((i for i, (x, y) in enumerate(zip(base, got)) if x != y), min(len(base), len(got)))
            out(f"NOT IDENTICAL: {path} has {len(got)} rounds, {one[0]} {len(base)}; they part at round {at}")
            if at < min(len(base), len(got)):
                out(f"  {base[at]}\n  {got[at]}")
            return 2
    out(f"identical: {len(base)} solo rounds past {start}, the same depths, confidences, rows and kept rows in every file")
    if len(base) < 100:
        out("FAIL: too few rounds to compare times")
        return 1
    ends = {}
    for i, name in enumerate(SPANS):
        mean = [[sum(run[j][1][i] for run in arm) / len(arm) for j in range(len(base))] for arm in arms]
        d = [y - x for x, y in zip(*mean)]
        lo, hi = interval(d)
        ends[name] = (trimmed(d), lo, hi)
        out(f"{name:18s} count p50 {median(mean[0]):7.3f}  on p50 {median(mean[1]):7.3f}  on - count {trimmed(d):+.4f} ms [{lo:+.4f}, {hi:+.4f}]")
    # `collect` shortens the first span, `head` the second; each has far less noise than the round
    t, lo, hi = ends["whole round"]
    if hi < 0 and t <= -0.05:
        out(f"PASS: a round is {-t:.3f} ms shorter")
        return 0
    if hi - lo > 0.1:
        out(f"FAIL (unclear): the interval is {hi - lo:.3f} ms wide; {len(base) * ((hi - lo) / 0.08) ** 2:.0f} rounds an arm would narrow it to 0.08")
    else:
        out("FAIL: no gain of 0.05 ms")
    return 1


def self_test(path):
    """The archived log against copies of itself: noise as its neighbouring rounds differ, then a known gain."""
    lines = [json.loads(x) for x in open(path)]
    rs = rounds(path, 90_000)
    near = [b[1][1] - a[1][1] for a, b in zip(rs, rs[1:]) if a[0][5] == b[0][5]]
    gaps = [b[1][0] - a[1][0] for a, b in zip(rs, rs[1:]) if a[0][1] == b[0][1]]
    k = 2**0.5
    print(f"log: neighbouring rounds of equal rows differ by sd {pstdev(near):.2f} ms in the verify ({pstdev(near) / k:.2f} a round), {pstdev(gaps):.3f} in the gap ({pstdev(gaps) / k:.3f} a round)")

    def arm(name, gain_gap, gain_verify, seed, flip=None):
        r, shift, out = random.Random(seed), 0, []
        for i, e in enumerate(lines):
            was = e["t"] - (lines[i - 1]["t"] if i else 0)
            solo = i > 0 and was < 50e6
            if solo:
                shift += r.gauss(0, 0.13e6) - gain_gap * 1e6 if e["ev"] == "choose" else r.gauss(0, SIGMA * 1e6) - gain_verify * 1e6
            e = dict(e, t=int(e["t"] + shift))
            if flip == i:
                e = dict(e, keep=e["keep"] + 1)
            out.append(json.dumps(e))
        p = f"{tmp}/{name}.jsonl"
        open(p, "w").write("\n".join(out) + "\n")
        return p

    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        for SIGMA in (0.3, 1.0):
            a = [arm(f"a{i}", 0, 0, 10 + i) for i in range(2)]
            for gap, verify, want in ((0, 0, 1), (0.06, 0.05, 0)):
                b = [arm(f"b{i}", gap, verify, 20 + i) for i in range(2)]
                print(f"-- verify noise {SIGMA} ms a round, gains {gap} and {verify}")
                got = compare(a, b, 90_000)
                ok &= got == want or SIGMA == 1.0
        i = next(i for i in range(5000, len(lines)) if lines[i - 1]["ev"] == "choose" and lines[i - 1]["asks"][0]["start"] > 90_000 and lines[i + 1]["ev"] == "choose")
        print("-- one round keeps another count")
        ok &= compare(a, [arm("c", 0.06, 0.05, 30, flip=i)], 90_000) == 2
    print("self-test", "passed" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--self-test"]:
        sys.exit(self_test(args[1]))
    start = 90_000
    if "--start" in args:
        i = args.index("--start")
        start = int(args[i + 1])
        del args[i : i + 2]
    if len(args) != 2:
        sys.exit(__doc__)
    sys.exit(compare(args[0].split(","), args[1].split(","), start))
