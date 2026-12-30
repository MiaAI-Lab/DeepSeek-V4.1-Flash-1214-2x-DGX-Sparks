#!/usr/bin/env python3
"""energy.py: GPU energy per token of a leg, from the power logged every 4 s on both Sparks.

report DIR FILE           one leg: FILE is ab_bench output (w50.json, cold4.json) in DIR, next to monitor.0 and monitor.1
compare REFDIR GOTDIR FILE  the same series of two legs, and the difference in percent

Only the GPU's own reading (nvidia-smi power.draw) is counted. CPU, memory, network and power supply are not in it, so the wall socket
shows more. A series is the time from its first request to its last reply, short waits between requests included. With a reading every
4 s a series under a minute also catches the power of what ran before it: do not compare those.
"""
import json
import sys
from pathlib import Path


def power(path):
    out = []
    for line in path.read_text().splitlines():
        p = line.replace(",", " ").split()
        try:  # time, MemAvailable, two pressures, temperature, clock, GPU temperature, watts, throttle reasons
            out.append((float(p[0]), float(p[7])))
        except (IndexError, ValueError):
            continue
    return out


def joules(samples, a, b):
    """The log between a and b as straight lines from sample to sample. None if it does not cover the time."""
    if not samples or samples[0][0] > a or samples[-1][0] < b - 6:
        return None
    samples = samples + [(max(b, samples[-1][0]) + 1, samples[-1][1])]
    total = 0.0
    for (t0, p0), (t1, p1) in zip(samples, samples[1:]):
        x, y = max(a, t0), min(b, t1)
        if y > x:
            at = lambda t: p0 + (p1 - p0) * (t - t0) / (t1 - t0)
            total += (at(x) + at(y)) / 2 * (y - x)
    return total


def series(d, name):
    d = Path(d)
    rows = [r for r in json.loads((d / name).read_text())["rows"] if not r.get("error") and r.get("server")]
    logs = [power(d / f"monitor.{i}") for i in (0, 1)]
    out = {}
    for tag in dict.fromkeys(r["tag"] for r in rows):
        rs = [r for r in rows if r["tag"] == tag]
        cold = tag == "warm"
        if cold:  # prompts read from nothing, one by one
            rs = [r for r in rs if r["server"].get("cached") == 0 and r["server"]["prompt"] > 10000]
            spans = [(r["sent"], r["end"]) for r in rs]
            count = sum(r["server"]["prompt"] for r in rs) / 1000
        else:
            spans = [(min(r["sent"] for r in rs), max(r["end"] for r in rs))] if rs else []
            count = sum(r["server"]["completion"] for r in rs)
        e = [[joules(log, a, b) for a, b in spans] for log in logs]
        if not spans or any(x is None for y in e for x in y):
            continue
        seconds = sum(b - a for a, b in spans)
        out["cold prompt" if cold else tag] = dict(unit="J per 1,000 prompt tokens" if cold else "J per token", value=sum(map(sum, e)) / count,
                                                   watts=[sum(x) / seconds for x in e], seconds=seconds)
    return out


if __name__ == "__main__":
    try:
        kind, *dirs, name = sys.argv[1:]
        legs = [series(d, name) for d in dirs]
        assert len(legs) == {"report": 1, "compare": 2}[kind]
    except (ValueError, KeyError, AssertionError, OSError) as e:
        sys.exit(f"{__doc__}\n{e!r}")
    if not legs[-1]:
        sys.exit("no series is covered by the power log")
    for tag, s in legs[-1].items():
        line = f"{tag}: {s['value']:.3f} {s['unit']}, GPUs {s['watts'][0]:.1f} + {s['watts'][1]:.1f} W over {s['seconds']:.0f} s" + (" (short: rough)" if s["seconds"] < 60 else "")
        if kind == "compare" and tag in legs[0]:
            line += f"; reference {legs[0][tag]['value']:.3f}, {100 * (s['value'] / legs[0][tag]['value'] - 1):+.2f}%"
        print(line)
