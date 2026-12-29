"""Recompute the four-way prefill comparison from the numerical records, stdlib only."""

from collections import defaultdict
import csv
from pathlib import Path
import random
from statistics import median

ROOT = Path(__file__).resolve().parent
ORDER = ("A1", "B1", "S1", "H1", "H2", "S2", "B2", "A2")
CONTRASTS = ("AB", "AS", "AH", "SB", "HB")


def read(name):
    with (ROOT / name).open(newline="") as f:
        return list(csv.DictReader(f))


def center(groups):
    return median(x for group in groups for x in group)


def draw(pair, rng):
    # Sample restarts, then observations or entire synchronous writer batches.
    return center([group for leg in rng.choices(pair, k=len(pair))
                   for group in rng.choices(leg, k=len(leg))])


def interval(values):
    values.sort()
    return tuple(values[int(len(values) * p)] for p in (0.025, 0.975))


def change(a, b, n=4000):
    rng = random.Random(1)
    base, candidate = (center(pair[0] + pair[1]) for pair in (a, b))
    spread = max(abs(center(y) / center(x) - 1) * 100 for x, y in (a, b))
    deltas = []
    for _ in range(n):
        left = draw(a, rng)
        deltas.append((draw(b, rng) / left - 1) * 100)
    return base, candidate, (candidate / base - 1) * 100, *interval(deltas), spread


def analyze():
    requests, batches = read("requests.csv"), read("batches.csv")
    assert len(requests) == 200 and len(batches) == 72
    metrics = defaultdict(dict)
    cold = {}
    for name in ORDER:
        rows = [r for r in requests if r["leg"] == name]
        warm = [r for r in rows if r["tag"] == "warm"]
        assert len(rows) == 25 and len(warm) == 4
        assert all(int(r["cached"]) == 0 for r in warm)
        assert all(int(r["tokens"]) > 0 and r["cut"] == "False" for r in rows)
        cold[name] = {int(r["prompt"]): float(r["ttft_s"]) for r in warm}
        assert len(cold[name]) == 4 and list(cold[name]) == list(cold["A1"])
        metrics["cold tok/s"][name] = [[n / t] for n, t in cold[name].items()]
        metrics["cold TTFT (s)"][name] = [[t] for t in cold[name].values()]
        for width in (1, 2, 4):
            tag = f"W1/{width}"
            groups = [[r for r in rows if r["tag"] == tag and int(r["rep"]) == rep] for rep in range(3)]
            assert all(len(g) == width for g in groups)
            rates = [float(b["total_tok_s"]) for b in batches if b["leg"] == name and b["tag"] == tag]
            assert len(rates) == 3
            metrics[f"{tag} total tok/s"][name] = [[rate] for rate in rates]
            fields = {
                "ms/round": lambda r: 1000 * float(r["decode_s"]) / int(r["rounds"]),
                "tok/round": lambda r: (int(r["tokens"]) - 1) / int(r["rounds"]),
                "ms TTFT": lambda r: 1000 * float(r["ttft_s"]),
            }
            for key, field in fields.items():
                vals = [[field(r) for r in g] for g in groups]
                metrics[f"{tag} {key}"][name] = [[x] for g in vals for x in g]
                if width > 1:
                    metrics[f"{tag} {key} (by batch)"][name] = vals

    def pair(data, arm):
        return [data[arm + i] for i in ("1", "2")]

    rate = metrics["cold tok/s"]
    results = []
    for metric, data in metrics.items():
        for left, right in (CONTRASTS if metric.startswith("cold") else ("AB",)):
            vals = change(pair(data, left), pair(data, right))
            results.append(dict(metric=metric, contrast=left + right,
                                **dict(zip(("control", "candidate", "percent", "low", "high", "spread"), vals))))

    arms = [pair(rate, arm) for arm in "ABSH"]

    def interaction(a, b, s, h):
        return 100 * (a * b / (s * h) - 1)

    value = interaction(*(center(x + y) for x, y in arms))
    rng = random.Random(1)
    bounds = interval([interaction(*(draw(p, rng) for p in arms)) for _ in range(4000)])
    return results, cold, (value, *bounds)


def main():
    results, cold, interaction = analyze()
    print("Cold input tok/s per start")
    for arm, times in cold.items():
        print(arm, f"{median(n / t for n, t in times.items()):.3f}")
    print("Metric                         pair   before     after     effect    low95    high95    spread")
    for row in results:
        print(f"{row['metric']:30} {row['contrast']:3}",
              f"{row['control']:9.3f} {row['candidate']:9.3f}",
              *(f"{row[k]:+8.3f}%" for k in ("percent", "low", "high", "spread")))
    print("Multiplicative interaction B*A/(S*H) - 1, 95% interval", *(f"{x:+.3f}%" for x in interaction))
    for a, b in (("A1", "B1"), ("A2", "B2")):
        for length, before in cold[a].items():
            after = cold[b][length]
            print(a, b, length, f"{before-after:+.3f} s saved, {100*(before/after-1):+.3f}% rate")


if __name__ == "__main__":
    main()
