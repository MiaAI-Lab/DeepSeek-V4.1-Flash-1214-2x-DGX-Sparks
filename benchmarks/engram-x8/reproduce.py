"""Recompute paired restart spreads and 95% intervals from samples.csv using Python 3."""
import csv
import random
import statistics
from pathlib import Path


def effect(legs):
    median = statistics.median
    a, b = (legs[0], legs[3]), (legs[1], legs[2])
    aa = max(abs(median(y) / median(x) - 1) * 100 for x, y in (a, b))
    left, right = [median(x + y) for x, y in (a, b)]
    rng = random.Random(1)

    def draw(pair):
        return median([x for group in rng.choices(pair, k=2) for x in rng.choices(group, k=len(group))])

    changes = []
    for _ in range(4000):
        base = draw(a)
        if base:
            changes.append((draw(b) / base - 1) * 100)
    changes.sort()
    lo, hi = (changes[int(len(changes) * p)] for p in (0.025, 0.975))
    return left, right, (right / left - 1) * 100, lo, hi, aa


def main():
    metrics = {}
    with Path(__file__).with_name("samples.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            group = row["leg"][:3], row["metric"]
            data = metrics.setdefault(group, {})
            data[row["leg"]] = list(map(float, row["values"].split()))
    print("series  metric                                         A         B   change    95% low   95% high   spread")
    for (series, metric), data in sorted(metrics.items()):
        if len(data) != 4 or any(not statistics.median(values) for values in data.values()):
            print(series, metric, "incomplete or zero median")
            continue
        values = effect([data[leg] for leg in sorted(data)])
        print(f"{series:6}  {metric:39} {values[0]:9.3f} {values[1]:9.3f}", *(f"{v:+8.2f}%" for v in values[2:]))


if __name__ == "__main__":
    main()
