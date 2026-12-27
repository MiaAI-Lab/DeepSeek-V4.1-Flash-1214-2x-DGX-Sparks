"""Recompute timing estimates, confirm cold pairs, and resample concurrent batches."""

import csv
import random
import statistics
from pathlib import Path


def read(name):
    with Path(__file__).with_name(name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def effect(legs):
    # Each restart is a sequence of batches, with a single observation per
    # batch for the standard per-request bootstrap.
    median = statistics.median
    a, b = (legs[0], legs[3]), (legs[1], legs[2])

    def center(leg):
        return median([x for group in leg for x in group])

    spread = max(abs(center(y) / center(x) - 1) * 100 for x, y in (a, b))
    left, right = [center(x + y) for x, y in (a, b)]
    rng = random.Random(1)

    def draw(pair):
        return center([group for leg in rng.choices(pair, k=2)
                       for group in rng.choices(leg, k=len(leg))])

    changes = []
    for _ in range(4000):
        base = draw(a)
        changes.append((draw(b) / base - 1) * 100)
    changes.sort()
    lo, hi = (changes[int(len(changes) * p)] for p in (0.025, 0.975))
    return left, right, (right / left - 1) * 100, lo, hi, spread


def show(metric, legs):
    a, b, *changes = effect(legs)
    print(f"{metric:41} {a:9.3f} {b:9.3f}", *(f"{v:+8.3f}%" for v in changes))


def main():
    metrics = {}
    for row in read("samples.csv"):
        data = metrics.setdefault(row["metric"], {})
        data[row["leg"]] = list(map(float, row["values"].split()))
    names = sorted(metrics["cold read tok/s, 100K"])
    assert len(names) == 4
    print("Metric                                            A         B    change    95% low  95% high    spread")
    for metric, data in sorted(metrics.items()):
        show(metric, [[[x] for x in data[name]] for name in names])

    rows = read("requests.csv")
    assert len(rows) == 100
    cold = []
    blocks = []
    for name in names:
        leg = [r for r in rows if r["leg"] == name]
        warm = [r for r in leg if r["tag"] == "warm"]
        assert len(warm) == 4 and all(int(r["cached"]) == 0 for r in warm)
        times = {int(r["prompt"]): float(r["ttft_s"]) for r in warm}
        assert len(times) == 4
        stored = metrics["cold read tok/s, 100K"][name]
        assert len(stored) == 4
        assert all(abs(n / times[n] - rate) < 0.0001 for n, rate in zip(times, stored))
        cold.append(times)

        def yield_for(rep):
            return [(int(r["tokens"]) - 1) / int(r["rounds"]) for r in leg
                    if r["tag"] == "W1/4" and int(r["rep"]) == rep]

        batches = [yield_for(rep) for rep in range(3)]
        assert all(len(batch) == 4 for batch in batches)
        blocks.append(batches)

    show("W1/4 tokens per round, resample batches", blocks)
    for a, b in ((0, 1), (3, 2)):
        assert cold[a].keys() == cold[b].keys()
        for tokens, before in cold[a].items():
            after = cold[b][tokens]
            print(names[a], names[b], tokens, f"{1000 * (before - after):+.2f} ms saved",
                  f"{100 * (before / after - 1):+.3f}% rate")


if __name__ == "__main__":
    main()
