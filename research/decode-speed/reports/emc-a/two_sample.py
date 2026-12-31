"""Do two settings of the server draw their replies from the same distribution? For step 4 of the Sparks plan.

    python3 two_sample.py collect URL MODEL OUT.json [--seeds 2000] [--tokens 4]      one reply a seed, one at a time
    python3 two_sample.py compare OFF.json ON.json                                    is any reply commoner on one side?
    python3 two_sample.py self-test                                                   how often it catches a wrong rule

`collect` sends a short prompt whose first tokens are uncertain, with W1's sampling (temperature 1, top_k 20), seeds 0, 1, 2 ...
`compare` is paired: a seed whose two replies are equal says nothing, so only the pairs that differ are counted. For every
first token, first two tokens ... of a reply: how many pairs left it against how many came to it. The largest excess, in
standard deviations, is compared with 2,000 random swaps of the pairs' sides (the null: neither side is favoured).
PASS: p > 0.001. A plain chi-square of the two sides, unpaired, misses most of what this catches (run the self-test).
"""
import argparse
import json
import random
import urllib.request

PROMPT = "Write one short sentence about any animal you like. Be original."


def collect(o):
    out = []
    for seed in range(o.seeds):
        body = {"model": o.model, "messages": [{"role": "user", "content": PROMPT}], "max_tokens": o.tokens, "temperature": 1.0,
                "top_k": 20, "seed": seed, "chat_template_kwargs": {"enable_thinking": True}}
        req = urllib.request.Request(o.url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as r:
            m = json.load(r)["choices"][0]["message"]
        out.append(((m.get("reasoning_content") or "") + "|" + (m.get("content") or "")).split(" "))
    json.dump(out, open(o.out, "w"))
    print(f"{len(out)} replies, {len(set(map(tuple, out)))} different, in {o.out}")


def compare(a, b, rng, swaps=2000):
    """(pairs that differ, worst cell, its excess in standard deviations, p by swapping sides)."""
    pairs = [(x, y) for x, y in zip(a, b) if x != y]
    cells, of = {}, []
    for x, y in pairs:  # each reply counts in the cell of the whole reply and of every shorter beginning
        row = []
        for n in range(1, max(len(x), len(y)) + 1):
            if x[:n] != y[:n]:
                row.append((cells.setdefault(x[:n], len(cells)), cells.setdefault(y[:n], len(cells))))
        of.append(row)
    total = [0] * len(cells)
    for row in of:
        for i, j in row:
            total[i] += 1
            total[j] += 1
    scale = [n**-0.5 if n >= 10 else 0.0 for n in total]

    def worst(sides):
        net = [0] * len(cells)
        for row, s in zip(of, sides):
            for i, j in row:
                net[i] -= s
                net[j] += s
        return max(((abs(d) * w, k) for k, (d, w) in enumerate(zip(net, scale))), default=(0.0, None))

    z, k = worst([1] * len(of))
    above = sum(worst([rng.choice((-1, 1)) for _ in of])[0] >= z for _ in range(swaps))
    names = {v: n for n, v in cells.items()}
    return len(pairs), names.get(k), z, (above + 1) / (swaps + 1)


def report(name, a, b, rng):
    n, cell, z, p = compare(a, b, rng)
    print(f"{name}: {len(a)} seeds, {n} with different replies ({100 * n / len(a):.1f}%); most moved: {cell!r}, {z:.1f} standard "
          f"deviations, p = {p:.4f} ({'PASS' if p > 0.001 else 'FAIL'})")


def self_test():
    """Made-up replies: 80% of the seeds give the same one on both sides, the rest are drawn again from the law tested."""
    rng = random.Random(5)
    w = [1 / (i + 1) ** 1.2 for i in range(300)]
    w = [x / sum(w) for x in w]
    for name, up in (("a right rule", 1.0), ("commonest reply 10% too common", 1.10), ("commonest reply 25% too common", 1.25)):
        moved = [x * (1.0 if i else up) for i, x in enumerate(w)]
        moved = [x / sum(moved) for x in moved]
        again = [max(m - 0.8 * x, 0) for m, x in zip(moved, w)]
        fails = 0
        for _ in range(100):
            a = rng.choices(range(300), w, k=2000)
            b = [x if rng.random() < 0.8 else rng.choices(range(300), again)[0] for x in a]
            fails += compare([(x,) for x in a], [(x,) for x in b], rng, 999)[3] <= 0.001
        tv = sum(abs(m - x) for m, x in zip(moved, w)) / 2
        print(f"{name} ({100 * tv:.1f}% of the mass moved): fails {fails} of 100 runs of 2,000 seeds")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="do", required=True)
    c = sub.add_parser("collect")
    c.add_argument("url")
    c.add_argument("model")
    c.add_argument("out")
    c.add_argument("--seeds", type=int, default=2000)
    c.add_argument("--tokens", type=int, default=4)
    d = sub.add_parser("compare")
    d.add_argument("off")
    d.add_argument("on")
    sub.add_parser("self-test")
    o = ap.parse_args()
    if o.do == "collect":
        collect(o)
    elif o.do == "compare":
        off, on = ([tuple(x) for x in json.load(open(f))] for f in (o.off, o.on))
        report("off against on", off, on, random.Random(1))
    else:
        self_test()


if __name__ == "__main__":
    main()