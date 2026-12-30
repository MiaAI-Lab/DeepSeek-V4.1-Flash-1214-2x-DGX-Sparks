"""Where a decode window's milliseconds go by rows: the file TF_DSV41_PROFILE writes when TF_DSV41_PROFILE_ROWS is set.

usage: rows_fit.py PROFILE.json [--against OTHER.json] [--min-last 90000] [--widths widths-exl3-2p8.txt] [--top 14]
       rows_fit.py --log ACCEPT.jsonl [--against OTHER.jsonl] [--min-last 90000]
       rows_fit.py --selftest

Prints, for a lone writer's windows past --min-last: the window's span and every site's ms by rows; each step's excess over
its neighbours by site; the distinct experts read and the rate their bytes come at, fitted inside each row count, so that
"more bytes" and "more rows" are told apart; with --against, the same site at the same rows in another run.
With --log, TF_DSV41_ACCEPT_LOG's file of the same run: the ms from a round's depth choice to its commit, by rows. At a period
of 2 every other round is timed and slow; the faster half of each reply's rounds are the ones its captured graphs ran.
With --against as well, two runs that gave the same replies are compared round by round.
"""
import json
import random
import sys
from collections import defaultdict

MOE = ("tf_dsv41_x3ld_epi_v1.gateup", "tf_dsv41_x3ld_epi_v1.down")
ROUTER = "tf_dsv41_router_gemv_v2.route"
# ms a window by rows, the same experts at every row count (expert_bench.py: both Sparks, one layer's launches alone, times 40)
BENCH = {1: 0.0, 2: 0.10, 3: 0.18, 4: 0.32, 5: 0.50, 6: 0.60}


def opt(name, default):
    return type(default)(sys.argv[sys.argv.index(name) + 1]) if name in sys.argv else default


def mean(v):
    return sum(v) / len(v)


def se(v):
    m = mean(v)
    return (sum((x - m) ** 2 for x in v) / max(1, len(v) - 1) / len(v)) ** 0.5


def load(doc, min_last):
    """(sites, windows by rows): a lone writer's windows, those slower than 1.25 times their row count's median left out."""
    rw = doc["row_windows"]
    by = defaultdict(list)
    for w in rw["windows"]:
        if w["writers"] == 1 and w["last"] >= min_last:
            w["ms"] = w["ms"] + [0.0] * (len(rw["sites"]) - len(w["ms"]))
            by[w["rows"]].append(w)
    for r, ws in by.items():
        mid = sorted(w["span_ms"] for w in ws)[len(ws) // 2]
        by[r] = [w for w in ws if w["span_ms"] <= 1.25 * mid]
    return rw["sites"], dict(sorted(by.items()))


def layer_mb(path):
    """MB of one expert a rank by layer: the pack's bytes over its 385 experts."""
    return [int(x.split()[-1]) / 385 / 1e6 for x in open(path) if x.strip() and not x.startswith("#")]


def report(sites, by, mb, top):
    rows = list(by)
    print("rows            " + "".join(f"{r:>9d}" for r in rows))
    print("windows         " + "".join(f"{len(by[r]):>9d}" for r in rows))
    print("span ms         " + "".join(f"{mean([w['span_ms'] for w in by[r]]):>9.2f}" for r in rows))
    print("  +-            " + "".join(f"{se([w['span_ms'] for w in by[r]]):>9.2f}" for r in rows))
    print("sum of calls ms " + "".join(f"{mean([sum(w['ms']) for w in by[r]]):>9.2f}" for r in rows))
    at = {s: {r: [w["ms"][i] for w in by[r]] for r in rows} for i, s in enumerate(sites)}
    spread = sorted(sites, key=lambda s: -abs(mean(at[s][rows[-1]]) - mean(at[s][rows[0]])))
    print("\nsites by growth, ms a window")
    for s in spread[:top]:
        print("".join(f"{mean(at[s][r]):>9.3f}" for r in rows) + "  " + s)
    rest = {r: sum(mean(at[s][r]) for s in spread[top:]) for r in rows}
    print("".join(f"{rest[r]:>9.3f}" for r in rows) + f"  the other {len(sites) - min(top, len(sites))} sites")
    steps(rows, at, sites)
    return experts(sites, by, mb)


def steps(rows, at, sites):
    """Each step against the mean of the steps beside it: a site that jumps at one row count stands out."""
    print("\neach step's excess over the mean of the steps beside it, ms (+- standard error), sites past 0.03 ms and 2 errors")
    for i in range(len(rows) - 1):
        a, b = rows[i], rows[i + 1]
        near = [j for j in (i - 1, i + 1) if 0 <= j < len(rows) - 1]
        if b != a + 1 or not near:
            continue
        found = []
        for s in sites:
            d = [mean(at[s][rows[j + 1]]) - mean(at[s][rows[j]]) for j in range(len(rows) - 1)]
            x = d[i] - mean([d[j] for j in near])
            e = sum(se(at[s][rows[k]]) ** 2 for k in range(max(0, i - 1), min(len(rows), i + 3))) ** 0.5
            found.append((x, e, s))
        print(f"  {a}->{b}: all sites {sum(f[0] for f in found):+.2f}")
        for x, e, s in sorted(found, key=lambda f: -abs(f[0])):
            if abs(x) > 0.03 and abs(x) > 2 * e:
                print(f"        {x:+.3f} +- {e:.3f}  {s}")


def experts(sites, by, mb):
    """The expert launches' ms as (ms at a row count) + MB / rate, the rate from windows of one row count alone."""
    idx = [i for i, s in enumerate(sites) if s.startswith(MOE)]
    x = {r: [sum(n * m for n, m in zip(w["experts"], mb)) for w in ws] for r, ws in by.items()}
    y = {r: [sum(w["ms"][i] for i in idx) for w in ws] for r, ws in by.items()}
    sxy = sum((a - mean(x[r])) * (b - mean(y[r])) for r in by for a, b in zip(x[r], y[r]))
    sxx = sum((a - mean(x[r])) ** 2 for r in by for a in x[r])
    slope = sxy / sxx if sxx else float("nan")
    print(f"\nexperts: gate/up and down launches against the MB they read; {1 / slope if slope else 0:.0f} GB/s marginal")
    print("rows   distinct a layer   MB a rank     ms   ms at equal bytes   the kernel benchmark's")
    base, out = None, {}
    for r in by:
        n = mean([mean(w["experts"]) for w in by[r]])
        flat = mean(y[r]) - slope * mean(x[r])
        base = flat if base is None else base
        out[r] = flat - base
        print(f"{r:>4d} {n:>18.2f} {mean(x[r]):>11.0f} {mean(y[r]):>6.2f} {flat - base:>+19.2f} {BENCH.get(r, float('nan')):>+24.2f}")
    print("the last two columns are what rows cost the expert launches beyond their bytes, from 1 row; expert_bench.py measured the last")
    return slope, out


def against(a, b, sites=(ROUTER,)):
    """The same replies give the same windows in both runs, so a window is compared with itself: (rows, position, count)."""
    (sa, ba), (sb, bb) = a, b
    print("\nagainst the other run, ms a window, the same windows (this run less the other, +- standard error)")
    out = {}
    for r in (r for r in ba if r in bb):
        def keyed(ws):
            seen, d = defaultdict(int), {}
            for w in ws:
                seen[w["last"]] += 1
                d[(w["last"], seen[w["last"]])] = w
            return d
        u, v = keyed(ba[r]), keyed(bb[r])
        both = [k for k in u if k in v]
        picks = sum(u[k]["experts"] != v[k]["experts"] for k in both)
        if picks:
            print(f"  {r} rows: {picks} of {len(both)} windows read other experts: the runs did not decode alike")
        u, v = ({k: w["ms"] for k, w in x.items()} for x in (u, v))
        for s in (s for s in sa if s in sb and s.startswith(sites) and len(both) > 1):
            i, j = sa.index(s), sb.index(s)
            d = [u[k][i] - v[k][j] for k in both]
            out[r] = mean(d)
            print(f"  {r} rows {mean(d):+.3f} +- {se(d):.3f} over {len(d)} windows, was {mean([v[k][j] for k in both]):.3f}  {s}")
        w = [sum(u[k]) - sum(v[k]) for k in both]
        if len(w) > 1:
            print(f"  {r} rows {mean(w):+.3f} +- {se(w):.3f} all calls")
    return out


def live(path, min_last):
    """A lone writer's rounds (reply, parity of the round, rows, ms, start), a reply's first and last round left out."""
    out, reply, end, ask = [], 0, None, None
    for line in open(path):
        e = json.loads(line)
        if e["ev"] == "choose":
            ask = e if e["windows"] == 1 and not e["others"] and len(e["asks"]) == 1 else None
        elif ask is not None and e["r"] == ask["r"]:
            start = ask["asks"][0]["start"]
            if start != end:
                reply += 1
            elif start >= min_last and not e["finished"]:
                out.append((reply, e["r"] % 2, e["rows"], (e["t"] - ask["t"]) / 1e6, start))
            end, ask = start + e["keep"], None
    return out


def graph_rounds(rounds):
    """The rounds of each reply's faster parity, both parities where they do not differ by 1.5 ms at equal rows."""
    keep = []
    for reply in sorted({x[0] for x in rounds}):
        ms = defaultdict(lambda: ([], []))
        for _, p, r, v, _ in (x for x in rounds if x[0] == reply):
            ms[r][p].append(v)
        d = [mean(a) - mean(b) for a, b in ms.values() if a and b]
        slow = None if not d or abs(mean(d)) < 1.5 else 0 if mean(d) > 0 else 1
        keep += [x for x in rounds if x[0] == reply and x[1] != slow]
    return keep


def live_report(rounds):
    by = defaultdict(list)
    for _, _, r, v, _ in graph_rounds(rounds):
        by[r].append(v)
    print("rows  rounds  ms a round, choice to commit      step")
    last = None
    for r in sorted(by):
        mid = sorted(by[r])[len(by[r]) // 2]
        v = [x for x in by[r] if x <= 1.25 * mid]
        now = (mean(v), se(v))
        step = f"{now[0] - last[0]:+.2f} +- {(now[1] ** 2 + last[1] ** 2) ** 0.5:.2f}" if last else ""
        print(f"{r:>4d} {len(v):>7d} {now[0]:>10.2f} +- {now[1]:.2f} {step:>22s}")
        last = now
    return {r: mean(v) for r, v in by.items()}


def live_against(a, b):
    """The same rounds of two runs, (start, count) their key: ms by rows, this run less the other."""
    def keyed(rounds):
        seen, d = defaultdict(int), {}
        for _, _, r, v, start in rounds:
            seen[start] += 1
            d[(start, seen[start], r)] = v
        return d
    u, v = keyed(a), keyed(b)
    both = [k for k in u if k in v and max(u[k], v[k]) < 60]
    print(f"\nagainst the other run: {len(both)} of {len(u)} and {len(v)} rounds are the same (all, when the replies are)")
    for r in sorted({k[2] for k in both}):
        d = [u[k] - v[k] for k in both if k[2] == r]
        if len(d) > 1:
            print(f"{r:>4d} {len(d):>7d} {mean(d):>+10.3f} +- {se(d):.3f} ms a round")


def selftest():
    """A made-up run with 200 GB/s, 0.5 ms of row cost at 4 rows in gate/up and 0.2 ms in the router: both must come back."""
    rnd = random.Random(7)
    mb = [4.44] * 19 + [7.0] * 21
    sites = ["tf_dsv41_x3ld_epi_v1.gateup ex.tp_g", "tf_dsv41_x3ld_epi_v1.down ex.tp_d", ROUTER + " moe.gate", "other"]
    wins = []
    for i in range(600):
        r = 1 + i % 6
        u = [max(4, round(4.9 + 2.8 * (r - 1) + rnd.gauss(0, 1.2))) for _ in mb]
        read = sum(n * m for n, m in zip(u, mb)) / 200
        ms = [0.6 * read + (0.5 if r >= 4 else 0) + 0.05 * r, 0.4 * read, 0.9 + (0.2 if r >= 4 else 0), 9 + 0.1 * r]
        ms = [v + rnd.gauss(0, 0.02) for v in ms]
        wins.append(dict(rows=r, writers=1, last=96000 + i, span_ms=sum(ms) + 0.3, experts=u, ms=ms))
    wins.append(dict(rows=2, writers=1, last=223, span_ms=9.0, experts=[1] * 40, ms=[1, 1, 1, 1]))
    sites, by = load({"row_windows": {"sites": sites, "windows": wins}}, 90000)
    slope, flat = report(sites, by, mb, 14)
    assert sum(map(len, by.values())) == 600
    assert abs(1 / slope - 200) < 4, 1 / slope
    assert abs(flat[4] - flat[3] - 0.55) < 0.05 and abs(flat[3] - flat[2] - 0.05) < 0.05, flat
    other = json.loads(json.dumps(wins))
    for w in other:
        w["ms"][2] -= 0.08 if w["rows"] == 4 else 0
    d = against(load({"row_windows": {"sites": sites, "windows": other}}, 90000), (sites, by))
    assert abs(d[4] + 0.08) < 1e-9 and abs(d[3]) < 1e-9, d
    rounds = [(1 + i // 300, i % 2, 1 + i // 2 % 6, 21 + 3.6 * (i // 2 % 6) + (0 if i % 2 == i // 300 % 2 else 8), i) for i in range(900)]
    got = live_report(rounds)
    assert all(abs(got[r] - 21 - 3.6 * (r - 1)) < 1e-9 for r in range(1, 7)), got
    print("\nselftest passed")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
        sys.exit()
    if "--log" in sys.argv:
        mine = live(opt("--log", ""), opt("--min-last", 90000))
        live_report(mine)
        if "--against" in sys.argv:
            live_against(mine, live(opt("--against", ""), opt("--min-last", 90000)))
        sys.exit()
    widths = layer_mb(opt("--widths", "zig/src/families/deepseek_v41/fixtures/widths-exl3-2p8.txt"))
    first = load(json.load(open(sys.argv[1])), opt("--min-last", 90000))
    if not first[1]:
        sys.exit("no row windows past --min-last: was TF_DSV41_PROFILE_ROWS set, and the engine stopped with SIGTERM?")
    report(*first, widths, opt("--top", 14))
    if "--against" in sys.argv:
        against(first, load(json.load(open(opt("--against", ""))), opt("--min-last", 90000)))
