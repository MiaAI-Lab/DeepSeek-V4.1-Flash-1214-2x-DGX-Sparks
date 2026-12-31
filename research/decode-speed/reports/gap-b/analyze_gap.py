#!/usr/bin/env python3
"""Reproducible analysis of the verify-to-verify gap in DeepSeek-V4.1 W1 evidence."""
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

EV = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__.rsplit("/", 3)[0] + "/data")


def analyze_requests(path: Path) -> None:
    rows = list(csv.DictReader(path.open()))
    w1 = [r for r in rows if r.get("tag") == "W1/1"]
    rounds = sum(int(r["rounds"]) for r in w1)
    drafted = sum(int(r["drafted"]) for r in w1)
    accepted = sum(int(r["accepted"]) for r in w1)
    decode_s = sum(float(r["decode_s"]) for r in w1)
    out_toks = sum(int(r["tokens"]) for r in w1)
    print(f"requests.csv W1/1: n={len(w1)} reqs, rounds={rounds}, drafted={drafted} ({drafted/rounds:.3f}/rd), "
          f"accepted={accepted} ({out_toks/rounds:.3f} tok/rd), ms/rd={1000.0*decode_s/rounds:.3f}, "
          f"tok/s={out_toks/decode_s:.2f}")


def analyze_accept(path: Path) -> None:
    events = [json.loads(line) for line in path.open() if line.strip()]
    rounds = []
    cur = None
    for ev in events:
        if ev.get("ev") == "choose":
            if cur is not None:
                rounds.append(cur)
            cur = {"choose": ev, "commits": []}
        elif ev.get("ev") == "commit" and cur is not None:
            cur["commits"].append(ev)
    if cur is not None:
        rounds.append(cur)

    solo_long = []
    by_rows = defaultdict(list)
    by_keep = defaultdict(list)
    by_all_acc = defaultdict(list)
    by_next_most = defaultdict(list)
    by_conc = defaultdict(list)
    check_gaps = []
    early_guess_all = 0
    early_guess_with_held = 0
    early_guess_q = []

    for i in range(len(rounds) - 1):
        r0, r1 = rounds[i], rounds[i + 1]
        if not r0["commits"]:
            continue
        t_commit = r0["commits"][-1]["t"]
        t_next = r1["choose"]["t"]
        gap_ms = (t_next - t_commit) / 1e6
        if gap_ms <= 0 or gap_ms > 20.0:
            continue
        w0, w1 = r0["choose"]["windows"], r1["choose"]["windows"]
        by_conc[(w0, w1)].append(gap_ms)
        if r0["choose"]["r"] <= 12:
            check_gaps.append((r0["choose"]["r"], r1["choose"]["r"], round(gap_ms, 3)))
        if w0 == 1 and w1 == 1 and r0["choose"].get("asks") and r1["choose"].get("asks"):
            a0 = r0["choose"]["asks"][0]
            a1 = r1["choose"]["asks"][0]
            c0 = r0["commits"][0]
            if a0["start"] >= 90000 and c0.get("drafted") and a1["start"] == a0["start"] + c0["keep"]:
                solo_long.append(gap_ms)
                rows = c0["rows"]
                keep = c0["keep"]
                all_acc = keep == rows
                by_rows[rows].append(gap_ms)
                by_keep[keep].append(gap_ms)
                by_all_acc[all_acc].append(gap_ms)
                by_next_most[(a1["start"] >= 200000, a1["most"])].append(gap_ms)
                if all_acc:
                    early_guess_all += 1
                    k0 = a0["k"]
                    if k0 < a0["most"] and k0 < len(a0.get("q", [])):
                        early_guess_with_held += 1
                        early_guess_q.append(a0["q"][k0])

    print(f"accept-20261222.jsonl: events={len(events)}, rounds={len(rounds)}")
    print(f"Long solo drafted consecutive (start>=90K, n={len(solo_long)}): "
          f"median={statistics.median(solo_long):.3f} ms, mean={statistics.mean(solo_long):.3f} ms")
    print("  by rows:", {k: f"{statistics.median(v):.3f}ms(n={len(v)})" for k, v in sorted(by_rows.items())})
    print("  by keep:", {k: f"{statistics.median(v):.3f}ms(n={len(v)})" for k, v in sorted(by_keep.items())})
    print("  by all_acc:", {k: f"{statistics.median(v):.3f}ms(n={len(v)})" for k, v in sorted(by_all_acc.items())})
    print("  by (ctx>=200K, next_most):", {k: f"{statistics.median(v):.3f}ms(n={len(v)})" for k, v in sorted(by_next_most.items())})
    print("  by conc (w0->w1):", {k: f"{statistics.median(v):.3f}ms(n={len(v)})" for k, v in sorted(by_conc.items()) if len(v) >= 5})
    print("  early check_passes transitions:", check_gaps)
    n_tot = len(solo_long)
    p_all = early_guess_all / n_tot if n_tot else 0
    p_held = early_guess_with_held / n_tot if n_tot else 0
    mean_q = statistics.mean(early_guess_q) if early_guess_q else 0
    print(f"Early-guess ceiling: all_acc={p_all*100:.1f}%, all_acc&held[k]={p_held*100:.1f}%, "
          f"mean q[k]={mean_q:.3f}, overall hit={p_held*mean_q*100:.1f}%")


if __name__ == "__main__":
    req = EV / "requests.csv"
    acc = EV / "accept-20261222.jsonl"
    if req.exists():
        analyze_requests(req)
    if acc.exists():
        analyze_accept(acc)
