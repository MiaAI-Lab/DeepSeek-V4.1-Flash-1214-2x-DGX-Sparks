#!/usr/bin/env python3
"""dead_score.py TRACE.rank0.bin TRACE.rank1.bin: could a probe at a middle layer find the lost drafts? (0751)

Joins the two ranks' TF_DSV41_DEAD_TRACE files. The row before a draft judges it: the layer's normed state through the
full head, the draft's logit against the best rival. Two rivals: the drafter's own candidates, which a small probe
kernel could load, and the whole vocabulary, which it could not, so that is the bound. A draft is good when accepted,
lost when it is the first one rejected; the drafts behind it are judged on a wrong context and left out. The threshold
comes from one half of the rounds and is scored on the other, both ways. Exit 0: pays, 1: kill, 2: too little data."""
import math
import random
import struct
import sys

LAYERS, BEST, NONE = (16, 20, 24, 28, 32), 8, 0xFFFFFFFF
LOOK = struct.Struct(f"<f{BEST}f" + "If" * BEST)
CANDS = struct.Struct("<" + "If" * BEST)
WRONG, FOUND, GOOD_MIN, LOST_MIN = 0.002, 0.30, 5000, 500
# ms a round when every lost draft is found and no good one dropped (computed, CACHING.md 3.2; 16: carried on), price of 1%
BOUND, PRICE = {16: 1.33, 20: 1.11, 24: 0.89, 28: 0.67, 32: 0.44}, 0.30


def read(path):
    """{serial: (segments, ids, rows)} and {(serial, slot): accepted}; a record cut off by a stop ends the file."""
    windows, commits = {}, {}
    with open(path, "rb") as f:
        while True:
            m = f.read(4)
            if len(m) < 4:
                return windows, commits
            magic = struct.unpack("<I", m)[0]
            if magic == 0x31435444:
                b = f.read(12)
                if len(b) == 12:
                    serial, slot, accepted = struct.unpack("<3I", b)
                    commits[serial, slot] = accepted
                continue
            if magic != 0x31545444:
                raise SystemExit(f"{path}: not a dead trace at byte {f.tell() - 4}")
            b = f.read(16)
            if len(b) < 16:
                return windows, commits
            serial, n, segs, cols = struct.unpack("<4I", b)
            size = CANDS.size + len(LAYERS) * LOOK.size
            body = f.read(12 * segs + 4 * n + size * n)
            if len(body) < 12 * segs + 4 * n + size * n:
                return windows, commits
            mix = [struct.unpack_from("<3I", body, 12 * i) for i in range(segs)]
            ids = struct.unpack_from(f"<{n}I", body, 12 * segs)
            rows = []
            for i in range(n):
                at = 12 * segs + 4 * n + size * i
                c = CANDS.unpack_from(body, at)
                looks = [LOOK.unpack_from(body, at + CANDS.size + j * LOOK.size) for j in range(len(LAYERS))]
                rows.append((c[::2], looks))
            windows[serial] = (mix, ids, rows)
            f.seek(2 * len(LAYERS) * n * cols, 1)


def margins(rows, draft):
    """Per layer: the draft's logit less its best rival's, among the drafter's candidates and in the whole vocabulary."""
    out = []
    for j in range(len(LAYERS)):
        own, near, far = None, -math.inf, -math.inf
        drafted = any(draft in cands for cands, _ in rows)  # else a copied draft, or one the Markov step brought in
        for cands, looks in rows:  # one row a rank, each with its own columns
            x = looks[j]
            if not math.isnan(x[0]):
                own = x[0]
            for i, v in zip(cands, x[1:1 + BEST]):
                if drafted and i not in (draft, NONE) and not math.isnan(v):
                    near = max(near, v)
            for i, v in zip(x[1 + BEST::2], x[2 + BEST::2]):
                if i not in (draft, NONE):
                    far = max(far, v)
        if own is None:
            raise SystemExit(f"draft {draft} is in neither rank's columns: are these one run's two files?")
        out.append((own - near, own - far))
    return out


def cut(good):
    """The margin under which at most WRONG of the good drafts lie."""
    s = sorted(good)
    return s[int(WRONG * len(s))]


def share(xs, limit):
    return sum(x < limit for x in xs) / max(len(xs), 1)


def main():
    (w0, c0), (w1, _) = read(sys.argv[1]), read(sys.argv[2])
    good, lost, skipped, rounds = [], [], 0, 0  # (round, margins)
    for serial, (mix, ids, rows) in w0.items():
        if serial not in w1:
            continue
        if w1[serial][1] != ids:
            raise SystemExit(f"window {serial}: the ranks ran different tokens")
        a = 0
        for slot, _, n in mix:
            k = c0.get((serial, slot))
            if k is not None and n > 1:
                rounds += 1
                for i in range(n - 1):
                    if i > k:
                        skipped += 1
                        continue
                    pair = (rows[a + i], w1[serial][2][a + i])
                    (good if i < k else lost).append((rounds, margins(pair, ids[a + i + 1])))
            a += n
    near = sum(math.isfinite(m[0][0]) for _, m in good + lost)
    print(f"{rounds} rounds: {len(good)} good drafts, {len(lost)} lost, {skipped} behind a lost one; "
          f"{near} that were among the drafter's candidates")
    if len(good) < 10 or len(lost) < 10:
        print("UNDECIDED: next to no drafts")
        return 2
    folds = [random.Random(751 + r // 100).random() < 0.5 for r in range(rounds + 1)]  # 100 rounds in a row together
    pays = []
    print("layer  rival        lost found  good dropped  net ms a round (computed)")
    for j, L in enumerate(LAYERS):
        for v, name in enumerate(("candidates", "vocabulary")):
            g = [(r, m[j][v]) for r, m in good if math.isfinite(m[j][v])]
            b = [(r, m[j][v]) for r, m in lost if math.isfinite(m[j][v])]
            found = wrong = 0.0
            sides = 0
            for side in (False, True):
                fit = [x for r, x in g if folds[r] == side]
                g2, b2 = [x for r, x in g if folds[r] != side], [x for r, x in b if folds[r] != side]
                if len(fit) < 10 or not g2 or not b2:
                    continue
                t = cut(fit)
                found, wrong, sides = found + share(b2, t), wrong + share(g2, t), sides + 1
            if sides == 0:
                print(f"{L:5}  {name}   too few")
                continue
            found, wrong = found / sides, wrong / sides
            print(f"{L:5}  {name}   {100 * found:9.1f}%  {100 * wrong:11.2f}%  {BOUND[L] * found - PRICE * 100 * wrong:+.2f}")
            if L <= 28 and found >= FOUND and wrong <= 2 * WRONG:
                pays.append((v, L))
    if any(v == 0 for v, _ in pays):
        print(f"PASS: layer {min(L for v, L in pays if v == 0)} finds {100 * FOUND:.0f}% of the lost drafts with the drafter's candidates")
        return 0
    if len(good) < GOOD_MIN or len(lost) < LOST_MIN:
        print(f"UNDECIDED: at least {GOOD_MIN} good and {LOST_MIN} lost drafts are needed for a limit of {100 * WRONG}%")
        return 2
    if pays:
        print("KILL as designed: only the whole vocabulary finds enough, and the full head costs 248 MB a look")
    else:
        print(f"KILL: no layer up to 28 finds {100 * FOUND:.0f}% of the lost drafts at {100 * WRONG}% wrong drops")
    return 1


sys.exit(main())
