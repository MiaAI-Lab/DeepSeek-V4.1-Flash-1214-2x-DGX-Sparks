#!/usr/bin/env python3
"""gates.py: the pass rules of a leg, on saved files only. Exit 0 passed, 1 failed, 2 unusable input.

seq REF GOT        the 23 sequential cases of exact.py must be equal; burst and solo cases are only counted (they differ between equal engines)
valid GOT on|off   the 23 sequential cases are complete, in that draft mode, and a repeated and a resumed prompt gave the same reply
tokens REF GOT     two ab_bench files with the same prompts: every single-writer reply has the same tokens and rounds; prints the speed difference
validate LOG       validate.py failed nothing but the two checks that also fail on the untouched engine
kernels SQLITE     an nsys export holds GPU kernels
"""
import json
import re
import sqlite3
import statistics
import sys

FIELDS = ("prompt_sha", "prompt_tokens", "token_sha", "text_sha", "completion_tokens", "finish_reason")
KNOWN = {"concurrent == solo", "equal to the saved replies"}


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError) as e:
        print(f"cannot read {path}: {e}")
        sys.exit(2)


def split(doc):
    seq = {k: v for k, v in doc["cases"].items() if k.startswith(("conv_", "len_", "resume_", "repeat_"))}
    return seq, {k: v for k, v in doc["cases"].items() if k not in seq}


def same(a, b):
    return b is not None and "error" not in a and "error" not in b and all(a.get(f) == b.get(f) and a.get(f) not in (None, "") for f in FIELDS)


def seq(ref, got):
    (a, ao), (b, bo) = split(load(ref)), split(load(got))
    bad = sorted(k for k in a if not same(a[k], b.get(k)))
    print(f"sequential {len(a) - len(bad)}/{len(a)} equal, differences {bad}; burst and solo {sum(same(v, bo.get(k)) for k, v in ao.items())}/{len(ao)} equal (not a gate)")
    return len(a) == len(b) == 23 and not bad


def valid(got, mode):
    doc = load(got)
    cases, _ = split(doc)
    bad = sorted(k for k, c in cases.items() if "error" in c or c.get("token_sha_source") != "server" or c.get("drafts") is not (mode == "on") or
                 any(c.get(f) in (None, "") for f in FIELDS))
    want = {"repeat_2048 == len_2048", "resume_1_again == resume_1"}
    ok = {c["check"] for c in doc["checks"] if c["ok"]}
    print(f"{len(cases)} sequential cases, unusable {bad}, failed self-checks {sorted(want - ok)}")
    return len(cases) == 23 and not bad and want <= ok


def replies(path):
    """The single-writer replies by repetition. With several writers the batches differ between starts, and so may the text."""
    return {r["rep"]: r["server"] for r in load(path)["rows"] if r.get("tag") == "W1/1" and (r.get("server") or {}).get("rounds")}


def tokens(ref, got):
    a, b = replies(ref), replies(got)
    if not a or a.keys() != b.keys():
        print(f"different sets of replies: {len(a)} and {len(b)}")
        return False
    pick = lambda s: (s.get("token_sha256"), s.get("completion"), s.get("rounds"))
    if any(pick(s)[0] is None for s in [*a.values(), *b.values()]):
        print("no token hash in the server's lines")
        sys.exit(2)
    bad = [k for k in a if pick(a[k]) != pick(b[k])]
    ms = lambda d: [1000 * d[k]["decode_s"] / d[k]["rounds"] for k in sorted(d)]
    diff = [y - x for x, y in zip(ms(a), ms(b))]
    se = statistics.stdev(diff) / len(diff) ** 0.5 if len(diff) > 1 else float("nan")
    print(f"{len(a) - len(bad)}/{len(a)} replies equal in tokens and rounds; ms per round {statistics.mean(ms(a)):.3f} -> {statistics.mean(ms(b)):.3f}, "
          f"paired {statistics.mean(diff):+.3f} (standard error {se:.3f})" + (f"; first difference in repetition {bad[0]}" if bad else ""))
    return not bad


def validate(log):
    text = open(log, errors="replace").read()
    fails = {m.strip() for m in re.findall(r"^FAIL  (.+?)(?:  |$)", text, re.M)}
    passes = len(re.findall(r"^PASS  ", text, re.M))
    print(f"{passes} passed, known failures {sorted(fails & KNOWN)}, new failures {sorted(fails - KNOWN)}")
    return passes >= 7 and not fails - KNOWN


def kernels(path):
    db = sqlite3.connect(f"file:{path}?mode=ro&immutable=1", uri=True)
    tables = {r[0] for r in db.execute("select name from sqlite_master where type='table'")}
    n = {t: db.execute(f"select count(*) from {t}").fetchone()[0] for t in sorted(tables) if t.startswith("CUPTI_ACTIVITY_KIND_") and ("KERNEL" in t or "GRAPH" in t)}
    print(f"{path}: {n}")
    return n.get("CUPTI_ACTIVITY_KIND_KERNEL", 0) > 1000


if __name__ == "__main__":
    rules = {"seq": seq, "valid": valid, "tokens": tokens, "validate": validate, "kernels": kernels}
    try:
        passed = rules[sys.argv[1]](*sys.argv[2:])
    except (KeyError, TypeError, IndexError, OSError, sqlite3.Error) as e:
        print(f"unusable input: {e!r}")
        sys.exit(2)
    sys.exit(0 if passed else 1)
